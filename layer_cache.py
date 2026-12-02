"""Bounded FP32 feature storage. Probe transforms never mutate propagation states."""
import logging
import numpy as np
import torch
from features import FeatureProvider


def available_bytes():
    try:
        with open('/proc/meminfo') as f:
            return int(next(line.split()[1] for line in f if line.startswith('MemAvailable:'))) * 1024
    except (OSError, StopIteration):
        return None


def reserve_check(size, reserve_gb):
    available = available_bytes()
    if available is not None and size > max(0, available - reserve_gb * 1024**3):
        raise MemoryError(f'Feature allocation {size/1024**3:.2f} GiB would consume the '
                          f'{reserve_gb:g} GiB host reserve; lower --max-cache-gb or reduce concurrent jobs')


class ArrayFeatures:
    def __init__(self, array, ids, size, stage, readout):
        self.cache = array.reshape(len(ids), -1)
        self.lookup = np.full(size, -1, dtype=np.int64)
        self.lookup[ids] = np.arange(len(ids))
        self.dim = self.cache.shape[1]
        self.bytes = self.cache.nbytes
        self.stage, self.readout = stage, readout

    def get(self, ids):
        rows = self.lookup[ids]
        if np.any(rows < 0):
            raise ValueError('Uncached feature requested')
        # Advanced indexing gives probes an independent array, not propagation state.
        return self.cache[rows]

    def batches(self, ids, batch):
        for start in range(0, len(ids), batch):
            yield self.get(ids[start:start+batch])


def stages(model):
    return ['preprocessed', 'embedding', 'block_input'] + [f'layer_{i:02d}' for i in range(1, model.depth+1)]


def step(model, name, value, h=None):
    if name == 'preprocessed':
        return model.preprocess(h)
    if name == 'embedding':
        return model.embed(value)
    if name == 'block_input':
        return model.block_input(model.preprocess(h), value)
    index = int(name.split('_')[1])
    value = model.blocks()[index-1](value)
    value = value[0] if isinstance(value, tuple) else value
    if index == model.depth and hasattr(model, 'terminal_norm'):
        value = model.terminal_norm(value)
    return value


def batch_states(model, h):
    value = None
    for name in stages(model):
        value = step(model, name, value, h)
        yield name, value


def readout_array(model, array, stage, kind):
    special = stage not in ('preprocessed', 'embedding') and bool(model.special)
    if kind in ('flat', 'all'):
        return array.reshape(len(array), -1)
    if kind in ('cls', 'summary'):
        if not special:
            raise ValueError('No special token at this stage')
        return array[:, 0].reshape(len(array), -1)
    channel = array[:, 1:] if special else array
    if kind == 'channel_all':
        return channel.reshape(len(array), -1)
    if kind == 'mean_pool':
        return channel.mean(1)
    raise ValueError(kind)


def inspect_shapes(dataset, model, args, ids):
    with torch.inference_mode():
        h = torch.from_numpy(dataset.batch(ids[:1])).to(args.device)
        return {s: tuple(v.shape[1:]) for s, v in batch_states(model, h)}


def budget_groups(dataset, model, specs, args, split, budgets):
    """Keep one group if possible; otherwise small nested budgets precede the large ones."""
    if model is None or args.feature_strategy == 'legacy' or args.feature_cache != 'ram':
        return [budgets]
    shapes = inspect_shapes(dataset, model, args, split['train'][:1])
    # Propagation needs full token state even when only CLS is read out.
    row = max(int(np.prod(shapes[s]))*4 for s in shapes)
    maximum = int(args.max_cache_gb*1024**3)//row - len(split['val']) - len(split['test'])
    sizes = {b: b or len(split['train']) for b in budgets}
    fits = [b for b in budgets if sizes[b] <= maximum]
    exceeds = [b for b in budgets if sizes[b] > maximum]
    return ([fits] if fits else []) + ([exceeds] if exceeds else [])


def providers(dataset, model, specs, args, ids, priority_ids):
    """Yield providers sequentially; advancing the iterator invalidates the old provider.

    all: one forward stores requested stages; layerwise: one FP32 state is updated
    in batches, with a second allocation only when shape changes; partial: old
    independent feature path with bounded, prioritised sample caching.
    """
    ids = np.unique(ids)
    if model is not None and any(s=='raw' for s,_ in specs):
        p=FeatureProvider(dataset,model,'raw','flat',args)
        p.prepare_subset(ids,priority_ids=priority_ids)
        yield 'raw','flat',p
        del p
        specs=[(s,r) for s,r in specs if s!='raw']
        if not specs:return
    limit = int(args.max_cache_gb*1024**3)
    strategy = args.feature_strategy
    if model is None or strategy == 'legacy' or args.feature_cache != 'ram':
        for stage, readout in specs:
            p = FeatureProvider(dataset, model, stage, readout, args)
            p.prepare_subset(ids, priority_ids=priority_ids)
            yield stage, readout, p
            del p
        return
    shapes = inspect_shapes(dataset, model, args, ids)
    requested = set(s for s, _ in specs)
    sizes = {s: len(ids)*int(np.prod(shape))*4 for s, shape in shapes.items()}
    total = sum(sizes[s] for s in requested)
    sequence = stages(model)
    sequence = sequence[:max(sequence.index(s) for s in requested)+1]
    # When two shape-changing stages cannot coexist, release the previous
    # stage after its probes and recompute this one transition from input.
    peak = max(sizes[s] for s in sequence)
    if strategy == 'auto':
        strategy = 'all' if total <= limit else ('layerwise' if peak <= limit else 'partial')
    if strategy == 'all' and total > limit:
        raise MemoryError('All-stage cache exceeds --max-cache-gb; choose auto/layerwise/partial')
    if strategy == 'layerwise' and peak > limit:
        strategy = 'partial'
    logging.info('Feature schedule strategy=%s rows=%d requested_all_GiB=%.3f propagation_peak_GiB=%.3f',
                 strategy, len(ids), total/1024**3, peak/1024**3)
    if strategy == 'partial':
        for stage, readout in specs:
            p = FeatureProvider(dataset, model, stage, readout, args)
            p.prepare_subset(ids, priority_ids=priority_ids)
            yield stage, readout, p
            del p
        return
    if strategy == 'all':
        reserve_check(total, args.host_reserve_gb)
        arrays = {s: np.empty((len(ids), *shapes[s]), np.float32) for s in requested}
        with torch.inference_mode():
            for offset in range(0, len(ids), args.batch_size):
                chunk = ids[offset:offset+args.batch_size]
                h = torch.from_numpy(dataset.batch(chunk)).to(args.device)
                for stage, value in batch_states(model, h):
                    if stage in arrays:
                        arrays[stage][offset:offset+len(chunk)] = value.cpu().numpy()
        for stage, readout in specs:
            yield stage, readout, ArrayFeatures(readout_array(model, arrays[stage], stage, readout), ids, dataset.size, stage, readout)
        return
    state = None
    for stage in sequence:
        shape = (len(ids), *shapes[stage])
        inplace = state is not None and state.shape == shape
        restart = state is None
        if not inplace and state is not None and state.nbytes+sizes[stage]>limit:
            logging.info('Releasing previous state before shape-changing %s to respect cache bound',stage)
            state=None
            output=None
            restart=True
        if not inplace:
            reserve_check(sizes[stage], args.host_reserve_gb)
        output = state if inplace else np.empty(shape, np.float32)
        with torch.inference_mode():
            for offset in range(0, len(ids), args.batch_size):
                chunk = ids[offset:offset+args.batch_size]
                # CPU execution also needs a copy: ResNet has in-place ReLUs.
                value = None if state is None else torch.from_numpy(state[offset:offset+len(chunk)].copy()).to(args.device)
                h = torch.from_numpy(dataset.batch(chunk)).to(args.device) if restart or stage in ('preprocessed', 'block_input') else None
                if restart and stage!='preprocessed':
                    for current,value in batch_states(model,h):
                        if current==stage:break
                else:
                    value = step(model, stage, value, h)
                output[offset:offset+len(chunk)] = value.cpu().numpy()
        state = output
        for wanted, readout in specs:
            if wanted == stage:
                yield stage, readout, ArrayFeatures(readout_array(model, state, stage, readout), ids, dataset.size, stage, readout)
