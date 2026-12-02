"""Count checkpoint parameter tensors; validate LWM variants against named_parameters.
WiFo/SWiT counts use audited parameter keys, not optimizer/teacher/loss state.
This is checkpoint parameter capacity, not the number receiving gradients in a given task.
"""
from pathlib import Path
import json, math, importlib.util
import torch
ROOT=Path(__file__).resolve().parents[1]
records=[]
for item in json.loads((ROOT/'weight_inspection.json').read_text()):
    name=item['file'].split('/')[0]
    group=next((g for g in item['groups'] if g['prefix']=='online_encoder'),item['groups'][0])
    shapes={k.removeprefix('module.'):v for k,v in group['shapes'].items()}
    prefixes=('Embedding.','blocks.','norm.','pos_embed_') if name=='WiFo' else ('backbone.',) if name=='SWiT' else ('embedding.','layers.')
    total=sum(math.prod(v) for v in shapes.values())
    encoder=sum(math.prod(v) for k,v in shapes.items() if k.startswith(prefixes))
    method='Checkpoint parameter keys audited against module source; no optimizer/EMA copy/loss buffers included.'
    if name in ('LWM','LWM1.1','LWMa'):
        spec=importlib.util.spec_from_file_location('audit_'+name, ROOT/name/'lwm_model.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        model=mod.lwm(element_length=16,d_model=64,max_len=129,n_layers=12) if name=='LWMa' else mod.lwm()
        sd=torch.load(ROOT/item['file'],map_location='cpu',weights_only=True)
        model.load_state_dict({k.removeprefix('module.'):v for k,v in sd.items()},strict=True)
        assert set(dict(model.named_parameters()))==set(shapes)
        assert sum(x.numel() for x in model.parameters())==total
        assert sum(x.numel() for x in model.parameters() if x.requires_grad)==total
        method='Strict checkpoint load; sum(p.numel() for p in model.parameters()); all parameters require_grad by default.'
    records.append(dict(file=item['file'],total_parameters=total,encoder_parameters=encoder,total_M=total/1e6,encoder_M=encoder/1e6,head_parameters=total-encoder,method=method))
(ROOT/'parameter_counts.json').write_text(json.dumps(records,indent=2,ensure_ascii=False))
for r in records:print(r['file'],f"total={r['total_M']:.6f}M encoder={r['encoder_M']:.6f}M")
