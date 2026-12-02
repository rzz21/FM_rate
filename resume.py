"""Whole-configuration continuation with explicit implementation compatibility."""
import json
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import fcntl
from utils import ROOT,digest,sha256

OPERATIONAL={'implementation_hash','resume','output_dir','device','max_cache_gb','feature_strategy',
             'host_reserve_gb','cache_dir','feature_cache','compatible_resume','config'}


def scientific_config(config):
    # Keep dataset/manifest/split hashes, probe settings, dtype environment and
    # extraction batch size. Device/cache/execution strategy do not define science.
    return {k:v for k,v in config.items() if k not in OPERATIONAL}


def allowed_hashes(current):
    path=ROOT/'audit/resume_compatibility.json'
    if not path.exists():return {current}
    obj=json.loads(path.read_text())
    if obj['validated_implementation_hash']!=current:return {current}
    return {current,*obj['legacy_implementation_hashes']}


def expected_results(config):
    from features import stage_specs
    from downstream import stage_treatments,parse_budgets
    models={'lwm':(12,'cls'),'lwm11':(12,'cls'),'lwma':(12,'cls'),'wifo':(8 if config['model_size']=='large' else 6,None),
            'swit':(1,'summary'),'csi_mae':(12,'cls'),'csi_clip':(16,None)}
    a=SimpleNamespace(**config)
    m=None if a.model=='raw' else SimpleNamespace(depth=models[a.model][0],special=models[a.model][1])
    for stage,readout in stage_specs(m,a):
        for round_name,transform,k in stage_treatments(a,stage,m):
            for budget in parse_budgets(a.train_budgets) if a.train_budgets else [a.train_samples]:
                # Full-pool runs cannot be validated from the legacy config alone.
                if budget==0:return
                name=transform+(f'_k{k}' if transform.endswith('_remove') else '')
                for task in a.tasks.split(','):
                    yield Path('probes')/f'{stage}_{readout}'/task/f'n{budget}'/a.head_type/round_name/name


def completed_match(parent, config):
    permitted=allowed_hashes(config['implementation_hash'])
    for path in sorted(Path(parent).glob('*/config.json')):
        status=path.parent/'status.json'
        try:
            if not status.exists() or json.loads(status.read_text()).get('status')!='complete':continue
            old=json.loads(path.read_text())
            if old.get('implementation_hash') not in permitted:continue
            if scientific_config(old)!=scientific_config(config):continue
            expected=list(expected_results(old))
            if not expected:continue
            if all((path.parent/p/'metrics.json').exists() or (path.parent/p/'skipped.json').exists() for p in expected):
                return path.parent
        except (ValueError,KeyError,TypeError):
            continue
    return None


@contextmanager
def job_lock(root,key,blocking=False):
    """Prevent two processes from working on the same scene/configuration."""
    path=Path(root)/'.locks'/f'{digest(key)}.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:raise RuntimeError(f'Configuration already running in another process: {key}')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def aggregate_configs(root):
    """Keep all run statuses, but use one scientifically equivalent run for metrics."""
    files=sorted((Path(root)/'runs').rglob('config.json'))
    compatibility=ROOT/'audit/resume_compatibility.json'
    approved=set()
    if compatibility.exists():
        obj=json.loads(compatibility.read_text())
        approved={obj['validated_implementation_hash'],*obj['legacy_implementation_hashes']}
    groups={}
    for f in files:
        c=json.loads(f.read_text());h=c.get('implementation_hash')
        key=digest(scientific_config(c)) if h in approved else digest(c)
        status=f.parent/'status.json'
        complete=status.exists() and json.loads(status.read_text()).get('status')=='complete'
        rank=(complete,f.stat().st_mtime_ns)
        if key not in groups or rank>groups[key][0]:groups[key]=(rank,f)
    return files,{v[1] for v in groups.values()}
