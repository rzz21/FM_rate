"""Small shared IO, identity and reproducibility helpers."""
from pathlib import Path
import json, hashlib, random, csv, os, tempfile
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE_ROOT=Path(os.environ.get('FM_BASE_ROOT','/home/zhizhen')).expanduser()
SCENARIO_ROOT=Path(os.environ.get('FM_SCENARIO_ROOT',str(BASE_ROOT/'scenarios'))).expanduser()
MODEL_ROOT=Path(os.environ.get('FM_MODEL_ROOT',str(ROOT/'model_source'))).expanduser()
SIONNA_PYTHON=os.environ.get('FM_SIONNA_PYTHON',str(ROOT/'.venv-sionna/bin/python'))

def resource_path(value):
    """Resolve archived resource paths after moving the project to another host."""
    path=Path(os.path.expandvars(str(value))).expanduser()
    old=Path('/home/zhizhen')
    if 'FM_BASE_ROOT' in os.environ and path.is_absolute():
        try:path=BASE_ROOT/path.relative_to(old)
        except ValueError:pass
    return path

def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()[:12]

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    def clean(x):
        if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,np.ndarray): return clean(x.tolist())
        if isinstance(x,np.generic): return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x): return None
        if isinstance(x,Path): return str(x)
        return x
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as f:
        f.write(json.dumps(clean(obj),ensure_ascii=False,indent=2)+'\n');tmp=f.name
    os.replace(tmp,path)

def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def load_weights(path):
    import torch
    import argparse
    # Only explicitly whitelisted metadata types from original SWiT checkpoints.
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),argparse.Namespace]):
        return torch.load(path,map_location='cpu',weights_only=True)

def parse_configured(parser,argv=None,source=False):
    """Known JSON defaults, then explicit CLI overrides (unknown config keys ignored)."""
    initial=parser.parse_args(argv)
    config=json.loads(Path(initial.config).read_text())
    values={k:v for k,v in config.items() if not isinstance(v,dict)}
    if source:values.update(config.get(initial.source,{}))
    else:
        values.update(config.get('probe',{}));values.update(config.get('storage',{}))
    valid={a.dest for a in parser._actions};values={k:v for k,v in values.items() if k in valid}
    for k,v in list(values.items()):
        if isinstance(v,list):values[k]=','.join(map(str,v))
    parser.set_defaults(**values)
    return parser.parse_args(argv)
