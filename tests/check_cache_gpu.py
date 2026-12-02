import sys,json,time,gc
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import build_model
from layer_cache import providers
from types import SimpleNamespace
from utils import write_json,ROOT
sys.path.insert(0,str(ROOT/'tests'))
from test_layer_cache import Dataset

torch.set_num_threads(2)
rows=[]
for name,size,n,k in [('lwm','tiny',32,32),('lwm11','tiny',64,128),('lwma','tiny',64,128),('wifo','base',64,128),('swit','tiny',64,128)]+[(name,'base',n,k) for name in ('csi_mae','csi_clip') for n in (32,64) for k in (32,64,128)]:
    started=time.time();ds=Dataset(n,k,4)
    m=build_model(name,n_ant=n,n_sc=k,preprocess='aligned',model_size=size).to('cuda:0')
    specs=[('preprocessed','flat'),('embedding','all'),('block_input','all'),(f'layer_{m.depth:02d}','all')]
    if m.special=='cls':specs.append((f'layer_{m.depth:02d}','cls'))
    from features import FeatureProvider
    a=SimpleNamespace(device='cuda:0',batch_size=2,feature_cache='ram',max_cache_gb=1,host_reserve_gb=0,feature_strategy='layerwise')
    ids=np.arange(ds.size)
    ref={pair:FeatureProvider(ds,m,*pair,a).extract(ids) for pair in specs}
    err=0.
    for stage,readout,p in providers(ds,m,specs,a,ids,ids):
        got=p.get(ids);err=max(err,float(np.max(np.abs(got-ref[(stage,readout)]))))
        np.testing.assert_allclose(got,ref[(stage,readout)],rtol=2e-5,atol=3e-6)
    rows.append(dict(model=name,size=size,grid=[n,k],max_abs_error=err,seconds=time.time()-started))
    print(rows[-1],flush=True)
    del m,p,ref;gc.collect();torch.cuda.empty_cache()
write_json(ROOT/'audit/cache_gpu_validation.json',{'device':torch.cuda.get_device_name(0),'tests':rows})
