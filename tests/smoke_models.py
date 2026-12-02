"""Actual checkpoint matrix + largest-config GPU allocation; no performance claim."""
import sys,time,json,gc,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from models import build_model,UnsupportedConfiguration
from utils import ROOT,write_json
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(2);rows=[]
for name,size in [('lwm','tiny'),('lwm11','tiny'),('lwma','tiny'),('swit','tiny')]+[('wifo',s) for s in ['tiny','little','small','base','large']]:
    for n in [32,64]:
        for k in [32,64,128]:
            row=dict(model=name,size=size,n_ant=n,n_sc=k,device=a.device)
            try:
                model=build_model(name,model_size=size,n_ant=n,n_sc=k,preprocess='aligned').to(a.device)
                if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
                start=time.time()
                with torch.inference_mode():
                    h=torch.randn(1,n,k,dtype=torch.complex64,device=a.device)*1e-5
                    for stage in ['preprocessed','embedding','block_input',f'layer_{model.depth:02d}']:
                        x=model.feature(h,stage,'channel_all');assert torch.isfinite(x).all()
                    if model.special:assert torch.isfinite(model.feature(h,f'layer_{model.depth:02d}',model.special)).all()
                if a.device.startswith('cuda'):torch.cuda.synchronize()
                row.update(status='pass',last_full_shape=list(x.shape),seconds=time.time()-start,peak_cuda_mib=torch.cuda.max_memory_allocated()/1024**2 if a.device.startswith('cuda') else None)
                del model,h,x;gc.collect()
                if a.device.startswith('cuda'):torch.cuda.empty_cache()
            except UnsupportedConfiguration as e:row.update(status='unsupported',reason=str(e))
            except Exception as e:row.update(status='failed',reason=repr(e))
            rows.append(row);print(row,flush=True)
write_json(ROOT/'outputs'/f'model_smoke_{a.device.replace(":","_")}.json',rows)
if any(r['status']=='failed' for r in rows):raise SystemExit(1)
