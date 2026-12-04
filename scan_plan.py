from utils import MODEL_ROOT
"""Downstream selection, separate from the historical representation scan."""
from pathlib import Path
from utils import ROOT


def downstream_jobs(models, wifo_sizes, grids, swit_checkpoints):
    models=set(models.split(','));sizes=wifo_sizes.split(',')
    known={'raw','lwm','lwm11','lwma','wifo','swit','csi_mae','csi_clip'}
    if models-known:raise ValueError(f'Unknown models: {models-known}')
    if set(sizes)-{'tiny','little','small','base','large'}:raise ValueError('Unknown WiFo sizes')
    selected={tuple(map(int,x.lower().split('x'))) for x in grids.split(',')}
    if selected-{(n,k) for n in (32,64) for k in (32,64,128)}:raise ValueError('Unsupported grid')
    checkpoints=[str((MODEL_ROOT/'SWiT'/x).resolve()) if not Path(x).is_absolute() else x for x in swit_checkpoints.split(',')]
    jobs=[]
    for n,k in sorted(selected):
        for model in ('raw','lwm','lwm11','lwma','wifo','swit','csi_mae','csi_clip'):
            if model not in models:continue
            if model=='lwm' and (n,k)!=(32,32):continue
            if model=='swit' and n!=64:continue
            views=['native','aligned'] if model=='lwma' and k!=32 else ['aligned' if model in ('csi_mae','csi_clip') or model=='swit' and k!=32 else 'native']
            for size in (sizes if model=='wifo' else ['base' if model=='csi_mae' else 'tiny']):
                for checkpoint in (checkpoints if model=='swit' else [None]):
                    for view in views:
                        jobs.append(dict(model=model,model_size=size,checkpoint=checkpoint,n_ant=n,n_sc=k,preprocess=view,
                                         readouts='all,cls' if model in ('lwm','lwm11','lwma','csi_mae') else 'all'))
    return jobs
