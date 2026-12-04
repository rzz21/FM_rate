from utils import MODEL_ROOT
"""Downstream selection, separate from the historical representation scan."""
from pathlib import Path
from utils import ROOT


def downstream_jobs(models, wifo_sizes, grids, swit_checkpoints, lwma_preprocess='native'):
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
            views=([lwma_preprocess] if lwma_preprocess!='both' or k==32 else ['native','aligned']) if model=='lwma' else ['aligned' if model in ('csi_mae','csi_clip') or model=='swit' and k!=32 else 'native']
            if views==['both']:views=['native']
            for size in (sizes if model=='wifo' else ['base' if model=='csi_mae' else 'tiny']):
                for checkpoint in (checkpoints if model=='swit' else [None]):
                    for view in views:
                        jobs.append(dict(model=model,model_size=size,checkpoint=checkpoint,n_ant=n,n_sc=k,preprocess=view,
                                         readouts='all,cls' if model in ('lwm','lwm11','lwma','csi_mae') else 'all'))
    return jobs


def estimated_job_cost(job):
    """Relative scheduling weight, not a runtime promise (large-cache regime)."""
    model=job['model'];grid=job['n_ant']*job['n_sc']/1024
    weights={'raw':.1,'lwm':2,'lwm11':3,'lwma':3,'swit':1,'csi_mae':3,'csi_clip':4}
    if model=='wifo':weight={'tiny':2,'little':4,'small':8,'base':16,'large':32}[job['model_size']]
    else:weight=weights[model]
    # Native LWMa always cuts to 32 delay bins.
    if model=='lwma' and job['preprocess']=='native':grid=job['n_ant']/32
    return grid*weight


def shard_jobs(jobs,spec):
    """Greedy cost-balanced disjoint partitions, deterministic on every server."""
    index,count=map(int,spec.split('/'))
    if count<1 or not 0<=index<count:raise ValueError('--job-shard uses zero-based INDEX/COUNT, e.g. 0/2')
    buckets=[[] for _ in range(count)];loads=[0.]*count
    for i in sorted(range(len(jobs)),key=lambda i:(-estimated_job_cost(jobs[i]),i)):
        target=min(range(count),key=lambda j:(loads[j],j));buckets[target].append(i);loads[target]+=estimated_job_cost(jobs[i])
    selected=set(buckets[index])
    return [j for i,j in enumerate(jobs) if i in selected],loads
