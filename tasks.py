import numpy as np
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,r2_score

REGRESSION_TASKS={'delay','dominant_direction','angular_spread','dominant_delay'}
TASKS={'beam','los',*REGRESSION_TASKS}
PHYSICAL_KEYS=('dominant_direction','angular_spread','dominant_delay')

def path_targets(gain,delay,direction):
    """World-y ULA departure direction; dominant path is maximal power.

    Exact power ties use the smallest y direction, then earliest delay, so
    arbitrary ray storage order cannot change a tied label.
    """
    power=np.abs(gain.astype(np.complex128))**2
    valid=power>0
    if np.any(power.sum(1)<=0):raise ValueError('Physical labels require nonzero paths')
    u=np.where(valid,direction[...,1],0).astype(np.float64)
    tau=np.where(valid,delay,0).astype(np.float64)
    order=np.lexsort((tau,u,-power),axis=1);dominant=order[:,0]
    weights=power/power.sum(1,keepdims=True);mean=(weights*u).sum(1)
    return dict(dominant_direction=u[np.arange(len(u)),dominant],
                angular_spread=np.sqrt((weights*(u-mean[:,None])**2).sum(1)),
                dominant_delay=tau[np.arange(len(u)),dominant]*1e9)

def physical_labels(dataset,indices):
    if all(k in dataset.index for k in PHYSICAL_KEYS):
        return {k:dataset.index[k][indices] for k in PHYSICAL_KEYS}
    if hasattr(dataset,'paths') and 'gain' in dataset.paths:
        p=dataset.paths
        return path_targets(p['gain'][indices],p['delay'][indices],p['direction'][indices])
    if dataset.meta['kind']!='paths':
        raise ValueError('New physical probes require path gains/delays/departure directions; existing QuaDRiGa CSI-only exports do not contain these labels. Re-export path labels before using these tasks.')
    import h5py
    from utils import resource_path
    result={k:np.empty(len(indices),np.float64) for k in PHYSICAL_KEYS}
    shard_ids=np.searchsorted(dataset.ends,indices,side='right')
    for j in np.unique(shard_ids):
        pick=np.flatnonzero(shard_ids==j);local=indices[pick]-(dataset.ends[j-1] if j else 0)
        with h5py.File(resource_path(dataset.shards[j]['path']),'r') as f:
            for start in range(0,len(pick),256):
                sl=slice(start,start+256);unique,inv=np.unique(local[sl],return_inverse=True)
                labels=path_targets(f['gain_real'][unique]+1j*f['gain_imag'][unique],f['delay'][unique],f['direction'][unique])
                for k in result:result[k][pick[sl]]=labels[k][inv]
    return result

def beam_gains(h,n_beams=64):
    n=h.shape[1];pos=np.arange(n)-(n-1)/2;u=-1+2*np.arange(n_beams)/n_beams
    # Received scalar H @ w; w conjugate to positive-phase steering response.
    w=np.exp(-1j*np.pi*pos[:,None]*u[None,:])/np.sqrt(n)
    return np.abs(np.einsum('bnk,nc->bck',h,w,optimize=True))**2

def labels(dataset,indices,n_beams=64,beam_target='gain',metric_snr_db=10,batch_size=128,tasks=None):
    requested=set(tasks.split(',') if isinstance(tasks,str) else tasks or ('beam','los','delay'))
    if requested-TASKS:raise ValueError(f'Unknown tasks: {requested-TASKS}')
    extra=physical_labels(dataset,np.asarray(indices,dtype=int)) if requested.intersection(PHYSICAL_KEYS) else {}
    if 'beam' not in requested:
        return dict(los=dataset.index['los'][indices].astype(np.int64),delay=dataset.index['delay_spread_s'][indices]*1e9,**extra)
    gains=[];targets=[]
    for start in range(0,len(indices),batch_size):
        h=dataset.batch(indices[start:start+batch_size],observed=False)
        g=beam_gains(h,n_beams);avg=g.mean(-1);gains.append(avg)
        score=avg if beam_target=='gain' else np.log2(1+10**(metric_snr_db/10)*g/np.maximum((np.abs(h)**2).sum(1).mean(-1)[:,None,None],1e-30)).mean(-1)
        targets.append(score.argmax(1))
    return {'beam':np.concatenate(targets),'los':dataset.index['los'][indices].astype(np.int64),'delay':dataset.index['delay_spread_s'][indices]*1e9,'gains':np.concatenate(gains),**extra}

def metrics(task,pred,y,gains=None):
    if task in REGRESSION_TASKS:
        pred=pred.reshape(-1);e=pred-y
        suffix='ns' if task in ('delay','dominant_delay') else 'u'
        out={f'mae_{suffix}':float(np.abs(e).mean()),f'rmse_{suffix}':float(np.sqrt((e*e).mean())),
             'r2':float(r2_score(y,pred)) if len(y)>1 else None}
        if task!='dominant_direction':out['negative_fraction']=float((pred<0).mean())
        else:out['out_of_range_fraction']=float((np.abs(pred)>1).mean())
        return out
    choice=pred.argmax(1);out={'accuracy':float((choice==y).mean()),'n':len(y)}
    if task=='los':
        out.update(balanced_accuracy=float(balanced_accuracy_score(y,choice)),class_counts=np.bincount(y,minlength=2).tolist())
        out['auroc']=float(roc_auc_score(y,pred[:,1]-pred[:,0])) if len(np.unique(y))==2 else None
    else:
        out['top3']=float(np.any(np.argsort(pred,axis=1)[:,-min(3,pred.shape[1]):]==y[:,None],axis=1).mean())
        ratio=gains[np.arange(len(y)),choice]/np.maximum(gains.max(1),1e-30)
        out.update(normalized_gain=float(ratio.mean()),gain_loss_db=float((-10*np.log10(np.maximum(ratio,1e-30))).mean()))
    return out
