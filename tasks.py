import numpy as np
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,r2_score

def beam_gains(h,n_beams=64):
    n=h.shape[1];pos=np.arange(n)-(n-1)/2;u=-1+2*np.arange(n_beams)/n_beams
    # Received scalar H @ w; w conjugate to positive-phase steering response.
    w=np.exp(-1j*np.pi*pos[:,None]*u[None,:])/np.sqrt(n)
    return np.abs(np.einsum('bnk,nc->bck',h,w,optimize=True))**2

def labels(dataset,indices,n_beams=64,beam_target='gain',metric_snr_db=10,batch_size=128):
    gains=[];targets=[]
    for start in range(0,len(indices),batch_size):
        h=dataset.batch(indices[start:start+batch_size],observed=False)
        g=beam_gains(h,n_beams);avg=g.mean(-1);gains.append(avg)
        score=avg if beam_target=='gain' else np.log2(1+10**(metric_snr_db/10)*g/np.maximum((np.abs(h)**2).sum(1).mean(-1)[:,None,None],1e-30)).mean(-1)
        targets.append(score.argmax(1))
    return {'beam':np.concatenate(targets),'los':dataset.index['los'][indices].astype(np.int64),'delay':dataset.index['delay_spread_s'][indices]*1e9,'gains':np.concatenate(gains)}

def metrics(task,pred,y,gains=None):
    if task=='delay':
        pred=pred.reshape(-1);e=pred-y
        return dict(mae_ns=float(np.abs(e).mean()),rmse_ns=float(np.sqrt((e*e).mean())),r2=float(r2_score(y,pred)) if len(y)>1 else None,negative_fraction=float((pred<0).mean()))
    choice=pred.argmax(1);out={'accuracy':float((choice==y).mean()),'n':len(y)}
    if task=='los':
        out.update(balanced_accuracy=float(balanced_accuracy_score(y,choice)),class_counts=np.bincount(y,minlength=2).tolist())
        out['auroc']=float(roc_auc_score(y,pred[:,1]-pred[:,0])) if len(np.unique(y))==2 else None
    else:
        out['top3']=float(np.any(np.argsort(pred,axis=1)[:,-min(3,pred.shape[1]):]==y[:,None],axis=1).mean())
        ratio=gains[np.arange(len(y)),choice]/np.maximum(gains.max(1),1e-30)
        out.update(normalized_gain=float(ratio.mean()),gain_loss_db=float((-10*np.log10(np.maximum(ratio,1e-30))).mean()))
    return out
