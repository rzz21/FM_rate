from tasks import REGRESSION_TASKS
"""Independent frozen-feature probes; best validation head stays in RAM by default."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tasks import metrics
from utils import write_json,write_csv,seed_all

class Probe(nn.Module):
    def __init__(self,dim,outputs,kind='linear',hidden=128,dropout=.1):
        super().__init__()
        self.net=nn.Linear(dim,outputs) if kind=='linear' else nn.Sequential(nn.Linear(dim,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,outputs))
    def forward(self,x):return self.net(x)

from features import feature_statistics

def probe_statistics(provider,train,batch,mode):
    if mode=='raw':
        return np.zeros(provider.dim,dtype=np.float32),np.ones(provider.dim,dtype=np.float32)
    if mode not in ('centered','standardized','pca_remove','random_remove'):raise ValueError(mode)
    key=(tuple(train),batch)
    cached=getattr(provider,'statistics_cache',None)
    if cached is not None and cached[0]==key:mean,std=cached[1]
    else:
        mean,std=feature_statistics(provider,train,batch)
        provider.statistics_cache=(key,(mean,std))
    return mean,std if mode=='standardized' else np.ones_like(std)

class UnsupportedIntervention(ValueError):
    pass

def removal_basis(provider,train,mean,k,mode,seed,batch):
    """Streaming randomized PCA: O((N+D)*(k+8)) memory, never D x D.
    Removal keeps the original D coordinates. Random control is orthonormal.
    """
    if k<1 or k>=min(len(train),provider.dim):
        raise UnsupportedIntervention(f'k={k} requires k < min(N,D)={min(len(train),provider.dim)}')
    rng=np.random.default_rng(seed)
    if mode=='random_remove':
        return np.linalg.qr(rng.standard_normal((provider.dim,k)).astype(np.float32),mode='reduced')[0]
    q=min(k+8,len(train)-1,provider.dim)
    basis=np.linalg.qr(rng.standard_normal((provider.dim,q)).astype(np.float32),mode='reduced')[0]
    # Three subspace iterations, orthogonalize sample scores to stabilize conditioning.
    for _ in range(3):
        scores=np.empty((len(train),q),np.float32)
        for start in range(0,len(train),batch):
            x=provider.get(train[start:start+batch])-mean
            scores[start:start+len(x)]=x@basis
        scores=np.linalg.qr(scores,mode='reduced')[0]
        acc=np.zeros((provider.dim,q),np.float32)
        for start in range(0,len(train),batch):
            x=provider.get(train[start:start+batch])-mean
            acc+=x.T@scores[start:start+len(x)]
        basis=np.linalg.qr(acc,mode='reduced')[0]
    for start in range(0,len(train),batch):
        x=provider.get(train[start:start+batch])-mean
        scores[start:start+len(x)]=x@basis
    _,singular,vt=np.linalg.svd(scores,full_matrices=False)
    rank=int(np.sum(singular>max(float(singular[0]),1e-30)*1e-5))
    if k>rank:raise UnsupportedIntervention(f'k={k} exceeds estimated numerical rank {rank}')
    return (basis@vt[:k].T).astype(np.float32)

def run_probe(provider,split,targets,task,args,out,identity):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);seed_all(getattr(args,'init_seed',args.seed))
    train=split['train'];n=args.train_samples
    if n<0:raise ValueError('train-samples must be nonnegative (0 uses all training samples)')
    if n>len(train):raise ValueError(f'train-samples={n} exceeds pool {len(train)}')
    train=np.random.default_rng(getattr(args,'data_seed',None) if getattr(args,'data_seed',None) is not None else args.seed).permutation(train)[:n] if n else train
    y=targets[task];classes=(args.n_beams if task=='beam' else 2) if task not in REGRESSION_TASKS else 1
    if task=='los' and len(np.unique(y[train]))<2:raise ValueError('LoS training subset has only one class')
    head=Probe(provider.dim,classes,args.head_type,args.head_hidden_dim,args.head_dropout).to(args.device)
    basis=None
    loading=args.load_downstream_head
    if loading:
        obj=torch.load(loading,map_location='cpu',weights_only=True)
        if obj['identity']!=identity:raise ValueError('Loaded probe identity differs (weights/data/split/stage/task/config)')
        basis=obj.get('basis');basis=basis.numpy() if basis is not None else None
        head.load_state_dict(obj['state_dict'],strict=True);mean=obj['mean'].numpy();std=obj['std'].numpy();ym=obj['target_mean'];ys=obj['target_std'];best_epoch=obj['best_epoch']
    else:
        key=(tuple(train),args.probe_feature_transform,getattr(args,'pca_components',0),getattr(args,'data_seed',args.seed))
        cached=getattr(provider,'probe_transform_cache',None)
        if cached is not None and cached[0]==key:mean,std,basis=cached[1]
        else:
            mean,std=probe_statistics(provider,train,args.head_batch_size,args.probe_feature_transform)
            if args.probe_feature_transform in ('pca_remove','random_remove'):
                basis=removal_basis(provider,train,mean,args.pca_components,args.probe_feature_transform,args.data_seed,args.head_batch_size)
            provider.probe_transform_cache=(key,(mean,std,basis))
        ym=float(y[train].mean()) if task in REGRESSION_TASKS else 0.;ys=max(float(y[train].std()),1e-6) if task in REGRESSION_TASKS else 1.
    mean_t=torch.from_numpy(mean).to(args.device);std_t=torch.from_numpy(std).to(args.device)
    basis_t=torch.from_numpy(basis).to(args.device) if basis is not None else None
    def transform(t):
        t=(t-mean_t)/std_t
        return t-(t@basis_t)@basis_t.T if basis_t is not None else t
    loss_fn=nn.MSELoss() if task in REGRESSION_TASKS else nn.CrossEntropyLoss()
    def predict(ids):
        head.eval();outputs=[]
        with torch.no_grad():
            for x in provider.batches(ids,args.head_batch_size):
                t=torch.from_numpy(x).to(args.device);outputs.append(head(transform(t)).cpu().numpy())
        pred=np.concatenate(outputs)
        return pred*ys+ym if task in REGRESSION_TASKS else pred
    history=[]
    if not loading:
        optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        best=float('inf');best_state=None;stale=0
        for epoch in range(1,args.epochs+1):
            head.train();order=np.random.default_rng(getattr(args,'init_seed',args.seed)+epoch).permutation(train);losses=[]
            for start in range(0,len(order),args.head_batch_size):
                ids=order[start:start+args.head_batch_size];x=provider.get(ids)
                xt=transform(torch.from_numpy(x).to(args.device))
                target=torch.as_tensor((y[ids]-ym)/ys if task in REGRESSION_TASKS else y[ids],device=args.device,dtype=torch.float32 if task in REGRESSION_TASKS else torch.long)
                if task in REGRESSION_TASKS:target=target[:,None]
                optimizer.zero_grad(set_to_none=True);loss=loss_fn(head(xt),target)
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite probe loss')
                loss.backward();optimizer.step();losses.append(float(loss.detach())*len(ids))
            val=predict(split['val']);yt=y[split['val']]
            if task in REGRESSION_TASKS:vl=float(np.mean(((val.reshape(-1)-yt)/ys)**2))
            else:
                logits=torch.from_numpy(val);vl=float(nn.functional.cross_entropy(logits,torch.as_tensor(yt,dtype=torch.long)))
            history.append(dict(epoch=epoch,train_loss=sum(losses)/len(train),val_loss=vl))
            if vl<best:
                best=vl;best_epoch=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
            else:stale+=1
            if stale>=args.patience:break
        if best_state is None:raise RuntimeError('No valid probe checkpoint')
        head.load_state_dict(best_state)
        del optimizer
        if args.save_downstream_head:
            torch.save(dict(state_dict=best_state,identity=identity,basis=torch.from_numpy(basis) if basis is not None else None,mean=torch.from_numpy(mean),std=torch.from_numpy(std),target_mean=ym,target_std=ys,best_epoch=best_epoch),out/'best.pt')
    result=dict(task=task,stage=provider.stage,readout=provider.readout,feature_dim=provider.dim,output_dim=classes,pca_components=basis.shape[1] if basis is not None else 0,head_parameters=sum(p.numel() for p in head.parameters()),train_samples=len(train),validation_samples=len(split['val']),best_epoch=best_epoch,target_mean=ym,target_std=ys,probe_feature_transform=args.probe_feature_transform,feature_statistics_source='none' if args.probe_feature_transform=='raw' else 'probe training subset only',saved_head=bool(args.save_downstream_head),identity=identity)
    for name,ids in [('train',train),('val',split['val']),('test',split['test'])]:
        result[name]=metrics(task,predict(ids),y[ids],targets.get('gains',None)[ids] if task=='beam' else None)
    write_json(out/'metrics.json',result);write_csv(out/'history.csv',history)
    return result
