"""Shared data/model setup and feature extraction; no task or geometry execution."""
import argparse,json,logging,sys
from pathlib import Path
import numpy as np
import torch
from data import ChannelDataset
from models import build_model,checkpoint_path
from utils import ROOT,digest,sha256

class FeatureProvider:
    def __init__(self,dataset,model,stage,readout,args):
        self.dataset=dataset;self.model=model;self.stage=stage;self.readout=readout;self.args=args;self.cache=None
        first=self.extract(np.array([0]));self.dim=first.shape[1];self.bytes=dataset.size*self.dim*4
    def extract(self,ids):
        output=None
        with torch.inference_mode():
            for start in range(0,len(ids),self.args.batch_size):
                h=torch.from_numpy(self.dataset.batch(ids[start:start+self.args.batch_size])).to(self.args.device)
                if self.stage=='raw':z=torch.cat((h.real.flatten(1),h.imag.flatten(1)),1)
                else:z=self.model.feature(h,self.stage,self.readout)
                if output is None:output=np.empty((len(ids),z.shape[1]),np.float32)
                output[start:start+len(z)]=z.cpu().numpy()
        return output
    def prepare_subset(self,ids,priority_ids=None):
        """Bounded partial cache; validation/test have priority over training rows."""
        ids=np.unique(ids)
        if self.args.feature_cache=='ram':
            limit=int(self.args.max_cache_gb*1024**3)//(self.dim*4)
            priority=np.asarray([] if priority_ids is None else priority_ids,dtype=int)
            chosen=list(dict.fromkeys([*priority.tolist(),*ids.tolist()]))[:limit]
            chosen=np.asarray(chosen,dtype=int)
            if len(chosen):
                from layer_cache import reserve_check
                reserve_check(len(chosen)*self.dim*4,getattr(self.args,'host_reserve_gb',8))
                self.cache=self.extract(chosen)
                self.cache_lookup=np.full(self.dataset.size,-1,dtype=np.int64)
                self.cache_lookup[chosen]=np.arange(len(chosen))
        logging.info('stage %s/%s D=%d requested_GiB=%.3f cached_rows=%d/%d',self.stage,self.readout,self.dim,len(ids)*self.dim*4/1024**3,0 if self.cache is None else len(self.cache),len(ids))

    def prepare(self,path):
        budget=self.args.max_cache_gb*1024**3
        if self.args.feature_cache=='ram' and self.bytes<=budget:self.cache=np.empty((self.dataset.size,self.dim),np.float32)
        elif self.args.feature_cache=='disk':
            path=Path(path);path.mkdir(parents=True,exist_ok=True)
            file=path/f'{self.stage}_{self.readout}.npy'
            if file.exists():
                self.cache=np.load(file,mmap_mode='r')
                if self.cache.shape!=(self.dataset.size,self.dim) or self.cache.dtype!=np.float32:raise ValueError('Feature cache shape/dtype mismatch')
                logging.info('Reusing feature cache %s',file);return
            self.cache=np.lib.format.open_memmap(file.with_suffix('.partial.npy'),mode='w+',dtype=np.float32,shape=(self.dataset.size,self.dim))
        if self.cache is not None:
            for start in range(0,self.dataset.size,self.args.batch_size):
                ids=np.arange(start,min(start+self.args.batch_size,self.dataset.size));self.cache[ids]=self.extract(ids)
            if isinstance(self.cache,np.memmap):
                self.cache.flush();partial=Path(self.cache.filename);partial.replace(path/f'{self.stage}_{self.readout}.npy')
        logging.info('features %s/%s D=%d bytes=%d mode=%s',self.stage,self.readout,self.dim,self.bytes,'cache' if self.cache is not None else 'stream/recompute')
    def get(self,ids):
        if self.cache is None:return self.extract(ids)
        indices=self.cache_lookup[ids] if hasattr(self,'cache_lookup') else ids
        missing=indices<0
        if not np.any(missing):return np.asarray(self.cache[indices])
        output=np.empty((len(ids),self.dim),np.float32)
        output[~missing]=self.cache[indices[~missing]]
        output[missing]=self.extract(np.asarray(ids)[missing])
        return output
    def batches(self,ids,batch):
        for start in range(0,len(ids),batch):yield self.get(ids[start:start+batch])

def stage_specs(model,args):
    result=[]
    for stage in args.stages.split(','):
        if stage in ('raw','preprocessed'):
            if stage=='raw' or model is not None:result.append((stage,'flat'))
            continue
        if model is None:continue
        stages=[stage]
        if stage=='layers':
            layers=range(1,model.depth+1) if args.layers=='all' else ([model.depth] if args.layers=='last' else list(map(int,args.layers.split(','))))
            if any(i<1 or i>model.depth for i in layers):raise ValueError('Layer index outside backbone')
            stages=[f'layer_{i:02d}' for i in layers]
        elif stage not in ('embedding','block_input'):raise ValueError(f'Unknown stage {stage}')
        for name in stages:
            for readout in args.input_types.split(','):
                if readout in ('cls','summary') and (stage=='embedding' or model.special!=readout):continue
                if readout not in ('all','channel_all','cls','summary','mean_pool'):raise ValueError(readout)
                result.append((name,readout))
    return list(dict.fromkeys(result))

def calibrate(model,dataset,train,batch):
    if not hasattr(model,'cal_mean'):return
    total=0.;square=0.;count=0
    for i in range(0,len(train),batch):
        h=dataset.batch(train[i:i+batch]);v=np.concatenate((h.real.ravel(),h.imag.ravel())).astype(np.float64)
        total+=v.sum();square+=v@v;count+=len(v)
    mean=total/count;std=np.sqrt(max(square/count-mean*mean,1e-40))
    model.cal_mean.fill_(mean);model.cal_std.fill_(std)
    logging.info('WiFo calibration training pool only mean=%g std=%g; original unpublished statistics unavailable; internal AWGN disabled',mean,std)

def feature_statistics(provider,ids,batch):
    # Stable streaming parallel-variance update, float64 accumulators only O(D).
    count=0;mean=None;m2=None
    for x in provider.batches(ids,batch):
        x=x.astype(np.float64);bm=x.mean(0);bv=((x-bm)**2).sum(0);n=len(x)
        if mean is None:mean=bm;m2=bv;count=n
        else:
            delta=bm-mean;total=count+n;m2+=bv+delta*delta*count*n/total;mean+=delta*n/total;count=total
    std=np.sqrt(m2/max(count,1));std[std<1e-12]=1
    return mean.astype(np.float32),std.astype(np.float32)

def add_feature_arguments(p):
    p.add_argument('--config',default=str(ROOT/'configs/default.json'))
    p.add_argument('--dataset-manifest',required=True);p.add_argument('--split-index-file')
    p.add_argument('--model',choices=['raw','lwm','lwm11','lwma','wifo','swit','csi_mae','csi_clip'],required=True)
    p.add_argument('--checkpoint');p.add_argument('--model-size',choices=['tiny','little','small','base','large'],default='tiny')
    p.add_argument('--preprocess',choices=['native','aligned'],default='native');p.add_argument('--n-ant',type=int,default=32);p.add_argument('--n-sc',type=int,default=32);p.add_argument('--n-sc-cut',type=int)
    p.add_argument('--scs-hz',type=float,default=30000);p.add_argument('--noise-snr-db',default='none');p.add_argument('--static-repeat',type=int,default=16)
    p.add_argument('--stages',default='raw,preprocessed,embedding,block_input,layers');p.add_argument('--layers',default='all');p.add_argument('--input-types',default='channel_all,cls,summary,mean_pool')
    p.add_argument('--feature-strategy',choices=['auto','all','layerwise','partial','legacy'],default='auto')
    p.add_argument('--host-reserve-gb',type=float,default=8)
    p.add_argument('--random-init',action='store_true')
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--feature-cache',choices=['ram','none','disk'],default='ram');p.add_argument('--max-cache-gb',type=float,default=2);p.add_argument('--cache-dir')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--seed',type=int,default=42);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output-dir',default=str(ROOT/'outputs'/'first_static'));p.add_argument('--resume',action='store_true')
    return p

def prepare_dataset(args,dataset=None):
    snr=None if args.noise_snr_db.lower()=='none' else float(args.noise_snr_db)
    ds=ChannelDataset(args.dataset_manifest,args.n_ant,args.n_sc,args.scs_hz,snr,args.seed) if dataset is None else dataset.view(args.n_ant,args.n_sc,args.scs_hz,snr,args.seed)
    split=ds.split(args.split_index_file)
    cfg=vars(args).copy()
    cfg['environment']={'python':sys.version.split()[0],'numpy':np.__version__,'torch':torch.__version__}
    cfg['implementation_hash']=digest({str(p.relative_to(ROOT)):sha256(p) for p in sorted([*ROOT.glob('*.py'),*(ROOT/'models').rglob('*.py'),*(ROOT/'sources').glob('*.py')])})
    cfg['manifest_sha256']=sha256(args.dataset_manifest)
    cfg['split_sha256']=sha256(args.split_index_file or ds.path.parent/ds.meta.get('split','split.json'))
    if args.model!='raw':cfg['checkpoint_sha256']=sha256(checkpoint_path(args.model,args.model_size,args.checkpoint))
    return ds,split,cfg

def prepare_model(args,ds,split):
    model=None if args.model=='raw' else build_model(args.model,checkpoint=args.checkpoint,n_ant=args.n_ant,n_sc=args.n_sc,preprocess=args.preprocess,n_sc_cut=args.n_sc_cut,model_size=args.model_size,static_repeat=args.static_repeat,random_init=args.random_init).to(args.device)
    if model is not None:calibrate(model,ds,split['train'],args.batch_size)
    return model

def feature_identity(cfg):
    keys=('implementation_hash','manifest_sha256','split_sha256','n_ant','n_sc','scs_hz','noise_snr_db','seed','preprocess','n_sc_cut','random_init','model','model_size','static_repeat')
    result={k:cfg[k] for k in keys}
    result['checkpoint_sha256']=cfg.get('checkpoint_sha256')
    return result
