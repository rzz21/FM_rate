"""Bounded-memory path/CSI datasets and persistent spatial/group splits."""
from pathlib import Path
import json
import numpy as np
import h5py
from scipy.spatial import cKDTree
from sources.channel import cfr,noise
from utils import digest,write_json,sha256,resource_path

def make_split(position,group,ratios,seed,block_m=20,gap_m=5,spatial=True):
    if len(ratios)!=3 or not np.isclose(sum(ratios),1):raise ValueError('split ratios must sum to one')
    rng=np.random.default_rng(seed)
    cells=np.floor(position[:,:2]/block_m).astype(int) if spatial else np.asarray(group)[:,None]
    _,inverse=np.unique(cells,axis=0,return_inverse=True);inverse=inverse.reshape(-1);groups=np.unique(inverse);rng.shuffle(groups)
    cuts=np.rint(np.cumsum(ratios)[:2]*len(groups)).astype(int)
    if len(groups)<5:raise ValueError('Not enough independent spatial blocks/drops for split')
    assigned=np.empty(len(groups),int)
    for k,gs in enumerate(np.split(groups,cuts)):assigned[gs]=k
    membership=assigned[inverse]
    # Remove points closer than gap to any differently assigned point; conservative,
    # symmetric buffer leaves no retained cross-split pair within gap.
    keep=np.ones(len(position),bool)
    if spatial and gap_m>0:
        for k in range(3):
            a=np.flatnonzero(membership==k);b=np.flatnonzero(membership!=k)
            if len(a) and len(b):keep[a]=cKDTree(position[b,:2]).query(position[a,:2],k=1)[0]>=gap_m
    result={name:np.flatnonzero((membership==k)&keep).tolist() for k,name in enumerate(('train','val','test'))}
    if any(not v for v in result.values()):raise ValueError('Empty split after spatial buffer; adjust sampling/block/gap')
    return result

class ChannelDataset:
    def __init__(self,manifest,n_ant=32,n_sc=32,scs_hz=30000.,snr_db=20.,seed=0):
        self.path=Path(manifest).resolve();self.meta=json.loads(self.path.read_text())
        self.n_ant=n_ant;self.n_sc=n_sc;self.scs=scs_hz;self.snr=snr_db;self.seed=seed
        if n_ant not in (32,64) or n_sc not in (32,64,128):raise ValueError('Supported grid N32/64 K32/64/128')
        if self.meta['kind']=='csi' and not np.isclose(scs_hz,self.meta['scs_hz']):raise ValueError('Stored CSI frequency grid cannot change')
        self.base_n=self.meta.get('n_ant',64);self.base_k=self.meta.get('n_sc',128)
        if self.meta['kind']=='csi' and (n_ant>self.base_n or n_sc>self.base_k):raise ValueError('Requested grid exceeds stored CSI grid')
        self.shards=self.meta['shards'];self.ends=np.cumsum([x['count'] for x in self.shards]);self.size=int(self.ends[-1])
        self.index=np.load(self.path.parent/self.meta['index'])
        if len(self.index['sample_id'])!=self.size:raise ValueError('Index/shard count mismatch')
    def batch(self,indices,observed=True):
        ids=np.asarray(indices,dtype=int);out=np.empty((len(ids),self.n_ant,self.n_sc),np.complex64)
        mother_power=np.empty(len(ids),np.float32)
        shard_ids=np.searchsorted(self.ends,ids,side='right')
        for j in np.unique(shard_ids):
            pick=np.flatnonzero(shard_ids==j);local=ids[pick]-(self.ends[j-1] if j else 0)
            # h5py requires sorted indices; restore requested order, allow duplicates.
            unique,inv=np.unique(local,return_inverse=True)
            with h5py.File(resource_path(self.shards[j]['path']),'r') as f:
                if self.meta['kind']=='paths':
                    g=f['gain_real'][unique]+1j*f['gain_imag'][unique];t=f['delay'][unique];u=f['direction'][unique]
                    h=cfr(g,t,u,self.n_ant,self.n_sc,self.scs)
                    out[pick]=h[inv]
                    mother_power[pick]=f['mother_power'][unique][inv].reshape(-1)
                else:
                    a=(self.base_n-self.n_ant)//2;k=(self.base_k-self.n_sc)//2
                    h=f['h_real'][unique,a:a+self.n_ant,k:k+self.n_sc]+1j*f['h_imag'][unique,a:a+self.n_ant,k:k+self.n_sc]
                    out[pick]=h[inv];mother_power[pick]=f['mother_power'][unique][inv].reshape(-1)
        if observed and self.snr is not None:
            z=noise(out,self.index['sample_id'][ids],self.seed,self.snr)
            out+=z*np.sqrt(mother_power[:,None,None]/10**(self.snr/10))
        return out
    def split(self,path=None):
        p=Path(path) if path else self.path.parent/self.meta['split']
        obj=json.loads(p.read_text())
        if obj['dataset_id']!=self.meta['dataset_id'] or obj['index_sha256']!=sha256(self.path.parent/self.meta['index']):raise ValueError('Split dataset identity mismatch')
        result={k:np.asarray(obj[k],dtype=int) for k in ('train','val','test')}
        joined=np.concatenate(list(result.values()))
        if len(np.unique(joined))!=len(joined) or np.any(joined<0) or np.any(joined>=self.size):raise ValueError('Overlapping/invalid split')
        return result
