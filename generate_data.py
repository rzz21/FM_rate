from utils import SCENARIO_ROOT,SIONNA_PYTHON
"""Prepare path shards / import QuaDRiGa, then persist an immutable split."""
import argparse,json,zipfile,os
from pathlib import Path
import numpy as np
import h5py
from sources.channel import cfr,delay_spread
from data import make_split
from utils import parse_configured,ROOT,digest,write_json,sha256

def write_path_shard(path,data,scs):
    valid=(np.abs(data['gain'])**2).sum(1)>0
    data={k:v[valid] for k,v in data.items()}
    if not len(data['gain']):return None
    g=data['gain'];ds=delay_spread(g,data['delay']);power=[]
    for b in range(0,len(g),64):power.extend((np.abs(cfr(g[b:b+64],data['delay'][b:b+64],data['direction'][b:b+64],64,128,scs))**2).mean((1,2)))
    tmp=path.with_suffix('.tmp')
    with h5py.File(tmp,'w') as f:
        for k,v in dict(gain_real=g.real,gain_imag=g.imag,delay=data['delay'],direction=data['direction'],mother_power=np.array(power,dtype=np.float32),sample_id=data['sample_id'],position=data['position'],los=data['los'],delay_spread_s=ds,group_id=data.get('group_id',data['sample_id'])).items():
            f.create_dataset(k,data=v,chunks=True,compression='lzf')
    os.replace(tmp,path);return {'path':str(path.resolve()),'count':len(g)}

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/default.json'))
    p.add_argument('--source',choices=['deepmimo','sionna','quadriga','synthetic'],required=True)
    p.add_argument('--scenario',required=True);p.add_argument('--scenario-root',default=str(SCENARIO_ROOT))
    p.add_argument('--sample-num',type=int,default=20000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--shard-size',type=int,default=512);p.add_argument('--resume',action='store_true')
    p.add_argument('--split-ratios',default='0.6,0.2,0.2');p.add_argument('--spatial-block-m',type=float,default=20);p.add_argument('--split-gap-m',type=float,default=5)
    p.add_argument('--fc-hz',type=float,default=3.5e9);p.add_argument('--scs-hz',type=float,default=30000.)
    p.add_argument('--deepmimo-version',choices=['auto','v3','v4'],default='auto');p.add_argument('--tx-set',default='t001_tx000_r000');p.add_argument('--bs',type=int,default=1)
    p.add_argument('--import-path');p.add_argument('--output-dir')
    p.add_argument('--scene-xml');p.add_argument('--tx-position',default='8.5,21,27');p.add_argument('--rx-bounds',default='-150,150,-150,150');p.add_argument('--rx-height',type=float,default=1.5)
    p.add_argument('--trace-batch-size',type=int,default=32);p.add_argument('--max-depth',type=int,default=3);p.add_argument('--samples-per-src',type=int,default=1000000)
    p.add_argument('--candidate-factor',type=int,default=8,help='Sionna maximum candidate positions per requested valid sample')
    p.add_argument('--n-paths',type=int,default=6)
    return p

def main(argv=None):
    a=parse_configured(parser(),argv,source=True)
    if min(a.sample_num,a.shard_size,a.trace_batch_size,a.n_paths)<=0:raise ValueError('Counts must be positive')
    cfg=vars(a).copy();cfg.pop('resume');cfg.pop('output_dir')
    ident=f'{a.source}_{a.scenario}_{digest(cfg)}';root=Path(a.scenario_root).resolve()
    out=Path(a.output_dir).resolve() if a.output_dir else ROOT/'data'/ident
    if (out/'manifest.json').exists():
        if a.resume:
            previous=json.loads((out/'manifest.json').read_text())
            if previous['config']!=cfg:raise ValueError('Existing manifest configuration differs')
            print(out/'manifest.json');return
        raise FileExistsError(f'{out}: use --resume or a different configuration')
    out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(a.seed)
    shardroot=root/('sionna_paths' if a.source=='sionna' else 'fm_paths')/ident
    shardroot.mkdir(parents=True,exist_ok=True);shards=[]
    if a.source=='quadriga':
        from sources.quadriga import inspect_shards
        if not a.import_path:raise ValueError('--import-path required')
        shards,index=inspect_shards(a.import_path);kind='csi'
    else:
        kind='paths'
        if a.source=='deepmimo':
            from sources.deepmimo import load_v4,load_v3
            folder=root/a.scenario
            if not folder.exists():
                zpath=root/'_downloads'/f'{a.scenario}.zip'
                with zipfile.ZipFile(zpath) as z:
                    for item in z.namelist():
                        if not (folder/item).resolve().is_relative_to(folder.resolve()):raise ValueError('Unsafe zip path')
                    z.extractall(folder)
            version=a.deepmimo_version
            if version=='auto':version='v4' if list(folder.glob('power_*.mat')) else 'v3'
            if version=='v4':
                params=json.loads((folder/'params.json').read_text())
                fc=params['rt_params']['frequency']
                if not np.isclose(fc,a.fc_hz):raise ValueError('DeepMIMO carrier fixed by ray tracing')
                data=load_v4(folder,a.tx_set)
            else:
                from scipy.io import loadmat
                fc=float(loadmat(folder/f'{a.scenario}.params.mat',simplify_cells=True)['carrier_freq'])
                if not np.isclose(fc,a.fc_hz):raise ValueError('DeepMIMO carrier fixed by ray tracing')
                data=load_v3(folder,a.scenario,a.bs)
            valid=np.flatnonzero((np.abs(data['gain'])**2).sum(1)>0);rng.shuffle(valid);valid=valid[:a.sample_num]
            data={k:v[valid] for k,v in data.items()}
            batches=((i,{k:v[i:i+a.shard_size] for k,v in data.items()}) for i in range(0,len(valid),a.shard_size))
        elif a.source=='synthetic':
            n=a.sample_num;p=a.n_paths;los=rng.integers(0,2,n);tau=np.sort(rng.uniform(0,500e-9,(n,p)),axis=1)
            gain=(rng.normal(size=(n,p))+1j*rng.normal(size=(n,p))).astype(np.complex64)*1e-5
            phi=rng.uniform(-np.pi,np.pi,(n,p));u=np.stack((np.cos(phi),np.sin(phi),np.zeros_like(phi)),-1).astype(np.float32)
            data=dict(gain=gain,delay=tau,direction=u,los=los,position=np.column_stack((rng.uniform(-500,500,(n,2)),np.ones(n)*1.5)),sample_id=np.arange(n))
            batches=((i,{k:v[i:i+a.shard_size] for k,v in data.items()}) for i in range(0,n,a.shard_size))
        else:
            from sources.sionna import trace_batches
            bounds=list(map(float,a.rx_bounds.split(',')));candidates=a.sample_num*a.candidate_factor
            positions=np.column_stack((rng.uniform(bounds[0],bounds[1],candidates),rng.uniform(bounds[2],bounds[3],candidates),np.full(candidates,a.rx_height)))
            xml=Path(a.scene_xml) if a.scene_xml else root/'sionna'/a.scenario/f'{a.scenario}.xml'
            # Resuming tracing skips existing batch files before invoking the solver.
            start=0
            if a.resume:
                while start<candidates and ((shardroot/f'{start:08d}.h5').exists() or (shardroot/f'{start:08d}.empty').exists()):
                    q=shardroot/f'{start:08d}.h5'
                    count=0
                    if q.exists():
                        with h5py.File(q,'r') as f:count=len(f['sample_id'])
                    if count:shards.append(dict(path=str(q),count=count))
                    start+=a.trace_batch_size
            batches=trace_batches(xml,positions,list(map(float,a.tx_position.split(','))),a.fc_hz,a.max_depth,a.trace_batch_size,a.seed,a.samples_per_src,start)
        for offset,batch in batches:
            remaining=a.sample_num-sum(x['count'] for x in shards)
            if remaining<=0:break
            valid=np.flatnonzero((np.abs(batch['gain'])**2).sum(1)>0)[:remaining]
            batch={k:v[valid] for k,v in batch.items()}
            path=shardroot/f'{offset:08d}.h5'
            if path.exists() and a.resume:
                with h5py.File(path,'r') as f:entry=dict(path=str(path),count=len(f['sample_id']))
            else:entry=write_path_shard(path,batch,a.scs_hz)
            if entry:shards.append(entry)
            else:path.with_suffix('.empty').touch()
            print(f'prepared {offset}: {entry["count"] if entry else 0} valid',flush=True)
        if not shards:raise ValueError('No valid channels')
        index={k:[] for k in ('sample_id','position','los','delay_spread_s','group_id')}
        for shard in shards:
            with h5py.File(shard['path'],'r') as f:
                for k in index:index[k].append(f[k][:])
        index={k:np.concatenate(v) for k,v in index.items()}
    for shard in shards:shard['sha256']=sha256(shard['path'])
    np.savez(out/'index.npz',**index)
    split=make_split(index['position'],index['group_id'],list(map(float,a.split_ratios.split(','))),a.seed,a.spatial_block_m,a.split_gap_m,spatial=a.source in ('deepmimo','sionna'))
    write_json(out/'split.json',dict(dataset_id=ident,index_sha256=sha256(out/'index.npz'),**split))
    write_json(out/'manifest.json',dict(schema_version=1,dataset_id=ident,kind=kind,n_ant=shards[0].get('n_ant',64),n_sc=shards[0].get('n_sc',128),source=a.source,index='index.npz',split='split.json',shards=shards,fc_hz=a.fc_hz,scs_hz=a.scs_hz,config=cfg,units={'gain':'dimensionless voltage','delay':'s','position':'m','direction':'departure unit vector'},array='centered y ULA half wavelength',cfr_scale='physical sum; no 1/sqrt(Nfft)',counts={k:len(v) for k,v in split.items()}))
    print(out/'manifest.json',flush=True)
if __name__=='__main__':main()
