"""Import canonical HDF5 shards from matlab/generate_quadriga.m."""
from pathlib import Path
import h5py
import numpy as np
from sources.channel import delay_spread

def inspect_shards(root):
    files=sorted(Path(root).glob('*.h5'))
    if not files:raise ValueError('No QuaDRiGa .h5 shards found')
    shards=[];metadata={k:[] for k in ('sample_id','position','los','delay_spread_s','group_id')}
    for path in files:
        with h5py.File(path,'r') as f:
            shape=f['h_real'].shape
            if len(shape)!=3 or shape[1] not in (32,64) or shape[2] not in (32,64,128):raise ValueError(f'{path}: expected [samples,N,K] from supported grid')
            if shards and (shape[1],shape[2])!=(shards[0]['n_ant'],shards[0]['n_sc']):raise ValueError('Import one N/K folder at a time, not mixed configurations')
            n=len(f['h_real'])
            for k in metadata:
                x=f[k][:];metadata[k].append(x.reshape(n,3) if k=='position' else x.reshape(n))
            if not np.isclose(float(f.attrs['fc_hz']),3.5e9) or not np.isclose(float(f.attrs['scs_hz']),30000.):raise ValueError('Unexpected fc/scs')
            shards.append({'path':str(path.resolve()),'count':n,'n_ant':shape[1],'n_sc':shape[2]})
    data={k:np.concatenate(v) for k,v in metadata.items()}
    if len(np.unique(data['sample_id']))!=len(data['sample_id']):raise ValueError('Duplicate sample IDs')
    if not set(np.unique(data['los'])).issubset({0,1}):raise ValueError('Invalid LoS labels')
    return shards,data


def scan_dataset(folder,scenario,seed,record_root):
    """Read one stored mother grid once into RAM; no new CSI cache files."""
    import copy,hashlib
    from data import make_split
    from memory_data import MemoryChannelDataset
    from utils import digest,write_json
    folder=Path(folder)
    if (folder/'N64_K128').is_dir():folder=folder/'N64_K128'
    shards,index=inspect_shards(folder)
    if any((s['n_ant'],s['n_sc'])!=(64,128) for s in shards):
        raise ValueError('QuaDRiGa scan requires the 64x128 mother grid')
    size=len(index['sample_id']);clean=np.empty((size,64,128),np.complex64);power=np.empty(size,np.float32)
    fingerprint=hashlib.sha256();offset=0
    for shard in shards:
        with h5py.File(shard['path'],'r') as f:
            n=shard['count'];sl=slice(offset,offset+n)
            clean[sl]=f['h_real'][:]+1j*f['h_imag'][:]
            power[sl]=f['mother_power'][:].reshape(-1)
            fingerprint.update(memoryview(np.ascontiguousarray(clean[sl])).cast('B'))
            offset+=n
    for k in sorted(index):fingerprint.update(k.encode());fingerprint.update(memoryview(np.ascontiguousarray(index[k])).cast('B'))
    fingerprint.update(memoryview(power).cast('B'))
    config=dict(source='quadriga',scenario=scenario,seed=seed,sample_num=size,split='independent_drop_60_20_20_v1',path_sha256=fingerprint.hexdigest())
    # Reuse the exact common mother-grid crop/noise implementation. No ray data
    # are fabricated: paths here contains sample IDs only, for deterministic noise.
    result=object.__new__(MemoryChannelDataset)
    result.size=size;result.index=index;result.paths={'sample_id':index['sample_id']}
    result._storage={'clean':clean,'observed':{}};result.power=power
    result.n_ant=64;result.n_sc=128;result.scs=30000.;result.snr=20.;result.seed=seed
    result._split={k:np.asarray(v,dtype=int) for k,v in make_split(index['position'],index['group_id'],[.6,.2,.2],seed,spatial=False).items()}
    result.content_hash=config['path_sha256']
    result.meta=dict(kind='memory_csi',dataset_id=f'quadriga_{scenario}_{digest(config)}',config=config,path_sha256=result.content_hash,counts={k:len(v) for k,v in result._split.items()})
    out=Path(record_root)/result.meta['dataset_id'];out.mkdir(parents=True,exist_ok=True);result.path=out/'memory_manifest.json'
    write_json(result.path,result.meta);write_json(out/'split.json',{k:index['sample_id'][v].tolist() for k,v in result._split.items()})
    print(f'QuaDRiGa {scenario}: {size} stored drops (sample-num does not resample stored CSI), split {result.meta["counts"]}',flush=True)
    return result
