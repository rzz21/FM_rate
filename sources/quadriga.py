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
