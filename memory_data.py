from utils import SCENARIO_ROOT,SIONNA_PYTHON
"""Ephemeral path datasets: raw scenes -> RAM -> online CFR; no generated data files."""
import copy,hashlib,io,json,struct,subprocess,sys
from pathlib import Path
import numpy as np
from data import make_split
from sources.channel import cfr,noise,delay_spread
from utils import ROOT,digest,sha256,write_json

class MemoryChannelDataset:
    def __init__(self,paths,config,record_root):
        self.paths=paths;self.size=len(paths['gain'])
        self.index={k:paths[k] for k in ('sample_id','position','los')}
        self.index['group_id']=paths['sample_id']
        self.index['delay_spread_s']=delay_spread(paths['gain'],paths['delay'])
        self._split={k:np.asarray(v,dtype=int) for k,v in make_split(paths['position'],paths['sample_id'],[.6,.2,.2],config['seed'],config.get('spatial_block_m',20),config.get('split_gap_m',5)).items()}
        h=hashlib.sha256()
        for key in sorted(paths):
            arr=np.ascontiguousarray(paths[key]);h.update(key.encode());h.update(str(arr.shape).encode());h.update(memoryview(arr).cast('B'))
        self.content_hash=h.hexdigest()
        self.meta=dict(kind='memory_paths',dataset_id=f"{config['source']}_{config['scenario']}_{digest(config)}",config=config,path_sha256=self.content_hash,counts={k:len(v) for k,v in self._split.items()})
        folder=Path(record_root)/self.meta['dataset_id'];folder.mkdir(parents=True,exist_ok=True)
        self.path=folder/'memory_manifest.json'
        if self.path.exists() and json.loads(self.path.read_text())['path_sha256']!=self.content_hash:
            raise ValueError(f'Data fingerprint mismatch for {self.meta["dataset_id"]}: regenerated paths differ from {self.path}. Existing records were preserved; investigate solver determinism, backend versions and scene changes before reusing results.')
        # Small audit records only. No path arrays/CSI written here.
        write_json(self.path,self.meta)
        write_json(folder/'split.json',{k:paths['sample_id'][v].tolist() for k,v in self._split.items()})
        self.power=np.full(self.size,np.nan,np.float32)
        self._storage={'clean':None,'observed':{}}
        self.n_ant=64;self.n_sc=128;self.scs=30000.;self.snr=20.;self.seed=config['seed']
    def view(self,n_ant,n_sc,scs_hz=30000.,snr_db=20.,seed=42):
        if n_ant not in (32,64) or n_sc not in (32,64,128):raise ValueError('Unsupported physical grid')
        if scs_hz!=30000:raise ValueError('Shared noise mother grid uses 30kHz spacing')
        result=copy.copy(self);result.n_ant=n_ant;result.n_sc=n_sc;result.scs=scs_hz;result.snr=snr_db;result.seed=seed
        return result
    def batch(self,ids,observed=True):
        ids=np.asarray(ids,dtype=int);p=self.paths
        # One physical mother grid in RAM, shared by every shallow view/model.
        # At 30k samples: clean+observed complex64 grids total ~3.66 GiB.
        if self._storage['clean'] is None:
            clean=np.empty((self.size,64,128),np.complex64)
            for start in range(0,self.size,128):
                sl=slice(start,min(start+128,self.size))
                clean[sl]=cfr(p['gain'][sl],p['delay'][sl],p['direction'][sl],64,128,self.scs)
                self.power[sl]=(np.abs(clean[sl])**2).mean((1,2))
            self._storage['clean']=clean
        mother=self._storage['clean']
        if observed and self.snr is not None:
            key=(self.seed,self.snr)
            if key not in self._storage['observed']:
                # Keep only the current observation condition, never grow with seeds.
                self._storage['observed'].clear()
                noisy=np.empty_like(mother)
                for start in range(0,self.size,128):
                    sl=slice(start,min(start+128,self.size))
                    noisy[sl]=mother[sl]+noise(mother[sl],p['sample_id'][sl],self.seed,self.snr)*np.sqrt(self.power[sl,None,None]/10**(self.snr/10))
                self._storage['observed'][key]=noisy
            mother=self._storage['observed'][key]
        a=(64-self.n_ant)//2;k=(128-self.n_sc)//2
        return mother[ids,a:a+self.n_ant,k:k+self.n_sc].copy()
    def split(self,path=None):
        if path is not None:raise ValueError('In-memory source uses its deterministic shared split')
        return self._split

def _read_exact(stream,n):
    chunks=[]
    while n:
        chunk=stream.read(n)
        if not chunk:raise RuntimeError('Sionna worker ended before finishing the RAM stream; see its log')
        chunks.append(chunk);n-=len(chunk)
    return b''.join(chunks)

def build_memory_dataset(source,scenario,sample_num=20000,seed=42,scenario_root=SCENARIO_ROOT,record_root=None,sionna_python=None,samples_per_src=1000000):
    config=dict(source=source,scenario=scenario,sample_num=sample_num,seed=seed,fc_hz=3.5e9,scs_hz=30000.,spatial_block_m=20,split_gap_m=5)
    root=Path(scenario_root);record_root=Path(record_root or ROOT/'data/memory_records')
    if source=='quadriga':
        from sources.quadriga import scan_dataset
        return scan_dataset(root/'quadriga'/scenario,scenario,seed,record_root)
    if source=='deepmimo':
        from sources.deepmimo import load_v4
        folder=root/scenario
        if not folder.exists():raise FileNotFoundError(f'Original scenario required: {folder}; no generated-path cache is used')
        params=folder/'params.json'
        if not np.isclose(json.loads(params.read_text())['rt_params']['frequency'],3.5e9):raise ValueError('Expected 3.5GHz source')
        config['source_sha256']=digest({p.name:sha256(p) for p in sorted(folder.glob('*_t001_tx000_r000.mat'))}|{'params':sha256(params)})
        paths=load_v4(folder)
        eligible=np.flatnonzero((np.abs(paths['gain'])**2).sum(1)>0)
        ids=np.random.default_rng(seed).permutation(eligible)[:sample_num]
        if len(ids)!=sample_num:raise ValueError('Not enough valid original scene links')
        paths={k:v[ids] for k,v in paths.items()}
    elif source=='sionna':
        config.update(path_solver_deterministic=True,path_order='delay_direction_gain_v1',samples_per_src=samples_per_src,max_depth=3,trace_batch_size=32,candidate_factor=8,tx_position=[8.5,21,27],rx_bounds=[-150,150,-150,150],rx_height=1.5)
        if scenario=='office_corridor':
            from sources.office_scene import ensure_office_scene
            ensure_office_scene(root/'sionna'/scenario)
            office=json.loads((root/'sionna'/scenario/'scene_config.json').read_text())
            config.update(tx_position=office['tx_position_m'],rx_height=office['rx_height_m'],
                          rx_regions=office['receiver_regions'],spatial_block_m=5,split_gap_m=.25,
                          max_depth=5,position_sampler='office_regions_area_v1')
        xml=root/'sionna'/scenario/f'{scenario}.xml'
        config['scene_sha256']=digest({str(p.relative_to(xml.parent)):sha256(p) for p in sorted(xml.parent.rglob('*')) if p.is_file()})
        command=[str(sionna_python or SIONNA_PYTHON),str(Path(__file__).resolve()),'--sionna-worker',json.dumps(dict(config,scene_xml=str(xml)))]
        record_root.mkdir(parents=True,exist_ok=True)
        # IPC is a pipe, never a temporary data file or disk-backed memmap.
        with (record_root/'sionna_trace.log').open('a') as log:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=log)
            parts=[]
            try:
                while True:
                    length=struct.unpack('<Q',_read_exact(process.stdout,8))[0]
                    if length==0:break
                    with np.load(io.BytesIO(_read_exact(process.stdout,length)),allow_pickle=False) as batch:
                        parts.append({k:batch[k] for k in batch.files})
                if process.wait()!=0:raise RuntimeError('Sionna worker failed')
            finally:
                if process.poll() is None:process.terminate();process.wait()
                process.stdout.close()
        if not parts:raise ValueError('No Sionna links')
        max_paths=max(p['gain'].shape[1] for p in parts)
        for p in parts:
            for key in ('gain','delay','direction'):
                shape=[(0,0),(0,max_paths-p[key].shape[1])]+([(0,0)] if key=='direction' else [])
                p[key]=np.pad(p[key],shape)
        paths={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if len(paths['gain'])!=sample_num:raise ValueError(f"Only {len(paths['gain'])}/{sample_num} valid Sionna links; adjust candidate region/factor")
    else:raise ValueError('Memory scan supports DeepMIMO and Sionna; QuaDRiGa imported separately')
    return MemoryChannelDataset(paths,config,record_root)

def sample_sionna_positions(config,total,rng):
    if 'rx_regions' not in config:
        bounds=config['rx_bounds']
        return np.column_stack((rng.uniform(bounds[0],bounds[1],total),rng.uniform(bounds[2],bounds[3],total),np.full(total,config['rx_height'])))
    regions=config['rx_regions'];lo=np.array([r['xy_min'] for r in regions]);hi=np.array([r['xy_max'] for r in regions])
    area=np.prod(hi-lo,axis=1);which=rng.choice(len(regions),total,p=area/area.sum())
    xy=lo[which]+rng.random((total,2))*(hi-lo)[which]
    return np.column_stack((xy,np.full(total,config['rx_height'])))

def _sionna_worker(config):
    import contextlib
    from sources.sionna import trace_batches
    output=sys.stdout.buffer
    n=config['sample_num'];rng=np.random.default_rng(config['seed']);total=n*config['candidate_factor'];bounds=config['rx_bounds']
    position=sample_sionna_positions(config,total,rng)
    accepted=0
    with contextlib.redirect_stdout(sys.stderr):
        for offset,batch in trace_batches(config['scene_xml'],position,config['tx_position'],config['fc_hz'],config['max_depth'],config['trace_batch_size'],config['seed'],config['samples_per_src']):
            ids=np.flatnonzero((np.abs(batch['gain'])**2).sum(1)>0)[:n-accepted]
            if len(ids):
                data=io.BytesIO();np.savez(data,**{k:v[ids] for k,v in batch.items()});blob=data.getvalue()
                output.write(struct.pack('<Q',len(blob)));output.write(blob);output.flush();accepted+=len(ids)
            print(f'Sionna candidates={offset+len(batch["gain"])} valid={accepted}/{n}',file=sys.stderr,flush=True)
            if accepted==n:break
    output.write(struct.pack('<Q',0));output.flush()

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--sionna-worker':_sionna_worker(json.loads(sys.argv[2]))
    else:raise SystemExit('Internal RAM worker; use representation_analysis.py --scan-memory')
