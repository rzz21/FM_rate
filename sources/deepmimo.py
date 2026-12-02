"""Read v4 path MAT files or legacy v3 CIR/DoD; never materialize CSI."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat

def mat_array(path):
    data=loadmat(path)
    vals=[v for k,v in data.items() if not k.startswith('__')]
    if len(vals)!=1:raise ValueError(f'Expected one data variable: {path}')
    return vals[0]

def load_v4(root,tx='t001_tx000_r000'):
    root=Path(root)
    def read(k):return mat_array(root/f'{k}_{tx}.mat')
    power=read('power');delay=read('delay');az=np.deg2rad(read('aod_az'));theta=np.deg2rad(read('aod_el'))
    phase=np.deg2rad(read('phase'));inter=read('inter')
    valid=np.isfinite(power)&np.isfinite(delay)&np.isfinite(az)&np.isfinite(theta)&np.isfinite(phase)
    gain=np.where(valid,np.sqrt(10.**(power/10))*np.exp(1j*phase),0).astype(np.complex64)
    direction=np.stack((np.sin(theta)*np.cos(az),np.sin(theta)*np.sin(az),np.cos(theta)),-1)
    return dict(gain=gain,delay=np.where(valid,delay,0).astype(np.float64),direction=np.where(valid[...,None],direction,0).astype(np.float32),los=np.any(valid&(inter==0),axis=1).astype(np.int64),position=read('rx_pos').astype(np.float32),sample_id=np.arange(len(power)))

def load_v3(root,scenario,bs=1):
    root=Path(root);prefix=root/f'{scenario}.{bs}'
    cir=mat_array(str(prefix)+'.CIR.mat').reshape(-1)
    dod=mat_array(str(prefix)+'.DoD.mat').reshape(-1)
    los=mat_array(str(prefix)+'.LoS.mat').reshape(-1)[1:]
    location=mat_array(root/f'{scenario}.Loc.mat')[:,1:4]
    tx_power=float(loadmat(root/f'{scenario}.params.mat',simplify_cells=True)['transmit_power'])
    records=[];pointer=1
    for i in range(len(location)):
        count=int(dod[pointer+1]);start=pointer+2
        records.append((start,count));pointer=start+4*count
    p=max(n for _,n in records)
    g=np.zeros((len(records),p),np.complex64);tau=np.zeros((len(records),p),np.float64);u=np.zeros((len(records),p,3),np.float32)
    for i,(start,n) in enumerate(records):
        if not n:continue
        c=cir[start:start+4*n].reshape(n,4);d=dod[start:start+4*n].reshape(n,4)
        g[i,:n]=np.sqrt(10.**((c[:,3]-tx_power)/10))*np.exp(1j*np.deg2rad(c[:,1]));tau[i,:n]=c[:,2]
        az=np.deg2rad(d[:,1]);theta=np.deg2rad(d[:,2]);u[i,:n]=np.stack((np.sin(theta)*np.cos(az),np.sin(theta)*np.sin(az),np.cos(theta)),-1)
    return dict(gain=g,delay=tau,direction=u,los=(los==1).astype(np.int64),position=location.astype(np.float32),sample_id=np.arange(len(g)))
