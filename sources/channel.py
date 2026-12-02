"""Narrowband-array, wideband-frequency CFR with a fixed array phase centre.
Paths use absolute delay seconds, complex voltage gain, departure unit vector.
ULA follows world y; spacing wavelength/2. No hidden FFT power scaling.
"""
import numpy as np

def delay_spread(gain,delay):
    p=np.abs(gain.astype(np.complex128))**2
    den=p.sum(-1);tau=np.where(p>0,delay,0).astype(np.float64)
    mean=(p*tau).sum(-1)/np.maximum(den,1e-300)
    return np.sqrt((p*(tau-mean[...,None])**2).sum(-1)/np.maximum(den,1e-300))

def cfr(gain,delay,direction,n_ant,n_sc,scs_hz=30000.,path_batch=32):
    b,p=gain.shape
    pos=(np.arange(n_ant,dtype=np.float64)-(n_ant-1)/2)*.5
    freq=(np.arange(n_sc,dtype=np.float64)-n_sc//2)*scs_hz
    out=np.zeros((b,n_ant,n_sc),np.complex64)
    for start in range(0,p,path_batch):
        sl=slice(start,start+path_batch)
        a=np.exp(2j*np.pi*direction[:,sl,1,None]*pos).astype(np.complex64)*gain[:,sl,None]
        f=np.exp(-2j*np.pi*delay[:,sl,None]*freq).astype(np.complex64)
        out+=np.einsum('bpn,bpk->bnk',a,f,optimize=True)
    return out

def noise(h,ids,seed,snr_db,mother_n=64,mother_k=128):
    if snr_db is None:return h.copy()
    # Same underlying noise grid for all N/K views; scale by mother-grid power
    # supplied by caller, so overlapping views are exactly identical.
    out=np.empty_like(h)
    for j,i in enumerate(ids):
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(i)]))
        z=(rng.standard_normal((mother_n,mother_k))+1j*rng.standard_normal((mother_n,mother_k)))/np.sqrt(2)
        a=(mother_n-h.shape[1])//2;k=(mother_k-h.shape[2])//2
        out[j]=z[a:a+h.shape[1],k:k+h.shape[2]]
    return out
