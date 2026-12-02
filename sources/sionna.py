"""Sionna RT 2.x synthetic-array path preparation (run in sionna_env)."""
import numpy as np

def canonicalize_paths(batch):
    """Canonical storage order only: do not round gains, delays or directions.

    Even the deterministic candidate generator can emit its final paths in a
    different order. Sort each receiver independently and remove zero padding.
    """
    gain=batch['gain'];delay=batch['delay'];direction=batch['direction']
    invalid=np.abs(gain)==0
    order=np.lexsort((gain.imag,gain.real,direction[...,2],direction[...,1],
                      direction[...,0],delay,invalid),axis=1)
    width=int((~invalid).sum(1).max()) if len(gain) else 0
    order=order[:,:width]
    result=dict(batch)
    result['gain']=np.take_along_axis(gain,order,axis=1)
    result['delay']=np.take_along_axis(delay,order,axis=1)
    result['direction']=np.take_along_axis(direction,order[...,None],axis=1)
    return result


def trace_batches(xml,positions,tx_position,frequency,max_depth,batch_size,seed,samples_per_src=1000000,start=0):
    from sionna.rt import load_scene,PlanarArray,Transmitter,Receiver,PathSolver
    import mitsuba as mi
    if not mi.variant().startswith('cuda'):
        raise RuntimeError('This Sionna pipeline requires a CUDA Mitsuba backend; run with GPU access (CPU LLVM fallback is not validated on this host)')
    scene=load_scene(str(xml));scene.frequency=frequency
    scene.tx_array=PlanarArray(num_rows=1,num_cols=1,vertical_spacing=.5,horizontal_spacing=.5,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,vertical_spacing=.5,horizontal_spacing=.5,pattern='iso',polarization='V')
    scene.add(Transmitter(name='fm_tx',position=tx_position))
    # Fixed ray seed alone does not guarantee repeatability in Sionna RT.
    # Atomic candidate insertion otherwise changes ordering and floating results.
    solver=PathSolver(deterministic=True)
    for offset in range(start,len(positions),batch_size):
        pos=positions[offset:offset+batch_size]
        for i,p in enumerate(pos):scene.add(Receiver(name=f'fm_rx_{i}',position=p.tolist()))
        paths=solver(scene=scene,max_depth=max_depth,synthetic_array=True,los=True,specular_reflection=True,diffuse_reflection=False,refraction=False,samples_per_src=samples_per_src,seed=seed+offset)
        def arr(v):
            x=v.numpy();return x.reshape(len(pos),-1)
        gain=arr(paths.a[0])+1j*arr(paths.a[1]);valid=arr(paths.valid).astype(bool)
        tau=arr(paths.tau);theta=arr(paths.theta_t);phi=arr(paths.phi_t)
        valid &= np.isfinite(tau)&(tau>=0)&np.isfinite(gain)&(np.abs(gain)>0)
        inter=paths.interactions.numpy().reshape(max_depth,len(pos),-1)
        los=np.any(valid&np.all(inter==0,axis=0),axis=1)
        direction=np.stack((np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)),-1)
        yield offset,canonicalize_paths(dict(gain=np.where(valid,gain,0).astype(np.complex64),delay=np.where(valid,tau,0).astype(np.float64),direction=np.where(valid[...,None],direction,0).astype(np.float32),los=los.astype(np.int64),position=pos.astype(np.float32),sample_id=np.arange(offset,offset+len(pos))))
        for i in range(len(pos)):scene.remove(f'fm_rx_{i}')
