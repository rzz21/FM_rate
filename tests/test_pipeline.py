import sys,unittest,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sources.channel import cfr,delay_spread
from tasks import beam_gains
from data import ChannelDataset,make_split
from models import build_model,UnsupportedConfiguration
from representation_analysis import cosine_mcc,intrinsic
from utils import ROOT

class PhysicsTests(unittest.TestCase):
    def test_delay_spread_known(self):
        np.testing.assert_allclose(delay_spread(np.ones((1,2),complex),np.array([[0,100e-9]])),[50e-9])
    def test_center_grid_and_phase(self):
        rng=np.random.default_rng(2);g=(rng.normal(size=(3,4))+1j*rng.normal(size=(3,4))).astype(np.complex64)
        t=rng.uniform(0,1e-6,(3,4));u=rng.normal(size=(3,4,3));u/=np.linalg.norm(u,axis=-1,keepdims=True)
        mother=cfr(g,t,u,64,128)
        np.testing.assert_allclose(cfr(g,t,u,32,32),mother[:,16:48,48:80],rtol=1e-5,atol=1e-5)
    def test_beam_direction(self):
        u=np.zeros((1,1,3));u[0,0,1]=.25
        h=cfr(np.ones((1,1),complex),np.zeros((1,1)),u,32,32)
        self.assertEqual(beam_gains(h,64).mean(-1).argmax(),40)
    def test_geometry_definition(self):
        x=np.array([[1.,2.,3.],[2.,3.,1.],[3.,1.,2.],[1.,4.,2.]],np.float32)
        result,c=cosine_mcc(x,42)
        self.assertAlmostEqual(c.sum(),result['cosine_mean'],places=6)
        self.assertAlmostEqual(c.max(),result['mcc'],places=6)
        y=np.arange(10,dtype=float)[:,None]*np.array([[1.,2.,3.]])
        r,_=intrinsic(y);self.assertAlmostEqual(r['participation_ratio'],1,places=6)
    def test_group_split(self):
        pos=np.zeros((30,3));groups=np.repeat(np.arange(10),3)
        s=make_split(pos,groups,[.6,.2,.2],42,spatial=False)
        sets=[set(groups[v]) for v in s.values()]
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
    def test_pilot_view_and_noise(self):
        path=ROOT/'data/pilot_rome/manifest.json'
        if not path.exists():self.skipTest('prepare pilot_rome first')
        a=ChannelDataset(path,64,128);b=ChannelDataset(path,32,32)
        x=a.batch([3,1,3]);y=b.batch([3,1,3])
        np.testing.assert_allclose(x[:,16:48,48:80],y,rtol=1e-5,atol=1e-10)
        np.testing.assert_array_equal(x[0],x[2]);b.split()

    def test_matlab_shard_contract(self):
        import h5py
        from sources.quadriga import inspect_shards
        from utils import write_json,sha256
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);n=10;h=np.ones((n,64,128),np.complex64)
            with h5py.File(root/'sample.h5','w') as f:
                for k,v in dict(h_real=h.real,h_imag=h.imag,position=np.zeros((n,3)),sample_id=np.arange(n)[:,None],group_id=np.arange(n)[:,None],los=(np.arange(n)%2)[:,None],delay_spread_s=np.ones((n,1))*1e-8,mother_power=np.ones((n,1))).items():f[k]=v
                f.attrs['fc_hz']=3.5e9;f.attrs['scs_hz']=30000.
            shards,index=inspect_shards(root);np.savez(root/'index.npz',**index)
            write_json(root/'manifest.json',dict(kind='csi',dataset_id='fixture',index='index.npz',split='split.json',shards=shards,scs_hz=30000.))
            d=ChannelDataset(root/'manifest.json',32,32,snr_db=None)
            np.testing.assert_array_equal(d.batch([3,1]),np.ones((2,32,32),complex))

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_pretrained_shapes(self):
        for name,n,k in [('lwm',32,32),('lwm11',64,128),('lwma',64,128),('swit',64,128)]+[('wifo',32,32)]:
            with self.subTest(model=name):
                model=build_model(name,n_ant=n,n_sc=k,preprocess='aligned');h=torch.randn(2,n,k,dtype=torch.complex64)*1e-5
                with torch.inference_mode():
                    for stage in ['preprocessed','embedding','block_input',f'layer_{model.depth:02d}']:
                        x=model.feature(h,stage,'channel_all');self.assertEqual(x.shape[0],2);self.assertTrue(torch.isfinite(x).all())
                    if model.special:self.assertEqual(model.feature(h,f'layer_{model.depth:02d}',model.special).shape[0],2)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
    def test_unsupported(self):
        with self.assertRaises(UnsupportedConfiguration):build_model('lwm',n_ant=32,n_sc=128)
        with self.assertRaises(UnsupportedConfiguration):build_model('swit',n_ant=32,n_sc=32)
    def test_lwma_preprocess_reference(self):
        m=build_model('lwma',n_ant=32,n_sc=128,preprocess='native')
        h=(np.random.default_rng(1).normal(size=(2,32,128))+1j*np.random.default_rng(2).normal(size=(2,32,128))).astype(np.complex64)*1e-5
        z=np.fft.ifft(np.fft.fft(h*1e6,axis=1),axis=2)[:,:,:32];z/=2*np.sqrt(np.mean(np.abs(z)**2,axis=(1,2),keepdims=True)+1e-12)
        patch=lambda x:x.reshape(2,8,4,8,4).transpose(0,1,3,2,4).reshape(2,64,4,4)
        expected=np.concatenate((patch(z.real),patch(z.imag)),axis=1)
        np.testing.assert_allclose(m.preprocess(torch.from_numpy(h)).numpy(),expected,rtol=1e-4,atol=1e-6)
if __name__=='__main__':unittest.main()
