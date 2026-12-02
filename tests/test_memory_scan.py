import sys,tempfile,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from memory_data import MemoryChannelDataset,build_memory_dataset
from representation_analysis import scan_jobs,main,cosine_mcc
from models import build_model

class MemoryScanTests(unittest.TestCase):
    def paths(self):
        rng=np.random.default_rng(1);n=100
        return dict(gain=(rng.normal(size=(n,3))+1j*rng.normal(size=(n,3))).astype(np.complex64)*1e-5,delay=rng.uniform(0,1e-6,(n,3)),direction=np.tile(np.array([[[1.,0,0]]],np.float32),(n,3,1)),sample_id=np.arange(n),position=np.column_stack((np.arange(n)*30,np.zeros(n),np.ones(n))),los=np.arange(n)%2)
    def test_views_and_no_path_files(self):
        with tempfile.TemporaryDirectory() as t:
            d=MemoryChannelDataset(self.paths(),dict(source='fixture',scenario='fixture',seed=42),t)
            a=d.view(64,128).batch([3,1,3]);b=d.view(32,32).batch([3,1,3])
            np.testing.assert_allclose(a[:,16:48,48:80],b,atol=1e-10)
            self.assertFalse(list(Path(t).rglob('*.h5')))
            self.assertEqual({p.suffix for p in Path(t).rglob('*') if p.is_file()},{'.json'})
    def test_test_only_exact_subset(self):
        with tempfile.TemporaryDirectory() as t:
            d=MemoryChannelDataset(self.paths(),dict(source='fixture',scenario='fixture',seed=42),Path(t)/'records')
            base=['--dataset-manifest',str(d.path),'--model','raw','--stages','raw','--analysis-split','test','--exact-analysis-samples','--analysis-samples','8','--device','cpu','--output-dir',str(Path(t)/'results')]
            main(base,dataset=d)
            ids=np.load(next(d.path.parent.glob('analysis_subset_*.npy')))
            self.assertEqual(len(ids),8);self.assertTrue(set(ids)<=set(d.split()['test']))
            self.assertFalse(set(ids)&set(d.split()['train']))
            with self.assertRaisesRegex(ValueError,'only'):
                main(base+['--analysis-samples','2000'],dataset=d)
    def test_scan_grid(self):
        jobs=scan_jobs();self.assertEqual(len(jobs),108)
        self.assertEqual(len([j for j in jobs if j['model']=='wifo']),30)
        self.assertEqual(len(set(j['checkpoint'] for j in jobs if j['model']=='swit')),11)
        for j in jobs:
            self.assertNotIn('channel_all',j['readouts']);self.assertNotIn('mean_pool',j['readouts'])
            if j['model']=='lwm':self.assertEqual((j['n_ant'],j['n_sc']),(32,32))
            if j['model']=='swit':self.assertEqual(j['n_ant'],64)
    def test_all_contains_cls(self):
        torch.set_num_threads(2)
        for name in ['lwm','lwm11','lwma']:
            m=build_model(name,n_ant=32,n_sc=32)
            h=torch.randn(2,32,32,dtype=torch.complex64)*1e-5
            with torch.inference_mode():
                all_features=m.feature(h,'layer_01','all');cls=m.feature(h,'layer_01','cls');channel=m.feature(h,'layer_01','channel_all')
            torch.testing.assert_close(all_features[:,:cls.shape[1]],cls)
            torch.testing.assert_close(all_features[:,cls.shape[1]:],channel)
    def test_chunked_mcc_center(self):
        x=np.random.default_rng(3).normal(size=(9,4200)).astype(np.float32);center=x[:4].mean(0)
        row,v=cosine_mcc(x,42,center)
        order=np.random.default_rng(42).permutation(9);q=(x.astype(np.float64)-center)[order];q/=np.linalg.norm(q,axis=1,keepdims=True)
        expected=(q[:-1]*q[1:]).mean(0)
        np.testing.assert_allclose(v,expected,rtol=1e-10,atol=1e-12)

if __name__=='__main__':unittest.main()
