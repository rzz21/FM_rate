import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from downstream import parser
from probes import probe_statistics,run_probe

class Provider:
    stage='embedding';readout='all';dim=3
    def __init__(self):
        self.x=np.array([[1,10,7],[3,30,7],[5,50,7],[7,70,7],[100,1000,7],[200,2000,7]],dtype=np.float32)
    def get(self,ids):return self.x[ids]
    def batches(self,ids,batch):
        for start in range(0,len(ids),batch):yield self.get(ids[start:start+batch])

class ProbeTransformTests(unittest.TestCase):
    def test_statistics(self):
        p=Provider();train=np.array([0,1])
        with patch('probes.feature_statistics',side_effect=AssertionError('raw must not fit statistics')):
            mean,std=probe_statistics(p,train,2,'raw')
        np.testing.assert_array_equal((p.x-mean)/std,p.x)
        mean,std=probe_statistics(p,train,2,'centered')
        np.testing.assert_array_equal(mean,[2,20,7]);np.testing.assert_array_equal(std,[1,1,1])
        mean,std=probe_statistics(p,train,2,'standardized')
        np.testing.assert_array_equal(mean,[2,20,7]);np.testing.assert_array_equal(std,[1,10,1])

    def test_training_and_checkpoint_roundtrip(self):
        p=Provider();split={'train':np.arange(4),'val':np.array([4]),'test':np.array([5])}
        targets={'los':np.array([0,1,0,1,0,1])}
        for mode in ('raw','centered','standardized'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                a=parser().parse_args(['--dataset-manifest','unused','--model','raw','--device','cpu','--epochs','2','--train-samples','2','--probe-feature-transform',mode,'--save-downstream-head'])
                # Seed 42 selects [3,2], retaining both classes and excluding validation/test.
                identity={'probe_feature_transform':mode}
                r=run_probe(p,split,targets,'los',a,folder,identity)
                obj=torch.load(Path(folder)/'best.pt',weights_only=True)
                chosen=np.random.default_rng(a.seed).permutation(split['train'])[:2]
                expected=probe_statistics(p,chosen,a.head_batch_size,mode)
                np.testing.assert_array_equal(obj['mean'].numpy(),expected[0])
                np.testing.assert_array_equal(obj['std'].numpy(),expected[1])
                a.load_downstream_head=str(Path(folder)/'best.pt')
                with patch('probes.feature_statistics',side_effect=AssertionError('evaluation must reuse saved statistics')):
                    loaded=run_probe(p,split,targets,'los',a,Path(folder)/'eval',identity)
                self.assertEqual(r['test'],loaded['test'])
                self.assertEqual(r['probe_feature_transform'],mode)
                with self.assertRaisesRegex(ValueError,'identity differs'):
                    run_probe(p,split,targets,'los',a,Path(folder)/'bad',{'probe_feature_transform':'different'})

if __name__=='__main__':unittest.main()
