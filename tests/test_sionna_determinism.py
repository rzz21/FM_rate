"""No GPU needed: lossless path canonicalisation and strict data identity."""
import sys,tempfile,json,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sources.sionna import canonicalize_paths
from memory_data import MemoryChannelDataset
import test_memory_scan as fixtures

class SionnaDeterminismTests(unittest.TestCase):
    def test_permutation_and_padding_do_not_change_canonical_paths(self):
        a=fixtures.MemoryScanTests().paths()
        a['delay'][0,:]=a['delay'][0,0]  # ties must also have a stable order
        b={k:v.copy() for k,v in a.items()}
        rng=np.random.default_rng(5)
        order=np.argsort(rng.random(a['gain'].shape),axis=1)
        for key in ('gain','delay','direction'):
            values=b[key]
            b[key]=np.take_along_axis(values,order[...,None] if key=='direction' else order,axis=1)
            b[key]=np.pad(b[key],[(0,0),(2,4)]+([(0,0)] if key=='direction' else []))
        left,right=canonicalize_paths(a),canonicalize_paths(b)
        for key in left:np.testing.assert_array_equal(left[key],right[key])
        # Exact original values, no quantisation to make fingerprints match.
        for i in range(len(a['gain'])):
            self.assertEqual(sorted((v.real,v.imag) for v in a['gain'][i]),sorted((v.real,v.imag) for v in left['gain'][i]))
            np.testing.assert_array_equal(np.sort(a['delay'][i]),np.sort(left['delay'][i]))
        with tempfile.TemporaryDirectory() as folder:
            config=dict(source='sionna',scenario='fixture',seed=42,path_solver_deterministic=True,path_order='delay_direction_gain_v1')
            one=MemoryChannelDataset(left,config,folder)
            saved=one.path.read_bytes()
            two=MemoryChannelDataset(right,config,folder)
            self.assertEqual(one.content_hash,two.content_hash)
            right['gain'][0,0]*=1.01
            with self.assertRaisesRegex(ValueError,'Data fingerprint mismatch'):
                MemoryChannelDataset(right,config,folder)
            self.assertEqual(saved,one.path.read_bytes())
            legacy=MemoryChannelDataset(left,dict(source='sionna',scenario='fixture',seed=42),folder)
            self.assertNotEqual(one.meta['dataset_id'],legacy.meta['dataset_id'])
            self.assertTrue(one.path.exists() and legacy.path.exists())

    def test_all_invalid(self):
        batch=dict(gain=np.zeros((2,8),np.complex64),delay=np.zeros((2,8)),direction=np.zeros((2,8,3),np.float32))
        out=canonicalize_paths(batch)
        self.assertEqual(out['gain'].shape,(2,0))
        self.assertEqual(out['direction'].shape,(2,0,3))

if __name__=='__main__':unittest.main()
