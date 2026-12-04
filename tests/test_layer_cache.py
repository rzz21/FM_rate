import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import build_model
from features import FeatureProvider
from layer_cache import providers,inspect_shapes,budget_groups
from scan_plan import downstream_jobs
from resume import scientific_config,completed_match,expected_results,job_lock
import downstream

class Dataset:
    def __init__(self,n=32,k=32,size=5):
        rng=np.random.default_rng(3)
        self.h=(rng.normal(size=(size,n,k))+1j*rng.normal(size=(size,n,k))).astype(np.complex64)*1e-5
        self.size=size
    def batch(self,ids):return self.h[ids]


def options(strategy='auto',limit=1):
    return SimpleNamespace(device='cpu',batch_size=2,feature_cache='ram',max_cache_gb=limit,feature_strategy=strategy,host_reserve_gb=0)


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_real_frozen_models_all_and_layerwise(self):
        for name in ('lwm','lwm11','lwma','wifo','swit','csi_mae','csi_clip'):
            with self.subTest(model=name):
                ds=Dataset(64 if name=='swit' else 32,32)
                m=build_model(name,n_ant=ds.h.shape[1],n_sc=32,model_size='tiny',preprocess='native')
                specs=[('preprocessed','flat'),('embedding','all'),('block_input','all')]+[(f'layer_{i:02d}','all') for i in range(1,m.depth+1)]
                if m.special=='cls':specs += [(f'layer_{i:02d}','cls') for i in range(1,m.depth+1)]
                ids=np.arange(ds.size)
                baseline={pair:FeatureProvider(ds,m,*pair,options()).extract(ids) for pair in specs}
                for strategy in ('all','layerwise'):
                    for stage,readout,p in providers(ds,m,specs,options(strategy),ids,ids[-2:]):
                        x=p.get(ids)
                        np.testing.assert_allclose(x,baseline[(stage,readout)],rtol=2e-5,atol=2e-6,err_msg=f'{name}/{strategy}/{stage}/{readout}')
                        # Mutating probe batches must not alter propagation state.
                        x[:]=0
                        np.testing.assert_allclose(p.get(ids),baseline[(stage,readout)],rtol=2e-5,atol=2e-6)

    def test_partial_cache_priority_and_order(self):
        ds=Dataset(size=10)
        row=32*32*2*4
        a=options('partial',row*4/1024**3)
        p=FeatureProvider(ds,None,'raw','flat',a)
        p.prepare_subset(np.arange(10),priority_ids=np.array([8,9]))
        self.assertEqual(len(p.cache),4)
        self.assertTrue(np.all(p.cache_lookup[[8,9]]>=0))
        ids=np.array([7,8,2,9,7,0])
        np.testing.assert_array_equal(p.get(ids),p.extract(ids))

    def test_budget_groups(self):
        ds=Dataset(size=20);m=build_model('wifo',n_ant=32,n_sc=32,model_size='tiny')
        a=options();shapes=inspect_shapes(ds,m,a,np.array([0]));row=max(np.prod(s)*4 for s in shapes.values())
        a.max_cache_gb=float(row*12/1024**3)
        split={'train':np.arange(16),'val':np.arange(16,18),'test':np.arange(18,20)}
        self.assertEqual(budget_groups(ds,m,[('layer_06','all')],a,split,[2,8,16]),[[2,8],[16]])

    def test_layerwise_shape_change_at_single_stage_limit(self):
        ds=Dataset(size=5);m=build_model('csi_clip',n_ant=32,n_sc=32)
        a=options('layerwise');ids=np.arange(5)
        shapes=inspect_shapes(ds,m,a,ids)
        a.max_cache_gb=max(np.prod(v)*4*len(ids) for v in shapes.values())/1024**3
        specs=[('embedding','all'),('block_input','all'),('layer_01','all'),('layer_16','all')]
        for stage,readout,p in providers(ds,m,specs,a,ids,ids):
            ref=FeatureProvider(ds,m,stage,readout,a).extract(ids)
            np.testing.assert_allclose(p.get(ids),ref,rtol=2e-5,atol=2e-6)

    def test_probe_results_equal_with_propagation(self):
        from probes import run_probe
        ds=Dataset(size=24);m=build_model('lwma',n_ant=32,n_sc=32)
        ids=np.arange(24);stage='layer_12';specs=[(stage,'cls')]
        a=options('layerwise')
        original=FeatureProvider(ds,m,stage,'cls',a);original.prepare_subset(ids)
        split={'train':ids[:12],'val':ids[12:18],'test':ids[18:]}
        y={'los':ids%2,'beam':ids%64,'delay':ids.astype(np.float32)+.1,'gains':np.eye(64,dtype=np.float32)[ids%64]}
        with tempfile.TemporaryDirectory() as t:
            for _,_,cached in providers(ds,m,specs,a,ids,ids):
                for mode in ('raw','centered','standardized','pca_remove','random_remove'):
                    for task in ('beam','los','delay'):
                        args=downstream.parser().parse_args(['--dataset-manifest','unused','--model','lwma','--device','cpu','--epochs','3','--head-batch-size','4','--probe-feature-transform',mode])
                        args.data_seed=42;args.seed=42;args.train_samples=8
                        left=run_probe(original,split,y,task,args,Path(t)/'old',{})
                        right=run_probe(cached,split,y,task,args,Path(t)/'new',{})
                        self.assertEqual(left['best_epoch'],right['best_epoch'])
                        self.assertEqual(left['test'],right['test'])

    def test_plan(self):
        jobs=downstream_jobs('raw,lwm,lwm11,lwma,wifo,swit,csi_mae,csi_clip','tiny,little,small,base','32x32,32x64,32x128,64x32,64x64,64x128','model_los_ula_10800.pth')
        self.assertEqual(len(jobs),58)
        self.assertFalse(any(j['model']=='wifo' and j['model_size']=='large' for j in jobs))
        self.assertEqual([(j['n_sc'],j['preprocess']) for j in jobs if j['model']=='swit'],[(32,'native'),(64,'aligned'),(128,'aligned')])

    def test_scene_specific_complete_resume(self):
        a=downstream.parser().parse_args(['--dataset-manifest','rome','--model','raw','--train-budgets','8','--stages','raw','--input-types','all','--tasks','los'])
        c=dict(vars(a),implementation_hash='old',manifest_sha256='romehash',split_sha256='split',evaluation_subset_hash='ids')
        with tempfile.TemporaryDirectory() as t:
            run=Path(t)/'old';run.mkdir()
            (run/'config.json').write_text(json.dumps(c));(run/'status.json').write_text('{"status":"complete"}')
            for p in expected_results(c):
                q=run/p;q.mkdir(parents=True);(q/'metrics.json').write_text('{}')
            new=dict(c,implementation_hash='new',max_cache_gb=32,feature_strategy='layerwise',device='cuda:1')
            with patch('resume.allowed_hashes',return_value={'old','new'}):
                self.assertEqual(completed_match(t,new),run)
                self.assertIsNone(completed_match(t,dict(new,dataset_manifest='cairo',manifest_sha256='cairohash')))
                self.assertIsNone(completed_match(t,dict(new,init_seed=1)))
                self.assertIsNone(completed_match(t,dict(new,train_budgets='8,16')))
                next(run.rglob('metrics.json')).unlink()
                self.assertIsNone(completed_match(t,new))
            with job_lock(t,'rome'):
                with self.assertRaises(RuntimeError):
                    with job_lock(t,'rome'):pass
                with job_lock(t,'cairo'):pass

if __name__=='__main__':unittest.main()
