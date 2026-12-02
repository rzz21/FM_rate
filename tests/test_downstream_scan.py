import sys,tempfile,json,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import downstream
from probes import removal_basis,UnsupportedIntervention,run_probe
from memory_data import MemoryChannelDataset
import test_memory_scan

class ArrayProvider:
    stage='layer_01';readout='all'
    def __init__(self,x):self.x=x;self.dim=x.shape[1]
    def get(self,ids):return self.x[ids]
    def batches(self,ids,batch):
        for start in range(0,len(ids),batch):yield self.get(ids[start:start+batch])

class DownstreamScanTests(unittest.TestCase):
    def test_projection(self):
        rng=np.random.default_rng(5);q=np.linalg.qr(rng.normal(size=(18,18)))[0]
        x=(rng.normal(size=(80,18))*np.geomspace(20,.1,18))@q.T
        p=ArrayProvider(x.astype(np.float32));ids=np.arange(60);mu=p.x[ids].mean(0)
        basis=removal_basis(p,ids,mu,3,'pca_remove',42,13)
        _,_,vt=np.linalg.svd(p.x[ids]-mu,full_matrices=False)
        np.testing.assert_allclose(basis@basis.T,vt[:3].T@vt[:3],atol=2e-4)
        np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-6)
        residual=(p.x-mu)-((p.x-mu)@basis)@basis.T
        self.assertEqual(residual.shape,p.x.shape)
        np.testing.assert_allclose(residual@basis,0,atol=2e-5)
        before=basis.copy();p.x[60:]*=1e6
        np.testing.assert_allclose(before,removal_basis(p,ids,mu,3,'pca_remove',42,13))
        random=removal_basis(p,ids,mu,3,'random_remove',42,13)
        np.testing.assert_allclose(random.T@random,np.eye(3),atol=1e-6)
        with self.assertRaises(UnsupportedIntervention):removal_basis(p,ids,mu,18,'pca_remove',42,13)
    def test_schedule_and_budget(self):
        a=downstream.parser().parse_args(['--dataset-manifest','unused','--model','lwma','--scan-round','both'])
        m=SimpleNamespace(depth=12)
        self.assertEqual(downstream.stage_treatments(a,'layer_01',m),[('all_layers','raw',0)])
        last=downstream.stage_treatments(a,'layer_12',m)
        self.assertEqual(len(last),9);self.assertEqual(sum(t[1]=='raw' for t in last),1)
        self.assertEqual(downstream.parse_budgets('128,512,128,all'),[128,512,0])
        with self.assertRaises(ValueError):downstream.parse_budgets('-1')
    def test_two_rounds_ram_and_resume(self):
        with tempfile.TemporaryDirectory() as t:
            ds=MemoryChannelDataset(test_memory_scan.MemoryScanTests().paths(),dict(source='fixture',scenario='fixture',seed=42),Path(t)/'records')
            split=downstream.evaluation_split(ds,42,8)
            np.testing.assert_array_equal(split['test'],np.random.default_rng(42).permutation(ds.split()['test'])[:8])
            args=['--dataset-manifest',str(ds.path),'--model','lwma','--n-sc','32','--stages','layers','--layers','last','--input-types','cls',
                  '--scan-round','both','--pca-ranks','1','--train-budgets','8,16','--tasks','los','--epochs','1','--device','cpu','--output-dir',str(Path(t)/'out'),'--resume']
            downstream.main(args,dataset=ds,fixed_split=split)
            results=list((Path(t)/'out').glob('runs/**/metrics.json'))
            self.assertEqual(len(results),10)
            for p in results:
                d=json.loads(p.read_text());self.assertEqual(d['feature_dim'],64);self.assertEqual(d['output_dim'],2)
                self.assertEqual(d['validation_samples'],8)
            with patch.object(downstream,'run_probe',side_effect=AssertionError('resume repeated training')):downstream.main(args,dataset=ds,fixed_split=split)
            status=next((Path(t)/'out').glob('runs/**/status.json'))
            status.unlink()  # Simulate interruption before completion status was written.
            with patch.object(downstream,'run_probe',side_effect=AssertionError('same-run results repeated')):
                downstream.main(args,dataset=ds,fixed_split=split)
            self.assertEqual(json.loads(status.read_text())['status'],'complete')
            with self.assertRaises(FileExistsError):
                downstream.main([x for x in args if x!='--resume'],dataset=ds,fixed_split=split)
            self.assertFalse(list(Path(t).rglob('*.pt')));self.assertFalse(list(Path(t).rglob('*.h5')))
    def test_scan_prepares_each_source_once(self):
        with tempfile.TemporaryDirectory() as t:
            ds=MemoryChannelDataset(test_memory_scan.MemoryScanTests().paths(),dict(source='fixture',scenario='fixture',seed=42),Path(t)/'records')
            jobs=[dict(model='raw',model_size='tiny',n_ant=32,n_sc=k,preprocess='native',readouts='all') for k in (32,64)]
            with patch('memory_data.build_memory_dataset',return_value=ds) as build,patch('scan_plan.downstream_jobs',return_value=jobs),patch.object(downstream,'main') as run:
                downstream.scan_main(['--scan-memory','--device','cpu','--train-budgets','8,16','--eval-samples','8','--output-dir',str(Path(t)/'out')])
            self.assertEqual(build.call_count,3);self.assertEqual(run.call_count,6)
            for call in run.call_args_list:
                self.assertIs(call.kwargs['dataset'],ds)
                self.assertEqual(len(call.kwargs['fixed_split']['test']),8)

    def test_pca_checkpoint_and_seeds(self):
        rng=np.random.default_rng(2);p=ArrayProvider(rng.normal(size=(30,8)).astype(np.float32))
        split={'train':np.arange(20),'val':np.arange(20,25),'test':np.arange(25,30)};targets={'los':np.arange(30)%2}
        with tempfile.TemporaryDirectory() as t:
            a=downstream.parser().parse_args(['--dataset-manifest','unused','--model','raw','--device','cpu','--data-seed','7','--init-seed','9','--train-samples','12','--epochs','1','--save-downstream-head','--probe-feature-transform','pca_remove'])
            r=run_probe(p,split,targets,'los',a,Path(t)/'train',{'data_seed':7,'init_seed':9})
            obj=torch.load(Path(t)/'train/best.pt',weights_only=True)
            chosen=np.random.default_rng(7).permutation(split['train'])[:12]
            np.testing.assert_allclose(obj['mean'].numpy(),p.x[chosen].mean(0),atol=1e-7)
            a.init_seed=10
            run_probe(p,split,targets,'los',a,Path(t)/'other_init',{'data_seed':7,'init_seed':10})
            other=torch.load(Path(t)/'other_init/best.pt',weights_only=True)
            torch.testing.assert_close(obj['mean'],other['mean']);torch.testing.assert_close(obj['basis'],other['basis'])
            self.assertFalse(torch.equal(obj['state_dict']['net.weight'],other['state_dict']['net.weight']))
            a.init_seed=9
            a.load_downstream_head=str(Path(t)/'train/best.pt')
            with patch('probes.removal_basis',side_effect=AssertionError('refit on evaluation')):
                rr=run_probe(p,split,targets,'los',a,Path(t)/'eval',{'data_seed':7,'init_seed':9})
            self.assertEqual(r['test'],rr['test'])

if __name__=='__main__':unittest.main()
