import unittest,tempfile,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from memory_data import build_memory_dataset,sample_sionna_positions
from sources.office_scene import ensure_office_scene
from dataset_catalog import select_datasets,scene_tasks,OLD_TASKS,NEW_TASKS
from scan_plan import downstream_jobs,shard_jobs
from tasks import labels
from data import make_split

class SceneTests(unittest.TestCase):
    def test_profile_and_partition(self):
        self.assertEqual(select_datasets('rome,uma,quadriga_umi,office_corridor'),['rome','quadrigauma','quadrigaumi','indoor'])
        self.assertEqual(scene_tasks('indoor','extension',OLD_TASKS),OLD_TASKS+','+NEW_TASKS)
        self.assertEqual(scene_tasks('quadrigauma','extension',NEW_TASKS),OLD_TASKS)
        j=downstream_jobs('raw,lwm,lwm11,lwma,wifo,swit,csi_mae,csi_clip','tiny,little,small,base','32x32,32x64,32x128,64x32,64x64,64x128','model_los_ula_10800.pth')
        self.assertEqual(len(j),58);self.assertTrue(all(x['preprocess']=='native' for x in j if x['model']=='lwma'))
        a,c=shard_jobs(j,'0/2');b,_=shard_jobs(j,'1/2');key=lambda x:json.dumps(x,sort_keys=True)
        self.assertFalse(set(map(key,a))&set(map(key,b)));self.assertEqual(set(map(key,a+b)),set(map(key,j)))
        self.assertLess(abs(c[0]-c[1])/max(c),.01)
    def test_indoor_assets_positions_split(self):
        with tempfile.TemporaryDirectory() as d:
            ensure_office_scene(d);ensure_office_scene(d)
            c=json.loads((Path(d)/'scene_config.json').read_text());config=dict(rx_regions=c['receiver_regions'],rx_height=c['rx_height_m'])
            pos=sample_sionna_positions(config,30000,np.random.default_rng(42))
            covered=np.zeros(len(pos),bool)
            for r in c['receiver_regions']:covered|=((pos[:,:2]>=r['xy_min'])&(pos[:,:2]<=r['xy_max'])).all(1)
            self.assertTrue(covered.all());s=make_split(pos,np.arange(len(pos)),[.6,.2,.2],42,5,.25)
            self.assertGreater(len(s['train']),8192);self.assertGreater(min(len(s['val']),len(s['test'])),2000)
    def test_munich_positions_unchanged(self):
        rng=np.random.default_rng(42);n=50
        ref=np.column_stack((rng.uniform(-150,150,n),rng.uniform(-150,150,n),np.full(n,1.5)))
        got=sample_sionna_positions(dict(rx_bounds=[-150,150,-150,150],rx_height=1.5),n,np.random.default_rng(42))
        np.testing.assert_array_equal(ref,got)
    def test_quadriga_mother_views_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'quadriga/UMi';folder.mkdir(parents=True)
            expected=[]
            for j in range(2):
                rng=np.random.default_rng(j);h=(rng.normal(size=(20,64,128))+1j*rng.normal(size=(20,64,128))).astype(np.complex64);expected.append(h)
                with h5py.File(folder/f'{j}.h5','w') as f:
                    for k,v in dict(h_real=h.real,h_imag=h.imag,mother_power=(abs(h)**2).mean((1,2)),sample_id=np.arange(j*20,(j+1)*20),group_id=np.arange(j*20,(j+1)*20),position=np.zeros((20,3)),los=np.full(20,j),delay_spread_s=np.full(20,1e-8)).items():f[k]=v
                    f.attrs['fc_hz']=3.5e9;f.attrs['scs_hz']=30000.
            ds=build_memory_dataset('quadriga','UMi',30000,42,root,root/'records')
            self.assertEqual(ds.size,40);self.assertEqual(len(ds.split()['train']),24)
            a=ds.view(64,128,snr_db=None).batch([21,0,21]);np.testing.assert_array_equal(a,np.concatenate(expected)[[21,0,21]])
            b=ds.view(32,32,snr_db=None).batch([21,0,21]);np.testing.assert_array_equal(b,a[:,16:48,48:80])
            a=ds.view(64,128,snr_db=20).batch([21,0]);b=ds.view(32,32,snr_db=20).batch([21,0]);np.testing.assert_array_equal(b,a[:,16:48,48:80])
            with self.assertRaisesRegex(ValueError,'CSI-only'):labels(ds,np.array([0]),tasks=NEW_TASKS)
            self.assertFalse(list((root/'records').rglob('*.h5')))
