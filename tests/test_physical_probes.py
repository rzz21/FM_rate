import unittest,tempfile,subprocess,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tasks import path_targets,physical_labels,metrics

class PhysicalProbeTests(unittest.TestCase):
    def test_geometry_and_invariances(self):
        g=np.array([[1.,2.,0.]],complex);t=np.array([[10.,30.,999.]])*1e-9
        u=np.zeros((1,3,3));u[0,:,1]=[-.5,.5,0]
        a=path_targets(g,t,u)
        self.assertAlmostEqual(a['dominant_direction'][0],.5)
        self.assertAlmostEqual(a['angular_spread'][0],.4)
        self.assertAlmostEqual(a['dominant_delay'][0],30.)
        b=path_targets(g*3*np.exp(1j*.7),t+20e-9,u)
        np.testing.assert_allclose(b['dominant_direction'],a['dominant_direction'])
        np.testing.assert_allclose(b['angular_spread'],a['angular_spread'])
        np.testing.assert_allclose(b['dominant_delay'],a['dominant_delay']+20)
    def test_ties_and_padding(self):
        g=np.array([[1,1,0]],complex);t=np.array([[40e-9,20e-9,np.nan]])
        u=np.zeros((1,3,3));u[0,:,1]=[.2,-.3,np.nan]
        a=path_targets(g,t,u);b=path_targets(g[:,::-1],t[:,::-1],u[:,::-1])
        for k in a:np.testing.assert_allclose(a[k],b[k])
        self.assertAlmostEqual(a['dominant_direction'][0],-.3)
    def test_offline_duplicate_indices(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.h5';g=np.array([[1,2],[3,1]],complex);t=np.array([[1,4],[2,8]])*1e-9;u=np.zeros((2,2,3));u[:,:,1]=[[.1,.3],[-.4,.5]]
            with h5py.File(p,'w') as f:
                for k,v in dict(gain_real=g.real,gain_imag=g.imag,delay=t,direction=u).items():f[k]=v
            ds=SimpleNamespace(index={},meta={'kind':'paths'},ends=np.array([2]),shards=[{'path':str(p)}])
            a=physical_labels(ds,np.array([1,0,1]));b=path_targets(g[[1,0,1]],t[[1,0,1]],u[[1,0,1]])
            for k in a:np.testing.assert_allclose(a[k],b[k])
    def test_units_and_missing_labels(self):
        a=metrics('dominant_direction',np.array([[-.5],[.5]]),np.array([-.5,.5]))
        self.assertEqual(a['mae_u'],0);self.assertNotIn('negative_fraction',a)
        with self.assertRaisesRegex(ValueError,'CSI-only'):
            physical_labels(SimpleNamespace(index={},meta={'kind':'csi'}),np.array([0]))
    def test_environment_paths(self):
        env=dict(os.environ,FM_BASE_ROOT='/data5/renzhizhen');env.pop('FM_SCENARIO_ROOT',None)
        code="from utils import SCENARIO_ROOT,resource_path; assert str(SCENARIO_ROOT)=='/data5/renzhizhen/scenarios'; assert str(resource_path('/home/zhizhen/scenarios/x.h5'))=='/data5/renzhizhen/scenarios/x.h5'"
        subprocess.run([sys.executable,'-c',code],cwd=Path(__file__).resolve().parents[1],env=env,check=True)
