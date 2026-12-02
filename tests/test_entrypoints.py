"""Entrypoints must not invoke the other experiment type."""
import contextlib,io,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import downstream
import representation_analysis as representation
from utils import ROOT

class EntrypointTests(unittest.TestCase):
    def test_cli_separation(self):
        base=['--dataset-manifest','unused','--model','raw']
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):downstream.parser().parse_args(base+['--mode','analyze'])
            with self.assertRaises(SystemExit):downstream.parser().parse_args(base+['--analysis-samples','16'])
            with self.assertRaises(SystemExit):representation.parser().parse_args(base+['--tasks','los'])
        self.assertEqual(downstream.parser().parse_args(base).mode,'train')

    def test_independent_runs(self):
        manifest=ROOT/'data/pilot_rome/manifest.json'
        if not manifest.exists():self.skipTest('pilot data required')
        base=['--dataset-manifest',str(manifest),'--model','lwma','--n-sc','128','--stages','layers','--layers','1','--input-types','cls','--device','cpu']
        with tempfile.TemporaryDirectory(prefix='fm_separated_') as folder:
            root=Path(folder)
            with patch.object(representation,'analyze',side_effect=AssertionError('downstream invoked analysis')):
                downstream.main(base+['--tasks','los','--epochs','1','--output-dir',str(root)])
            self.assertTrue((root/'probe_metrics.csv').exists())
            self.assertFalse((root/'representations').exists())
            before={p:p.read_bytes() for p in (root/'runs').rglob('*') if p.is_file()}
            with patch.object(downstream,'main',side_effect=AssertionError('analysis invoked downstream')),patch.object(downstream,'run_probe',side_effect=AssertionError('analysis invoked probe')):
                representation.main(base+['--analysis-samples','8','--output-dir',str(root)])
            self.assertTrue((root/'representation_metrics.csv').exists())
            self.assertEqual(before,{p:p.read_bytes() for p in (root/'runs').rglob('*') if p.is_file()})
            metrics=next((root/'representations').glob('*/metrics.csv'));saved=metrics.read_bytes()
            with patch.object(representation,'analyze',side_effect=AssertionError('analysis unnecessarily repeated')):
                representation.main(base+['--analysis-samples','8','--output-dir',str(root)])
            self.assertEqual(saved,metrics.read_bytes())
            self.assertFalse(list(root.rglob('*.pt')))

if __name__=='__main__':unittest.main()
