import sys,json,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from downstream import main
from utils import ROOT
base=['--dataset-manifest',str(ROOT/'data/pilot_rome/manifest.json'),'--model','raw','--stages','raw','--tasks','los','--epochs','3','--device','cpu','--head-type','mlp','--head-hidden-dim','16']
# Temporary verification weights are removed after exact metric comparison.
with tempfile.TemporaryDirectory(prefix='fm_head_') as d:
    p=Path(d)
    main(base+['--mode','train','--save-downstream-head','--output-dir',str(p/'train')])
    weight=next((p/'train').rglob('best.pt'));before=json.loads(weight.with_name('metrics.json').read_text())
    main(base+['--mode','eval','--load-downstream-head',str(weight),'--output-dir',str(p/'eval')])
    after=json.loads(next((p/'eval').rglob('metrics.json')).read_text())
    assert before['test']==after['test'],(before['test'],after['test'])
    assert not list((p/'eval').rglob('*.pt'))
    print('PASS: exact evaluation roundtrip; opt-out creates no pt')
