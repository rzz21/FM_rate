"""Read-only check of retained old configurations against current scan defaults."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils import ROOT,parse_configured,write_json
from downstream import parser
from scan_plan import downstream_jobs
from resume import completed_match,scientific_config

current=json.loads((ROOT/'audit/resume_compatibility.json').read_text())['validated_implementation_hash']
jobs=downstream_jobs('raw,lwm,lwm11,lwma,wifo,swit,csi_mae,csi_clip','tiny,little,small,base',
                     '32x32,32x64,32x128,64x32,64x64,64x128','model_los_ula_10800.pth')
rows=[]
for f in sorted((ROOT/'outputs/downstream_scan_clean/runs').rglob('config.json')):
    old=json.loads(f.read_text())
    match=[j for j in jobs if all(old.get(k)==j[k] for k in ('model','model_size','n_ant','n_sc','preprocess','checkpoint'))]
    if not match:continue
    j=match[0]
    opts=['--dataset-manifest',old['dataset_manifest'],'--model',j['model'],'--model-size',j['model_size'],
          '--n-ant',str(j['n_ant']),'--n-sc',str(j['n_sc']),'--preprocess',j['preprocess'],
          '--input-types',j['readouts'],'--stages','raw' if j['model']=='raw' else 'preprocessed,embedding,block_input,layers',
          '--layers','all','--head-type','linear','--feature-cache','ram','--data-seed','42','--init-seed','42','--noise-snr-db','none',
          '--train-budgets','128,512,2048,8192','--scan-round','both','--max-cache-gb','32','--device','cuda:0',
          '--batch-size','4','--head-batch-size','256','--threads','2','--epochs','100','--patience','10',
          '--lr','0.001','--weight-decay','0.0001','--tasks','beam,los,delay','--resume','--compatible-resume']
    if j['checkpoint']:opts+=['--checkpoint',j['checkpoint']]
    a=parse_configured(parser(),opts);a.seed=a.data_seed
    new=vars(a).copy()
    for k in ('environment','manifest_sha256','split_sha256','checkpoint_sha256','evaluation_subset_hash'):
        if k in old:new[k]=old[k]
    new['implementation_hash']=current
    prior=completed_match(f.parent.parent,new)
    old_s,new_s=scientific_config(old),scientific_config(new)
    diff={k:[old_s.get(k),new_s.get(k)] for k in old_s.keys()|new_s.keys() if old_s.get(k)!=new_s.get(k)}
    rows.append(dict(run=str(f.parent.relative_to(ROOT)),will_skip=prior is not None,setting_differences=diff))
    # Reusing a Rome candidate with a different scene fingerprint must fail.
    assert completed_match(f.parent.parent,dict(new,manifest_sha256='different-city',evaluation_subset_hash='different-city')) is None
write_json(ROOT/'audit/resume_inventory.json',dict(note='Read-only inventory; runtime also regenerates and verifies actual data/split fingerprints',matched=sum(r['will_skip'] for r in rows),retained_existing=len(rows),rows=rows))
print('Retained old configurations:',len(rows),'complete compatible:',sum(r['will_skip'] for r in rows))
for r in rows:
    if r['setting_differences']:print(r['run'],r['setting_differences'])
