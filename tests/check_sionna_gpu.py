import sys,tempfile,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from memory_data import build_memory_dataset
from utils import ROOT,write_json
old=ROOT/'data/memory_records/sionna_munich_8c59c61a3b9d/memory_manifest.json'
old_bytes=old.read_bytes() if old.exists() else None
with tempfile.TemporaryDirectory() as folder:
 rows=[]
 for attempt in range(2):
  start=time.time()
  data=build_memory_dataset('sionna','munich',sample_num=256,seed=42,record_root=folder)
  rows.append(dict(attempt=attempt,hash=data.content_hash,dataset_id=data.meta['dataset_id'],seconds=time.time()-start,counts=data.meta['counts']))
  print(rows[-1],flush=True)
 assert rows[0]['hash']==rows[1]['hash']
 assert old_bytes is None or old.read_bytes()==old_bytes
 write_json(ROOT/'audit/sionna_determinism_validation.json',dict(device_visibility=__import__('os').environ.get('CUDA_VISIBLE_DEVICES','unset'),samples=256,independent_workers=rows,legacy_manifest_preserved=True,method='PathSolver(deterministic=True), exact per-receiver lexicographic path order; no rounding'))
