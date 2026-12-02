import torch,pathlib,json,hashlib,numpy as np,argparse
p=pathlib.Path('/home/zhizhen/FM_rate/model_source');rows=[]
for f in sorted(p.rglob('*')):
 if f.suffix not in ['.pth','.pkl','.ckpt']:continue
 r={'file':str(f.relative_to(p)),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
 try:
  with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),argparse.Namespace]):obj=torch.load(f,map_location='cpu',weights_only=True)
  r['top_keys']=list(obj)[:20]
  groups={k:v for k,v in obj.items() if k in ['online_encoder','targ_encoder']} if 'targ_encoder' in obj else {'state_dict':obj}
  r['groups']=[]
  for k,v in groups.items():
   direct={a:b for a,b in v.items() if isinstance(b,torch.Tensor)}
   r['groups'].append({'prefix':k,'tensor_elements':sum(b.numel() for b in direct.values()),'tensor_count':len(direct),'shapes':{a:list(b.shape) for a,b in direct.items()},'backbone_elements':sum(b.numel() for a,b in direct.items() if a.startswith('backbone.'))})
  if 'args' in obj:
   args=vars(obj['args']) if isinstance(obj['args'],argparse.Namespace) else obj['args'];r['training_args']={k:v for k,v in args.items() if k in ['experiment_name','dataset_to_download','sub_dataset_file_csi','sub_dataset_file_loc','realMax','imagMax','absMax','h_slice','epochs','batch_size_per_gpu','Ns','model_name','lr']};r['epoch']=obj.get('epoch')
  r['safe_load']='ok';print(r['file'],[(x['prefix'],x['tensor_elements'],x['backbone_elements']) for x in r['groups']],flush=True)
 except Exception as e:r['safe_load']=str(e);print(r['file'],str(e)[:300],flush=True)
 rows.append(r)
(p/'weight_inspection.json').write_text(json.dumps(rows,indent=2))
