import sys,types,importlib.util,json
from pathlib import Path
import torch,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import build_model
from utils import ROOT,write_json

def source(name,file):
 spec=importlib.util.spec_from_file_location(name,ROOT/'source_audit'/file)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

torch.set_num_threads(2)
pos=source('mae_pos','CSI-MAE__util__pos_embed.py')
sys.modules['util']=types.ModuleType('util');sys.modules['util.pos_embed']=pos
mae=source('official_mae','CSI-MAE__models_generate.py')
original_block=mae.Block
def legacy_block(*args,**kwargs):
 assert kwargs.pop('qk_scale',None) is None
 return original_block(*args,**kwargs)
mae.Block=legacy_block
ref=mae.vit_base_patch16().eval()
weights=torch.load(ROOT/'model_source/CSI-MAE/csi-mae-base.pth',map_location='cpu',weights_only=True);weights=weights.get('model',weights)
encoder={k:v for k,v in weights.items() if k.startswith(('patch_embed.','blocks.','norm.')) or k in ('cls_token','pos_embed')}
result=ref.load_state_dict(encoder,strict=False)
assert not result.unexpected_keys
assert all(k.startswith('generate_') for k in result.missing_keys)
m=build_model('csi_mae',n_ant=256,n_sc=256)
h=torch.randn(1,256,256,dtype=torch.complex64)*1e-5
with torch.inference_mode():
 x=m.preprocess(h);expected=ref.forward_encoder(x).flatten(1);got=m.feature(h,'layer_12','all')
 torch.testing.assert_close(got,expected,rtol=0,atol=0)
report={'mae_official_encoder_max_abs_error':float((got-expected).abs().max()),'mae_original_encoder_parameters':sum(p.numel() for p in m.parameters()),'mae_full_checkpoint_elements':sum(v.numel() for v in weights.values())}
pre=source('mae_data','CSI-MAE__dataset.py');np.testing.assert_allclose(x.numpy()[0],pre.preprocess_pretrain_csi(h.numpy()[0]),rtol=1e-6,atol=1e-7)
del m,ref,weights
aug=source('clip_aug','CSI-CLIP__augmentations.py');sys.modules['augmentations']=aug
clip=source('official_clip','CSI-CLIP__downstream__models.py')
ref=clip.ResNetCSIBackbone().eval()
weights=torch.load(ROOT/'model_source/CSI-CLIP/model.pth',map_location='cpu',weights_only=True);weights=weights.get('model',weights)
ref.load_state_dict({k[len('csi_encoder.encoder.'):]:v for k,v in weights.items() if k.startswith('csi_encoder.encoder.')},strict=True)
m=build_model('csi_clip',n_ant=64,n_sc=128)
h=torch.randn(2,64,128,dtype=torch.complex64)*1e-5
with torch.inference_mode():
 x=m.preprocess(h);expected=ref(x).flatten(1);got=m.feature(h,'layer_16','all')
 torch.testing.assert_close(got,expected,rtol=0,atol=0)
np.testing.assert_allclose(x.numpy()[0],aug.build_cir_cfr_pair(h.numpy()[0])[1],rtol=1e-6,atol=1e-7)
report.update(clip_official_backbone_max_abs_error=float((got-expected).abs().max()),clip_encoder_parameters=sum(p.numel() for p in m.parameters()))
del m,ref
full=source('clip_full','CSI-CLIP__model.py').CSICLIP();full.load_state_dict(weights,strict=True)
report['clip_full_parameters']=sum(p.numel() for p in full.parameters())
write_json(ROOT/'audit/new_model_validation.json',report);print(report)
