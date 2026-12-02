"""CSI-MAE Base frozen encoder, official deterministic downstream path.

Upstream: GREAT-ISAC/CSI-MAE models_generate.py. Only the learned encoder is
loaded; decoder/masking are not used. Rectangular position grids use bicubic
interpolation of the released fixed 16x16 position grid (align_corners=False).
"""
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.vision_transformer import Block, PatchEmbed
from .common import Adapter,UnsupportedConfiguration
from utils import load_weights


class CSIMAE(Adapter):
    special='cls';depth=12
    def __init__(self,checkpoint,n_ant,n_sc,random_init=False,**kwargs):
        super().__init__()
        if n_ant%16 or n_sc%16:raise UnsupportedConfiguration('CSI-MAE requires axes divisible by patch size 16')
        self.net=nn.Module()
        self.net.patch_embed=PatchEmbed(img_size=(n_ant,n_sc),patch_size=16,in_chans=2,embed_dim=768)
        self.net.cls_token=nn.Parameter(torch.zeros(1,1,768))
        self.net.pos_embed=nn.Parameter(torch.zeros(1,1+n_ant*n_sc//256,768),requires_grad=False)
        self.net.blocks=nn.ModuleList([Block(768,12,mlp_ratio=4,qkv_bias=True,norm_layer=partial(nn.LayerNorm,eps=1e-6)) for _ in range(12)])
        self.net.norm=nn.LayerNorm(768,eps=1e-6)
        if not random_init:
            obj=load_weights(checkpoint);obj=obj.get('model',obj)
            state={k:v for k,v in obj.items() if k in self.net.state_dict()}
            pos=state['pos_embed'];grid=pos[:,1:].reshape(1,16,16,768).permute(0,3,1,2)
            if (n_ant,n_sc)!=(256,256):grid=F.interpolate(grid,size=(n_ant//16,n_sc//16),mode='bicubic',align_corners=False)
            state['pos_embed']=torch.cat((pos[:,:1],grid.permute(0,2,3,1).reshape(1,-1,768)),1)
            self.net.load_state_dict(state,strict=True)
        self.freeze()
    @property
    def terminal_norm(self):return self.net.norm
    def preprocess(self,h):
        return (torch.stack((h.real,h.imag),1)-(-5.5445e-10))/(5.7916e-10**.5)
    def embed(self,x):return self.net.patch_embed(x)
    def block_input(self,x,z):
        z=z+self.net.pos_embed[:,1:]
        cls=(self.net.cls_token+self.net.pos_embed[:,:1]).expand(len(z),-1,-1)
        return torch.cat((cls,z),1)
    def blocks(self):return self.net.blocks
