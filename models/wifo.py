"""Frozen WiFo encoder; original SinCos_3D positions, no masking or internal AWGN."""
from functools import partial
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from .common import Adapter,UnsupportedConfiguration
from .backbones.wifo_blocks import Block
from .backbones.wifo_embed import DataEmbedding,get_1d_sincos_pos_embed_from_grid_with_resolution
from utils import load_weights
class WiFo(Adapter):
    def __init__(self,checkpoint,n_ant,n_sc,model_size='tiny',static_repeat=16,random_init=False,**kw):
        super().__init__()
        if any(v%4 for v in (n_ant,n_sc,static_repeat)):raise UnsupportedConfiguration('WiFo dimensions must be divisible by 4')
        self.repeat=static_repeat;self.width={'tiny':64,'little':128,'small':256,'base':512,'large':768}[model_size]
        self.depth=8 if model_size=='large' else 6
        self.Embedding=DataEmbedding(2,self.width,args=SimpleNamespace(t_patch_size=4,patch_size=4))
        self.encoder_blocks=nn.ModuleList([Block(self.width,12 if model_size=='large' else 8,mlp_ratio=(4 if model_size=='large' else 2),qkv_bias=True,norm_layer=partial(nn.LayerNorm,eps=1e-6)) for _ in range(self.depth)])
        self.terminal_norm=nn.LayerNorm(self.width,eps=1e-6)
        if not random_init:
            source=load_weights(checkpoint);state={}
            for k,v in source.items():
                if k.startswith('Embedding.'):state[k]=v
                elif k.startswith('blocks.'):state[k.replace('blocks.','encoder_blocks.',1)]=v
                elif k.startswith('norm.'):state[k.replace('norm.','terminal_norm.',1)]=v
            self.load_state_dict(state,strict=True)
        self.register_buffer('cal_mean',torch.tensor(0.));self.register_buffer('cal_std',torch.tensor(1.))
        self.freeze()
    def preprocess(self,h):
        x=torch.stack((h.real,h.imag),1).transpose(-1,-2)
        x=(x-self.cal_mean)/self.cal_std.clamp_min(1e-20)
        return x.unsqueeze(2).expand(-1,-1,self.repeat,-1,-1)
    def embed(self,x):return self.Embedding(x)
    def block_input(self,x,z):
        t,h,w=(v//4 for v in x.shape[-3:])
        dims={64:(22,22,20),128:(42,42,44),256:(86,86,84),512:(170,170,172),768:(256,256,256)}[self.width]
        coords=np.meshgrid(np.arange(t),np.arange(h),np.arange(w),indexing='ij')
        # Official forward uses scale=[1,1,1]; do not invent physical scaling.
        pos=np.concatenate([get_1d_sincos_pos_embed_from_grid_with_resolution(d,c.ravel(),1) for d,c in zip(dims,coords)],axis=1)
        return z+torch.as_tensor(pos,device=z.device,dtype=z.dtype)[None]
    def blocks(self):return self.encoder_blocks
