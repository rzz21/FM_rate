import torch
import torch.nn.functional as F
from .common import Adapter,UnsupportedConfiguration
from .backbones.swit_original import wit
from utils import load_weights
class SWiT(Adapter):
    special='summary';depth=1
    def __init__(self,checkpoint,n_ant,n_sc,preprocess='native',random_init=False,**kw):
        super().__init__()
        if n_ant!=64:raise UnsupportedConfiguration('SWiT requires 64 antennas')
        self.view=preprocess;obj=load_weights(checkpoint);self.net=wit()
        if not random_init:self.net.load_state_dict({k.removeprefix('backbone.'):v for k,v in obj['targ_encoder'].items() if k.startswith('backbone.')},strict=True)
        a=obj['args'];a=vars(a) if not isinstance(a,dict) else a
        self.register_buffer('scales',torch.tensor([a['realMax'],a['imagMax'],a['absMax']]).reshape(1,3,1,1))
        self.freeze()
    def preprocess(self,h):
        x=torch.stack((h.real,h.imag,h.abs()),1)/self.scales
        if self.view=='native' and h.shape[-1]!=32:
            start=(h.shape[-1]-32)//2
            x=x[...,start:start+32]
        return x
    def embed(self,x):return self.net.slice_embed(x)
    def block_input(self,x,z):
        z=torch.cat((self.net.enc_lid_token.expand(len(z),-1,-1),z),1)
        return self.net.pos_drop(z+self.net.interpolate_pos_encoding(z))
    def blocks(self):return self.net.blocks
