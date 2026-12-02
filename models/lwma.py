import torch
from .common import Adapter,UnsupportedConfiguration
from .lwm import patches
from .backbones import lwma_original
from utils import load_weights
class LWMa(Adapter):
    special='cls';depth=12
    def __init__(self,checkpoint,n_ant,n_sc,preprocess='native',n_sc_cut=None,random_init=False,**kw):
        super().__init__()
        self.cut=(32 if preprocess=='native' else n_sc) if n_sc_cut is None else n_sc_cut
        if self.cut>n_sc or n_ant%4 or self.cut%4:raise UnsupportedConfiguration('LWMa N/cut must be multiples of 4, cut<=K')
        self.net=lwma_original.lwm(element_length=16,max_len=129)
        if not random_init:self.net.load_state_dict(load_weights(checkpoint),strict=True)
        self.net.embedding.channel_height=n_ant;self.net.embedding.max_len=1+n_ant*self.cut//8
        self.freeze()
    def preprocess(self,h):
        z=torch.fft.ifft(torch.fft.fft(h*1e6,dim=-2),dim=-1)[...,:self.cut]
        z=z/(2*(z.abs().square().mean((-2,-1),keepdim=True)+1e-12).sqrt())
        return torch.cat((patches(z.real),patches(z.imag)),1).reshape(len(h),-1,4,4)
    def embed(self,x):return self.net.embedding.proj(x.flatten(2))
    def block_input(self,x,z):return self.net.embedding(torch.cat((torch.full_like(x[:,:1],.2),x),1))
    def blocks(self):return self.net.layers
