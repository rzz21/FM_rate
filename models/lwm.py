import torch
from .common import Adapter,UnsupportedConfiguration
from .backbones import lwm_original,lwm11_original
from utils import load_weights

def patches(x,p=4):
    b,n,k=x.shape
    return x.reshape(b,n//p,p,k//p,p).permute(0,1,3,2,4).reshape(b,-1,p*p)
class LWM(Adapter):
    special='cls';depth=12
    def __init__(self,version,checkpoint,n_ant,n_sc,preprocess='native',random_init=False,**kw):
        super().__init__();self.version=version;self.view=preprocess
        if n_ant%4 or n_sc%4:raise UnsupportedConfiguration('N/K must be divisible by 4')
        if version=='lwm' and (n_ant,n_sc)!=(32,32):raise UnsupportedConfiguration('LWM fixed 32x32 input')
        if version=='lwm11' and n_ant*n_sc//16>512:raise UnsupportedConfiguration('LWM1.1 exceeds 512 patches')
        self.net=(lwm_original if version=='lwm' else lwm11_original).lwm()
        if not random_init:self.net.load_state_dict({k.removeprefix('module.'):v for k,v in load_weights(checkpoint).items()},strict=True)
        self.freeze()
    def preprocess(self,h):
        h=h*(1e6/(h.shape[-1]**.5))
        # Physical CFR -> DeepMIMO original 1/sqrt(Nfft), then fixed x1e6.
        if self.version=='lwm':return torch.cat((h.real.flatten(1),h.imag.flatten(1)),1).reshape(h.shape[0],-1,16)
        return torch.stack((patches(h.real),patches(h.imag)),-1).flatten(2)
    def embed(self,x):return self.net.embedding.proj(x)
    def block_input(self,x,z):
        c=torch.full_like(x[:,:1],0.2);return self.net.embedding(torch.cat((c,x),1))
    def blocks(self):return self.net.layers
