"""CSI-CLIP CSI-only ResNet50 backbone, without contrastive/downstream heads.

Mirrors official downstream/models.py. Layers 1..16 are individual residual
bottlenecks (3+4+6+3), with full spatial maps retained for all readout.
"""
import torch
from torch import nn
from torchvision.models import resnet50
from .common import Adapter
from utils import load_weights


class CSICLIP(Adapter):
    depth=16
    def __init__(self,checkpoint,random_init=False,**kwargs):
        super().__init__()
        self.net=resnet50(weights=None)
        self.net.conv1=nn.Conv2d(2,64,7,stride=2,padding=3,bias=False)
        self.net.fc=nn.Identity()
        if not random_init:
            obj=load_weights(checkpoint);obj=obj.get('model',obj)
            prefix='csi_encoder.encoder.'
            state={k[len(prefix):]:v for k,v in obj.items() if k.startswith(prefix)}
            self.net.load_state_dict(state,strict=True)
        self.freeze()
    def preprocess(self,h):
        x=torch.stack((h.real,h.imag),1)
        lo=x.amin((-2,-1),keepdim=True);hi=x.amax((-2,-1),keepdim=True)
        return (x-lo)/(hi-lo+1e-8)
    def embed(self,x):return self.net.conv1(x)
    def block_input(self,x,z):
        # Official ReLU is in-place; clone protects cached embedding readout.
        return self.net.maxpool(self.net.relu(self.net.bn1(z)))
    def blocks(self):return [block for group in (self.net.layer1,self.net.layer2,self.net.layer3,self.net.layer4) for block in group]
