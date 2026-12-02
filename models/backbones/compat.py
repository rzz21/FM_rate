"""Minimal inference-compatible timm Mlp (same parameter keys)."""
from torch import nn
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.fc1=nn.Linear(in_features, hidden_features)
        self.act=act_layer(); self.fc2=nn.Linear(hidden_features,in_features)
        self.drop=nn.Dropout(drop)
    def forward(self,x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))
class DropPath(nn.Identity):
    def __init__(self, probability=0.):
        if probability: raise ValueError('Nonzero stochastic depth not supported in frozen encoder')
        super().__init__()
