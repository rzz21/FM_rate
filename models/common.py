import torch
from torch import nn
class UnsupportedConfiguration(ValueError): pass
class Adapter(nn.Module):
    special=None
    depth=0
    def freeze(self):
        self.eval(); self.requires_grad_(False);return self
    def readout(self, x, kind, special=False):
        if kind in ('flat','all'):return x.flatten(1)
        channel=x[:,1:] if special else x
        if kind=='channel_all':return channel.flatten(1)
        if kind=='mean_pool':return channel.mean(1)
        if kind in ('cls','summary') and special and self.special==kind:return x[:,0]
        raise UnsupportedConfiguration(f'{kind} unavailable at this stage')
    def feature(self,h,stage,readout):
        if stage=='raw':return torch.cat((h.real.flatten(1),h.imag.flatten(1)),1)
        x=self.preprocess(h)
        if stage=='preprocessed':return x.flatten(1)
        z=self.embed(x)
        if stage=='embedding':return self.readout(z,readout,False)
        z=self.block_input(x,z)
        if stage=='block_input':return self.readout(z,readout,bool(self.special))
        index=int(stage.split('_')[1]); assert 1<=index<=self.depth
        for i,blk in enumerate(self.blocks(),1):
            z=blk(z);z=z[0] if isinstance(z,tuple) else z
            if i==index:
                # WiFo official encoder terminal norm, absent in SWiT/LWM.
                if i==self.depth and hasattr(self,'terminal_norm'):z=self.terminal_norm(z)
                return self.readout(z,readout,bool(self.special))
