import math
from functools import partial
import torch
from torch import nn
trunc_normal_ = nn.init.trunc_normal_
def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Stochastic Depth. Not useful when single-block wit.
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

def HSlice(s):
    return s if isinstance(s, tuple) else (s, s)

class SubEmbed(nn.Module):
    """ Sub-channel slicing and Linear embeddings
    """
    def __init__(
            self,
            H_size=(64,32),
            h_slice=(64,1),
            in_chans=3,
            embed_dim=384,
    ):
        super().__init__()
        H_size = HSlice(H_size)
        h_slice = HSlice(h_slice)
        self.H_size = H_size
        self.h_slice = h_slice
        self.slice_size = (H_size[0] // h_slice[0], H_size[1] // h_slice[1])
        self.num_slices = self.slice_size[0] * self.slice_size[1]

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=h_slice, stride=h_slice)
        ''' 
            Linear projection in 'all' recent transformer-based models with a conv2d. 
            Otherwise, use nn.Sequential. Parameters for both models are provided.
        '''
        # self.proj = nn.Sequential(
        #     Rearrange('b c (h s1) (w s2) -> b (h w) (s1 s2 c)', s1 = h_slice[0], s2 = h_slice[1]),
        #     nn.Linear( 3* h_slice[0] * h_slice[1], embed_dim),
        # )          

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x) # Only self.proj(x) if alternative to using conv2d for projection to linear embeddings.
        x = x.flatten(2).transpose(1, 2)  # Comment this when projecting with nn.seq.
        return x

class Mlp(nn.Module):
    def __init__(self, 
                 in_features, 
                 hidden_features=None, 
                 out_features=None, 
                 act_layer=nn.GELU, 
                 drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, 
                 dim, 
                 num_heads=1, 
                 qkv_bias=False, 
                 qk_scale=None, 
                 attn_drop=0., 
                 proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads # We use single-head. Otherwise, D = D / H_att
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = self.scale * (q @ k.transpose(-2, -1)) 
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn

class Block(nn.Module):
    def __init__(
            self,
            dim,
            num_heads,
            mlp_ratio=4.,
            qkv_bias=False,
            drop=0.,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=None, attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, return_attention = False):
        y, attn = self.attn(self.norm1(x))
        if return_attention:
            return attn
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class TransformerEncoder(nn.Module):
    """ WiT based on ViT """
    def __init__(
            self, 
            H_size=(64, 36), 
            h_slice=(64,1), 
            in_chans=3, 
            num_classes=0, 
            embed_dim=384, 
            depth=1,
            num_heads=1, 
            mlp_ratio=1., 
            qkv_bias=False, 
            qk_scale=None, 
            drop_rate=0., 
            attn_drop_rate=0.,
            drop_path_rate=0., 
            norm_layer=nn.LayerNorm, **kwargs):

        super().__init__()

        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.slice_embed = SubEmbed(
            H_size=H_size, h_slice=h_slice, in_chans=in_chans, embed_dim=embed_dim)
        num_slices = self.slice_embed.num_slices

        self.enc_lid_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_slices+1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # depth decay rule

        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        # Linear MLP Head - Identity mostly.
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.enc_lid_token, std=.02) # Added.
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def interpolate_pos_encoding(self, x):
        Num_slices = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if Num_slices == N:
            return self.pos_embed
        enc_lid_tokens = self.pos_embed[:, 0]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.permute(0, 2, 1), 
            scale_factor=(Num_slices/N), 
            mode='linear',
            recompute_scale_factor=True)

        patch_pos_embed = patch_pos_embed.permute(0, 2, 1).view(1, -1, dim)
        return torch.cat((enc_lid_tokens.unsqueeze(0), patch_pos_embed), dim=1)
   
    def prepare_tokens(self, x):
        B, nc, h, w = x.shape
        x = self.slice_embed(x) 
        enc_lid_tokens = self.enc_lid_token.expand(B, -1, -1)
        x = torch.cat((enc_lid_tokens, x), dim=1)

        x = x + self.interpolate_pos_encoding(x)

        return self.pos_drop(x)

    def forward(self, x, loca=False):
        x = self.prepare_tokens(x)
        for blk in self.blocks:
            x = blk(x)
        return x[:,1:,:]

    def get_intermediate_layers(self, x, n=1):
        x = self.prepare_tokens(x)
        output = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if len(self.blocks) - i <= n:
                output.append(x)
        return output

def wit(h_slice=(64,1), **kwargs):
    model = TransformerEncoder(
        h_slice=h_slice, 
        embed_dim=384, 
        depth=1, 
        num_heads=1, 
        mlp_ratio=4, #1
        qkv_bias=True, 
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
