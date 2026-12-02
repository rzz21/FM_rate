import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

D_MODEL = 64
N_LAYERS = 12
N_HEADS = 12
D_FF = D_MODEL * 4
D_K = D_MODEL // N_HEADS
D_V = D_MODEL // N_HEADS
DROPOUT = 0.1

class LayerNormalization(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

class Embedding(nn.Module):
    def __init__(self, element_length, d_model, max_len):
        super().__init__()
        self.element_length = element_length
        self.d_model = d_model
        self.proj = nn.Linear(element_length, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.norm = LayerNormalization(d_model)

    def forward(self, x):
        seq_len = x.size(1)
        pos = torch.arange(seq_len, dtype=torch.long, device=x.device)
        pos = pos.unsqueeze(0).expand_as(x[:, :, 0])
        tok_emb = self.proj(x.float())  
        embedding = tok_emb + self.pos_embed(pos)
        return self.norm(embedding)

class ConvEmbedding(nn.Module):
    def __init__(self, element_length, d_model, max_len, beta=0.5, gamma=0.1, channel_height=32):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model must be divisible by 4 for 2D sin-cos encoding, got {d_model}")
        self.element_length = element_length
        self.d_model = d_model
        self.max_len = max_len
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.channel_height = int(channel_height)
        # Keep ADP's positional encoding, but use the original LWM's
        # per-patch linear projection instead of a convolutional projection.
        self.proj = nn.Linear(element_length, d_model)
        self.type_embed = nn.Embedding(2, d_model)
        nn.init.normal_(self.type_embed.weight, mean=0.0, std=0.02)
        self.norm = LayerNormalization(d_model)

    @staticmethod
    def _sinusoidal_encoding(positions, dim, dtype):
        """Standard 1D sin-cos encoding for integer coordinates."""
        frequency_idx = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
        inv_frequency = torch.exp(-np.log(10000.0) * frequency_idx / dim)
        phase = positions.to(torch.float32).unsqueeze(1) * inv_frequency.unsqueeze(0)
        encoding = torch.empty((positions.numel(), dim), device=positions.device, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(phase)
        encoding[:, 1::2] = torch.cos(phase)
        return encoding.to(dtype=dtype)

    def _position_contributions(self, seq_len, patch_height, device, dtype):
        """Build spatial/type terms in the existing [CLS, real..., imag...] order."""
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")
        if (seq_len - 1) % 2 != 0:
            raise ValueError(f"Expected CLS plus equal real/imag patch counts, got seq_len={seq_len}")
        if self.channel_height % patch_height != 0:
            raise ValueError(
                f"channel_height={self.channel_height} must be divisible by patch_height={patch_height}"
            )

        n_spatial_patches = (seq_len - 1) // 2
        n_angle_patches = self.channel_height // patch_height
        if n_spatial_patches % n_angle_patches != 0:
            raise ValueError(
                f"{n_spatial_patches} spatial patches cannot form an AD grid with "
                f"{n_angle_patches} angle rows"
            )
        n_delay_patches = n_spatial_patches // n_angle_patches

        angle_idx = torch.arange(n_angle_patches, device=device).repeat_interleave(n_delay_patches)
        delay_idx = torch.arange(n_delay_patches, device=device).repeat(n_angle_patches)
        axis_dim = self.d_model // 2
        angle_pe = self._sinusoidal_encoding(angle_idx, axis_dim, dtype)
        delay_pe = self._sinusoidal_encoding(delay_idx, axis_dim, dtype)
        spatial_pe = F.normalize(torch.cat((angle_pe, delay_pe), dim=-1), p=2, dim=-1)

        spatial = torch.zeros((seq_len, self.d_model), device=device, dtype=dtype)
        spatial[1:1 + n_spatial_patches] = spatial_pe
        spatial[1 + n_spatial_patches:] = spatial_pe

        normalized_types = F.normalize(self.type_embed.weight, p=2, dim=-1).to(dtype=dtype)
        type_contribution = torch.zeros((seq_len, self.d_model), device=device, dtype=dtype)
        type_contribution[1:1 + n_spatial_patches] = normalized_types[0]
        type_contribution[1 + n_spatial_patches:] = normalized_types[1]
        return spatial, type_contribution

    def forward(self, x):
        batch_size, seq_len, h, w = x.shape
        if h * w != self.element_length:
            raise ValueError(
                f"Patch size {h}x{w} does not match element_length={self.element_length}"
            )
        patches = x.reshape(batch_size, seq_len, h * w).float()
        tok_emb = self.proj(patches)
        spatial, type_contribution = self._position_contributions(
            seq_len=seq_len,
            patch_height=h,
            device=x.device,
            dtype=tok_emb.dtype,
        )
        embedding = (
            tok_emb
            + self.beta * spatial.unsqueeze(0)
            + self.gamma * type_contribution.unsqueeze(0)
        )
        return self.norm(embedding)

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(D_K)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        return context, attn

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_Q = nn.Linear(D_MODEL, D_K * N_HEADS)
        self.W_K = nn.Linear(D_MODEL, D_K * N_HEADS)
        self.W_V = nn.Linear(D_MODEL, D_V * N_HEADS)
        self.linear = nn.Linear(N_HEADS * D_V, D_MODEL)
        self.norm = LayerNormalization(D_MODEL)
        self.dropout = nn.Dropout(DROPOUT)
        
    def forward(self, Q, K, V):
        residual, batch_size = Q, Q.size(0)
        q_s = self.W_Q(Q).view(batch_size, -1, N_HEADS, D_K).transpose(1, 2)
        k_s = self.W_K(K).view(batch_size, -1, N_HEADS, D_K).transpose(1, 2)
        v_s = self.W_V(V).view(batch_size, -1, N_HEADS, D_V).transpose(1, 2)

        context, attn = ScaledDotProductAttention()(q_s, k_s, v_s)
        output = context.transpose(1, 2).contiguous().view(batch_size, -1, N_HEADS * D_V)
        output = self.linear(output)
        return residual + self.dropout(output), attn

class PoswiseFeedForwardNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_MODEL, D_FF)
        self.fc2 = nn.Linear(D_FF, D_MODEL)
        self.dropout = nn.Dropout(DROPOUT)
        self.norm = LayerNormalization(D_MODEL)

    def forward(self, x):
        output = self.fc2(self.dropout(F.relu(self.fc1(x))))
        return x + self.dropout(output)

class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_self_attn = MultiHeadAttention()
        self.pos_ffn = PoswiseFeedForwardNet()
        self.norm = LayerNormalization(D_MODEL)

    def forward(self, enc_inputs):
        attn_outputs, attn = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs)
        attn_outputs = self.norm(attn_outputs)
        enc_outputs = self.pos_ffn(attn_outputs)
        return enc_outputs, attn

class lwm(torch.nn.Module):
    def __init__(self, element_length=64, d_model=64, max_len=33, n_layers=12):
        super().__init__()
        self.embedding = ConvEmbedding(element_length, d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n_layers)])
        self.linear = nn.Linear(d_model, d_model)
        self.norm = LayerNormalization(d_model)

        d_model = self.embedding.d_model
        n_dim = self.embedding.element_length
        self.decoder = nn.Linear(d_model, n_dim, bias=False)
        self.decoder_bias = nn.Parameter(torch.zeros(n_dim))

    @classmethod
    def from_pretrained(cls, ckpt_name='model_weights.pth', device='cuda', use_auth_token=None):
        model = cls().to(device)

        ckpt_path = ckpt_name
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Model loaded successfully from {ckpt_path} to {device}")

        return model

    def forward(self, input_ids, masked_pos):
        n_patches, n_h, n_w = input_ids.size(1), input_ids.size(2), input_ids.size(3)
        n_patches = n_patches - 1  # Exclude the [CLS] token
        c_h = np.sqrt(n_patches // 2).astype(int) * n_h
        c_w = np.sqrt(n_patches // 2).astype(int) * n_w

        output = self.embedding(input_ids)
        for layer in self.layers:
            output, _ = layer(output)

        patch_embeddings = output[:, 1:, :]
        patch_pred = self.norm(F.relu(self.linear(patch_embeddings)))
        patch_pred = self.decoder(patch_pred) + self.decoder_bias

        real_patches = patch_pred[:, :n_patches//2, :]
        imag_patches = patch_pred[:, n_patches//2:, :]
        real_2d = self._patches_to_2d(real_patches, c_h=c_h, c_w=c_w, n_h=n_h, n_w=n_w)  
        imag_2d = self._patches_to_2d(imag_patches, c_h=c_h, c_w=c_w, n_h=n_h, n_w=n_w) 
        
        real_flat = real_2d.reshape(real_2d.size(0), -1)  # (batch, 1024)
        imag_flat = imag_2d.reshape(imag_2d.size(0), -1)  # (batch, 1024)
        channel_complex_pred = torch.cat([real_flat, imag_flat], dim=1)  # (batch, 2048)
        
        batch_size = input_ids.size(0)
        n_masks = masked_pos.size(1)
        
        batch_indices = torch.arange(batch_size, device=input_ids.device).unsqueeze(1)
        batch_indices = batch_indices.expand(-1, n_masks)
        
        logits_lm = channel_complex_pred[batch_indices, masked_pos]  # (batch, n_masks)
        
        return logits_lm, output

    def _patches_to_2d(self, patches, c_h=32, c_w=32, n_h=8, n_w=8):
        """
        Args:
            patches: (batch, n_patchs // 2, n_h * n_W)
        Returns:
            img_2d: (batch, 32, 32)
        """
        batch_size = patches.size(0)
        n_patch_h = c_h // n_h 
        n_patch_w = c_w // n_w 

        patches_2d = patches.view(batch_size, n_patch_h, n_patch_w, n_h, n_w)
        
        patches_2d = patches_2d.permute(0, 1, 3, 2, 4).contiguous()
        
        img_2d = patches_2d.view(batch_size, c_h, c_w)
        return img_2d
