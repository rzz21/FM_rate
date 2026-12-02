# CSI-CLIP
# Copyright (c) 2026 GREAT contributors.
# This source code is released under the license found in the repository root.
# The dual-encoder contrastive interface follows the CLIP training pattern:
# https://github.com/openai/CLIP

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class ChannelEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50()
        resnet.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        resnet.fc = nn.Identity()
        self.encoder = resnet

    def forward(self, x):
        return self.encoder(x)


class ProjectionHead(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=512, output_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.proj(x)


class CSICLIP(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        self.cir_encoder = ChannelEncoder()
        self.csi_encoder = ChannelEncoder()
        self.cir_projection = ProjectionHead(output_dim=embed_dim)
        self.csi_projection = ProjectionHead(output_dim=embed_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def encode_cir(self, cir):
        return self.cir_projection(self.cir_encoder(cir))

    def encode_csi(self, csi):
        return self.csi_projection(self.csi_encoder(csi))

    def forward(self, cir, csi):
        cir_features = F.normalize(self.encode_cir(cir), dim=-1)
        csi_features = F.normalize(self.encode_csi(csi), dim=-1)

        logit_scale = self.logit_scale.exp()
        logits_per_csi = logit_scale * csi_features @ cir_features.t()
        logits_per_cir = logits_per_csi.t()
        return logits_per_csi, logits_per_cir
