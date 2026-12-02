# CSI-CLIP
# Copyright (c) 2026 GREAT contributors.
# This source code is released under the license found in the repository root.

from collections import OrderedDict

import torch
import torch.nn as nn


class ResNetCSIBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision import models

        resnet = models.resnet50()
        resnet.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class CSIEncoderHead(nn.Module):
    def __init__(self, output_dim, hidden_dim=512):
        super().__init__()
        self.backbone = ResNetCSIBackbone()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(2048, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_downstream_model(task, num_classes=64):
    if task == "positioning":
        return CSIEncoderHead(output_dim=2)
    if task == "beam":
        return CSIEncoderHead(output_dim=num_classes)
    if task == "los":
        return CSIEncoderHead(output_dim=2)
    raise ValueError(f"Unsupported task={task}")


def freeze_backbone(model):
    for param in model.backbone.parameters():
        param.requires_grad = False


def load_csi_clip_backbone(model, checkpoint_path):
    """Load the CSI encoder part from a CSI-CLIP checkpoint into a downstream model."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint

    prefix_map = (
        "module.csi_encoder.encoder.",
        "csi_encoder.encoder.",
        "module.cfr_encoder.encoder.",
        "cfr_encoder.encoder.",
        "module.cfr_backbone.encoder.",
        "cfr_backbone.encoder.",
        "module.cfr_backbone.",
        "cfr_backbone.",
    )

    mapped = OrderedDict()
    for key, value in state_dict.items():
        for prefix in prefix_map:
            if key.startswith(prefix):
                mapped[f"backbone.{key[len(prefix):]}"] = value
                break

    if not mapped:
        raise ValueError(
            f"No CSI encoder weights found in {checkpoint_path}. "
            "Expected keys such as csi_encoder.encoder.conv1.weight."
        )

    return model.load_state_dict(mapped, strict=False)
