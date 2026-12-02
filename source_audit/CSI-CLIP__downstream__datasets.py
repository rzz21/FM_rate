# CSI-CLIP
# Copyright (c) 2026 GREAT contributors.
# This source code is released under the license found in the repository root.

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from augmentations import complex_to_channels, min_max_normalize


TASK_TO_LABEL = {
    "positioning": "pos",
    "beam": "bm",
    "los": "los",
}


def preprocess_csi(sample, normalize=True):
    """Convert a CSI/CFR sample to a two-channel float tensor layout."""
    sample = np.asarray(sample)

    while sample.ndim > 2 and sample.shape[0] == 1:
        sample = sample[0]

    if np.iscomplexobj(sample):
        csi = complex_to_channels(sample)
    elif sample.ndim == 3 and sample.shape[0] == 2:
        csi = sample
    elif sample.ndim == 3 and sample.shape[-1] == 2:
        csi = np.moveaxis(sample, -1, 0)
    elif sample.ndim == 2:
        csi = np.stack((sample, np.zeros_like(sample)), axis=0)
    else:
        raise ValueError(f"Unsupported CSI sample shape: {sample.shape}")

    csi = csi.astype(np.float32)
    if normalize:
        csi = min_max_normalize(csi).astype(np.float32)
    return csi


def resize_csi(csi, target_size):
    tensor = torch.from_numpy(csi)
    if target_size is not None and tuple(tensor.shape[-2:]) != tuple(target_size):
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=tuple(target_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return tensor


class DeepMIMODownstreamDataset(Dataset):
    """DeepMIMO-style downstream dataset used by CSI-CLIP.

    Expected files under `scenario_dir`:
      - `{stage}_csi.npy` for all tasks
      - `{stage}_pos.npy` for positioning
      - `{stage}_bm.npy` for beam management
      - `{stage}_los.npy` for LOS/NLOS classification
    """

    def __init__(
        self,
        scenario_dir,
        stage,
        task,
        csi_shape=(256, 256),
        target_size=(256, 256),
        normalize=True,
        reshape=True,
    ):
        if task not in TASK_TO_LABEL:
            raise ValueError(f"Unsupported task={task}. Use one of {sorted(TASK_TO_LABEL)}.")

        csi_path = os.path.join(scenario_dir, f"{stage}_csi.npy")
        if not os.path.isfile(csi_path):
            raise FileNotFoundError(f"CSI file not found: {csi_path}")

        csi = np.load(csi_path, mmap_mode="r")
        self.csi = csi.reshape(-1, *csi_shape) if reshape else csi
        self.task = task
        self.normalize = normalize
        self.target_size = target_size

        label_name = TASK_TO_LABEL[task]
        self.labels = None
        if label_name is not None:
            label_path = os.path.join(scenario_dir, f"{stage}_{label_name}.npy")
            if not os.path.isfile(label_path):
                raise FileNotFoundError(f"Label file not found: {label_path}")
            self.labels = np.load(label_path, mmap_mode="r")

        if self.labels is not None and len(self.labels) != len(self.csi):
            raise ValueError(
                f"CSI/label length mismatch for {scenario_dir} {stage}: "
                f"{len(self.csi)} CSI samples vs {len(self.labels)} labels."
            )

    def __len__(self):
        return len(self.csi)

    def __getitem__(self, index):
        csi = preprocess_csi(self.csi[index], normalize=self.normalize)
        csi = resize_csi(csi, self.target_size)

        label = self.labels[index]
        if self.task == "positioning":
            label = torch.as_tensor(np.asarray(label)[:2].copy(), dtype=torch.float32)
        elif self.task in {"beam", "los"}:
            label = torch.as_tensor(np.asarray(label).squeeze().copy(), dtype=torch.long)
        else:
            raise ValueError(f"Unsupported task={self.task}")

        return csi, label
