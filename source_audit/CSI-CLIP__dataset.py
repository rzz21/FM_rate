# CSI-CLIP
# Copyright (c) 2026 GREAT contributors.
# This source code is released under the license found in the repository root.

import os

import numpy as np
import torch
from torch.utils.data import Dataset

from augmentations import build_cir_cfr_pair


class CustomDataset(Dataset):
    def __init__(self, data_dir, normalize=True, cfr_shape=(256, 256)):
        cfr_path = os.path.join(data_dir, "cfr.npy")
        self.cfr_data = np.load(cfr_path, mmap_mode="r").reshape(-1, *cfr_shape)
        self.normalize = normalize

    def __len__(self):
        return self.cfr_data.shape[0]

    def __getitem__(self, idx):
        cir, cfr = build_cir_cfr_pair(self.cfr_data[idx], normalize=self.normalize)
        return torch.from_numpy(cir), torch.from_numpy(cfr)
