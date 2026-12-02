# CSI-MAE
# Copyright (c) 2026 GREAT contributors.
# This source code is released under the license found in the repository root.
# Portions of this file are adapted from MAE:
# https://github.com/facebookresearch/mae
# Original MAE portions Copyright (c) Meta Platforms, Inc. and affiliates.

import os
import numpy as np
from torch.utils.data import Dataset
import torch


_EPS = 1e-8

# Statistics used by the released Sionna/3GPP pre-training runs. They are kept
# explicit so feature extraction and continued pre-training use the same input
# distribution as the published Base and Large checkpoints.
PRETRAIN_CHANNEL_MEAN = np.array([-5.5445e-10, -5.5445e-10], dtype=np.float32)
PRETRAIN_CHANNEL_VARIANCE = np.array([5.7916e-10, 5.7916e-10], dtype=np.float32)


def min_max_normalize(sample, data_min=None, data_max=None):
    """Apply per-channel min-max normalization without publishing dataset statistics."""
    if data_min is None:
        data_min = np.min(sample, axis=(1, 2), keepdims=True)
    else:
        data_min = np.asarray(data_min)[:, np.newaxis, np.newaxis]

    if data_max is None:
        data_max = np.max(sample, axis=(1, 2), keepdims=True)
    else:
        data_max = np.asarray(data_max)[:, np.newaxis, np.newaxis]

    return (sample - data_min) / (data_max - data_min + _EPS)


def standardize_pretrain_csi(
    sample,
    mean=PRETRAIN_CHANNEL_MEAN,
    variance=PRETRAIN_CHANNEL_VARIANCE,
):
    """Apply the channel-wise normalization used by released pre-training weights."""
    mean = np.asarray(mean, dtype=np.float32)[:, np.newaxis, np.newaxis]
    variance = np.asarray(variance, dtype=np.float32)[:, np.newaxis, np.newaxis]
    return (sample - mean) / np.sqrt(variance)


def preprocess_pretrain_csi(cfr_complex):
    """Convert complex CSI to standardized real/imaginary float32 channels."""
    cfr = np.stack((np.real(cfr_complex), np.imag(cfr_complex)), axis=0)
    return standardize_pretrain_csi(cfr.astype(np.float32)).astype(np.float32)


class PretrainCSIDataset(Dataset):
    def __init__(self, data_dir):
        cfr_path = os.path.join(data_dir,f"cfr.npy")
        self.cfr_data = np.load(cfr_path,mmap_mode='r').reshape(-1,256,256)

    def __len__(self):
        return self.cfr_data.shape[0]
    
    def __getitem__(self, idx):
        cfr = preprocess_pretrain_csi(self.cfr_data[idx])
        return torch.from_numpy(cfr)


# Backward-compatible name used by early internal scripts.
CustomDataset = PretrainCSIDataset

class FeedBackDataset(Dataset):
    def __init__(self, path, stage):

        self.dir = path
        cfr_dir = os.path.join(path,f'{stage}_csi.npy')
        self.cfr = np.load(cfr_dir,mmap_mode='r').reshape(-1,256,256)
 
    
    def __len__(self):
        return self.cfr.shape[0] 
    

    def __getitem__(self, index):

        cfr = self.cfr[index]
        cfr = self.DataTransform_CFR(cfr)
        cfr = torch.tensor(cfr, dtype=torch.float32)
        return cfr

    def complex2float(self,cfr_complex):
        real_cfr = np.real(cfr_complex)
        imag_cfr = np.imag(cfr_complex)
        cfr = np.stack((real_cfr,imag_cfr), axis=0)
        return cfr

    def convert_cir(self,cfr):
        cfr_complex = cfr[0] + 1j * cfr[1]
        cir_complex = np.fft.ifft(cfr_complex,axis=-1)
        cir = np.stack([np.real(cir_complex),np.imag(cir_complex)],axis=0)
        return cir

    def DataTransform_CFR(self, sample):
        """Simplely use the jittering augmentation. Feel free to add more autmentations you want,
        but we noticed that in TF-C framework, the augmentation has little impact on the final transferring performance."""
        sample = self.complex2float(sample)
        sample = self.normalize_sample(sample)
        return sample
    
    def normalize_sample(self,sample):
        return min_max_normalize(sample)


class PosDataset(Dataset):
    def __init__(self, path, stage):

        self.dir = path
        cfr_dir = os.path.join(path,f'{stage}_csi.npy')
        self.cfr = np.load(cfr_dir,mmap_mode='r').reshape(-1,256,256)
        pos_dir = os.path.join(path,f'{stage}_pos.npy')
        self.pos = np.load(pos_dir)[:,:2]
 
    
    def __len__(self):
        return self.cfr.shape[0] 
    

    def __getitem__(self, index):

        cfr = self.cfr[index]
        cfr = self.DataTransform_CFR(cfr)
        cfr = torch.tensor(cfr, dtype=torch.float32)

        pos = self.pos[index]
        pos = torch.tensor(pos, dtype=torch.float32)

        return cfr,pos

    def complex2float(self,cfr_complex):
        real_cfr = np.real(cfr_complex)
        imag_cfr = np.imag(cfr_complex)
        cfr = np.stack((real_cfr,imag_cfr), axis=0)
        return cfr

    def convert_cir(self,cfr):
        cfr_complex = cfr[0] + 1j * cfr[1]
        cir_complex = np.fft.ifft(cfr_complex,axis=-1)
        cir = np.stack([np.real(cir_complex),np.imag(cir_complex)],axis=0)
        return cir

    def DataTransform_CFR(self, sample):
        """Simplely use the jittering augmentation. Feel free to add more autmentations you want,
        but we noticed that in TF-C framework, the augmentation has little impact on the final transferring performance."""
        sample = self.complex2float(sample)
        sample = self.normalize_sample(sample)
        return sample
    
    def normalize_sample(self,sample):
        return min_max_normalize(sample)
    

class FreqDataset(Dataset):
    def __init__(self, base_path, pred_path, stage):

        cfr_base_dir = os.path.join(base_path,f'{stage}_csi.npy')
        self.cfr_base = np.load(cfr_base_dir,mmap_mode='r').reshape(-1,256,256)
        cfr_extra_dir = os.path.join(pred_path,f'{stage}_csi.npy')
        self.cfr_extra = np.load(cfr_extra_dir,mmap_mode='r').reshape(-1,256,256)
 
    
    def __len__(self):
        return self.cfr_base.shape[0] 
    

    def __getitem__(self, index):

        cfr_base = self.cfr_base[index]
        cfr_base = self.DataTransform_CFR(cfr_base)
        cfr_base = torch.tensor(cfr_base, dtype=torch.float32)

        cfr_extra = self.cfr_extra[index]
        cfr_extra = self.DataTransform_CFR(cfr_extra)
        cfr_extra = torch.tensor(cfr_extra, dtype=torch.float32)

        return cfr_base,cfr_extra

    def complex2float(self,cfr_complex):
        real_cfr = np.real(cfr_complex)
        imag_cfr = np.imag(cfr_complex)
        cfr = np.stack((real_cfr,imag_cfr), axis=0)
        return cfr

    def convert_cir(self,cfr):
        cfr_complex = cfr[0] + 1j * cfr[1]
        cir_complex = np.fft.ifft(cfr_complex,axis=-1)
        cir = np.stack([np.real(cir_complex),np.imag(cir_complex)],axis=0)
        return cir

    def DataTransform_CFR(self, sample):
        """Simplely use the jittering augmentation. Feel free to add more autmentations you want,
        but we noticed that in TF-C framework, the augmentation has little impact on the final transferring performance."""
        sample = self.complex2float(sample)
        sample = self.normalize_sample(sample)
        return sample
    
    def normalize_sample(self,sample):
        return min_max_normalize(sample)

class SionnaDataset(Dataset):
    def __init__(self, base_path, pred_path, stage):

        cfr_base_dir = os.path.join(base_path,f'{stage}_data.npy')
        self.cfr_base = np.load(cfr_base_dir,mmap_mode='r')
        cfr_extra_dir = os.path.join(pred_path,f'{stage}_data.npy')
        self.cfr_extra = np.load(cfr_extra_dir,mmap_mode='r')
    
    def __len__(self):
        return self.cfr_base.shape[0] 
    

    def __getitem__(self, index):

        cfr_base = self.cfr_base[index]
        cfr_base = torch.tensor(cfr_base, dtype=torch.float32)

        cfr_extra = self.cfr_extra[index]
        cfr_extra = torch.tensor(cfr_extra, dtype=torch.float32)
       
        return cfr_base, cfr_extra
