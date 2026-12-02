# CSI-CLIP
# Copyright (c) 2026 GREAT contributors.
# This source code is released under the license found in the repository root.

import numpy as np


_EPS = 1e-8


def complex_to_channels(cfr_complex):
    """Convert a complex CFR sample to a two-channel real/imaginary tensor."""
    return np.stack((np.real(cfr_complex), np.imag(cfr_complex)), axis=0)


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


def cfr_to_cir(cfr):
    """Convert two-channel CFR to two-channel CIR with IFFT over subcarriers."""
    cfr_complex = cfr[0] + 1j * cfr[1]
    cir_complex = np.fft.ifft(cfr_complex, axis=-1)
    return np.stack((np.real(cir_complex), np.imag(cir_complex)), axis=0)


def build_cir_cfr_pair(cfr_complex, normalize=True):
    """Build naturally aligned CIR/CFR views for CLIP-style contrastive training."""
    cfr = complex_to_channels(cfr_complex).astype(np.float32)
    if normalize:
        cfr = min_max_normalize(cfr).astype(np.float32)
    cir = cfr_to_cir(cfr).astype(np.float32)
    return cir, cfr

