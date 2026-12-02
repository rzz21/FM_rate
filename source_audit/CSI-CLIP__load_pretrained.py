"""Load released CSI-CLIP weights and run a minimal feature smoke test."""

import argparse
from pathlib import Path

import numpy as np
import torch

from augmentations import build_cir_cfr_pair
from model import CSICLIP


def load_weight_file(path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0
        checkpoint = torch.load(path, map_location="cpu")
    return checkpoint.get("model", checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", type=Path, help="Optional complex CSI .npy file")
    parser.add_argument("--sample-index", default=0, type=int)
    args = parser.parse_args()

    model = CSICLIP(embed_dim=256)
    model.load_state_dict(load_weight_file(args.checkpoint), strict=True)
    model = model.to(args.device).eval()

    if args.input is None:
        csi = torch.zeros(1, 2, 256, 256)
        input_description = "synthetic zero-valued smoke-test input"
    else:
        samples = np.load(args.input, mmap_mode="r").reshape(-1, 256, 256)
        _, csi_array = build_cir_cfr_pair(samples[args.sample_index])
        csi = torch.from_numpy(csi_array).unsqueeze(0)
        input_description = f"{args.input}, sample {args.sample_index}"
    csi = csi.to(args.device)

    with torch.inference_mode():
        embedding = model.encode_csi(csi)
    print(f"Loaded {args.checkpoint}")
    print(f"Input: {input_description}")
    print(f"CSI embedding shape: {tuple(embedding.shape)}")


if __name__ == "__main__":
    main()
