"""
Dataset wrapper for CorrDiff training on CASPER's WRF data.

Loads CASPER .npz files and presents them as (img_clean, img_lr) pairs
with reflection padding to 368x400 (divisible by 16 for SongUNet).

Supports two modes:
- "all_levels": Full 53 input / 42 output channels (all 10 vertical levels)
- "surface": Surface level only — 10 input / 6 output channels (fast training)

Surface channel extraction:
  Input (53ch full):  [U×10, V×10, T×10, RH×10, P×10, PSFC, LU_INDEX, HGT_M]
  Input (10ch surface): [U@0, V@0, T@0, RH@0, P@0, PSFC, LU_INDEX, HGT_M] = 8ch
  But we also need P as a field, so: 8 channels

  Output (42ch full):  [T×10, U×10, V×10, RH×10, T2, TSK]
  Output (6ch surface): [T@0, U@0, V@0, RH@0, T2, TSK] = 6ch
"""

import glob
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Padding: 363->368 (3 top + 2 bottom), 390->400 (5 left + 5 right)
PAD_TOP, PAD_BOTTOM = 3, 2
PAD_LEFT, PAD_RIGHT = 5, 5
PADDED_H, PADDED_W = 368, 400
ORIG_H, ORIG_W = 363, 390

# Channel indices for surface-only mode
# Input: U(0-9), V(10-19), T(20-29), RH(30-39), P(40-49), PSFC(50), LU(51), HGT(52)
INPUT_SURFACE_INDICES = [0, 10, 20, 30, 40, 50, 51, 52]  # 8 channels
# Output: T(0-9), U(10-19), V(20-29), RH(30-39), T2(40), TSK(41)
OUTPUT_SURFACE_INDICES = [0, 10, 20, 30, 40, 41]  # 6 channels

N_INPUT_SURFACE = len(INPUT_SURFACE_INDICES)   # 8
N_OUTPUT_SURFACE = len(OUTPUT_SURFACE_INDICES)  # 6
N_INPUT_ALL = 53
N_OUTPUT_ALL = 42


def pad_tensor(x: torch.Tensor) -> torch.Tensor:
    """Reflection-pad (C, 363, 390) -> (C, 368, 400)."""
    return F.pad(x, (PAD_LEFT, PAD_RIGHT, PAD_TOP, PAD_BOTTOM), mode="reflect")


def crop_tensor(x: torch.Tensor) -> torch.Tensor:
    """Crop (C, 368, 400) -> (C, 363, 390)."""
    return x[:, PAD_TOP:PAD_TOP + ORIG_H, PAD_LEFT:PAD_LEFT + ORIG_W]


class CorrDiffWRFDataset(Dataset):
    """
    Wraps CASPER .npz files for CorrDiff training.

    Returns (img_clean, img_lr) where:
        img_lr = conditioning input
        img_clean = prediction target
    Both padded to (368, 400) for SongUNet compatibility.

    Args:
        data_path: path to processed_data/
        split: "training" or "test_extreme"
        mode: "surface" (8 input / 6 output) or "all_levels" (53 / 42)
    """

    def __init__(self, data_path: str, split: str = "training", mode: str = "surface"):
        self.data_path = Path(data_path)
        self.split_dir = self.data_path / f"{split}_preprocessed"
        self.mode = mode

        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.sample_files = sorted(self.split_dir.glob("sample_*.npz"))
        if not self.sample_files:
            raise FileNotFoundError(f"No sample files in {self.split_dir}")

        if mode == "surface":
            self.n_input = N_INPUT_SURFACE
            self.n_output = N_OUTPUT_SURFACE
        else:
            self.n_input = N_INPUT_ALL
            self.n_output = N_OUTPUT_ALL

        logger.info(f"CorrDiffWRFDataset: {len(self.sample_files)} samples, {split}, "
                     f"mode={mode} ({self.n_input} input / {self.n_output} output channels)")

    def __len__(self):
        return len(self.sample_files)

    def __getitem__(self, idx):
        data = np.load(self.sample_files[idx])
        inp_full = data["input"].astype(np.float32)    # (53, 363, 390)
        out_full = data["output"].astype(np.float32)    # (42, 363, 390)

        if self.mode == "surface":
            img_lr = torch.from_numpy(inp_full[INPUT_SURFACE_INDICES])      # (8, 363, 390)
            img_clean = torch.from_numpy(out_full[OUTPUT_SURFACE_INDICES])  # (6, 363, 390)
        else:
            img_lr = torch.from_numpy(inp_full)
            img_clean = torch.from_numpy(out_full)

        # Pad to (368, 400)
        img_lr = pad_tensor(img_lr)
        img_clean = pad_tensor(img_clean)

        return img_clean, img_lr
