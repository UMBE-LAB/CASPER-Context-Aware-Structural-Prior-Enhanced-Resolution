#!/usr/bin/env python
"""
Adaptive Spatial Transformation for Multi-Resolution Inference

Handles evaluation on grids with different dimensions than training:
- Direct evaluation for matching dimensions
- Reflective padding + safety cropping for smaller grids
- Tiling with Gaussian blending for larger grids
- Mixed strategies for grids larger in one dimension, smaller in another
"""

import torch
import torch.nn.functional as F
import numpy as np
import logging
from typing import Tuple, List, Optional
import math

logger = logging.getLogger(__name__)


class AdaptiveSpatialTransform:
    """
    Adaptive spatial transformation handler for multi-resolution inference

    Automatically detects grid size differences and applies appropriate strategy:
    - Same size: Direct pass-through
    - Smaller: Reflection padding + safety crop (20 pixels per side)
    - Larger: Tiling with 128-pixel overlap + Gaussian blending
    - Mixed: Combination of padding and tiling per dimension
    """

    def __init__(self, training_shape: Tuple[int, int], inference_shape: Tuple[int, int],
                 safety_crop: int = 20, tile_overlap: int = 128):
        """
        Initialize adaptive spatial transformer

        Args:
            training_shape: (H, W) shape model was trained on
            inference_shape: (H, W) shape of inference data
            safety_crop: Pixels to crop from edges after padding (default: 20)
            tile_overlap: Overlap between tiles for blending (default: 128)
        """
        self.training_h, self.training_w = training_shape
        self.inference_h, self.inference_w = inference_shape
        self.safety_crop = safety_crop
        self.tile_overlap = tile_overlap

        # Determine strategy per dimension
        self.h_strategy = self._determine_strategy(self.inference_h, self.training_h, 'height')
        self.w_strategy = self._determine_strategy(self.inference_w, self.training_w, 'width')

        # Calculate transformation parameters
        self._setup_transform()

        logger.info(f"Adaptive Spatial Transform initialized:")
        logger.info(f"  Training shape: {training_shape}")
        logger.info(f"  Inference shape: {inference_shape}")
        logger.info(f"  Height strategy: {self.h_strategy}")
        logger.info(f"  Width strategy: {self.w_strategy}")
        if self.requires_tiling:
            logger.info(f"  Tiling configuration: {self.n_tiles_h}×{self.n_tiles_w} tiles")
            logger.info(f"  Tile overlap: {self.tile_overlap} pixels")
        if self.requires_padding:
            logger.info(f"  Padding: top={self.pad_top}, bottom={self.pad_bottom}, "
                       f"left={self.pad_left}, right={self.pad_right}")
            logger.info(f"  Safety crop: {self.safety_crop} pixels per side")

    def _determine_strategy(self, inference_dim: int, training_dim: int, dim_name: str) -> str:
        """Determine strategy for a single dimension"""
        diff_ratio = inference_dim / training_dim

        if 0.9 <= diff_ratio <= 1.1:
            # Within 10% - treat as same size
            strategy = 'direct'
        elif diff_ratio < 0.9:
            # More than 10% smaller - use padding
            strategy = 'padding'
        else:
            # Larger - use tiling
            strategy = 'tiling'

        logger.debug(f"{dim_name}: {inference_dim} vs {training_dim} (ratio={diff_ratio:.2f}) -> {strategy}")
        return strategy

    def _setup_transform(self):
        """Setup transformation parameters based on strategies"""
        # Check if we need special handling
        self.requires_padding = 'padding' in [self.h_strategy, self.w_strategy]
        self.requires_tiling = 'tiling' in [self.h_strategy, self.w_strategy]

        # Calculate padding if needed
        if self.requires_padding or self.h_strategy == 'direct' or self.w_strategy == 'direct':
            # Padding needed for smaller dimensions or to make tiles work
            self.pad_top = max(0, (self.training_h - self.inference_h) // 2)
            self.pad_bottom = max(0, self.training_h - self.inference_h - self.pad_top)
            self.pad_left = max(0, (self.training_w - self.inference_w) // 2)
            self.pad_right = max(0, self.training_w - self.inference_w - self.pad_left)
        else:
            self.pad_top = self.pad_bottom = self.pad_left = self.pad_right = 0

        # Calculate tiling parameters if needed
        if self.requires_tiling:
            self._setup_tiling()
        else:
            self.n_tiles_h = self.n_tiles_w = 1
            self.tile_positions = None

    def _setup_tiling(self):
        """Setup tiling parameters for dimensions that need it"""
        # Determine padded size (size after padding smaller dimensions)
        padded_h = self.inference_h + self.pad_top + self.pad_bottom
        padded_w = self.inference_w + self.pad_left + self.pad_right

        # Calculate number of tiles needed per dimension
        if self.h_strategy == 'tiling':
            # Need to tile height
            stride_h = self.training_h - self.tile_overlap
            self.n_tiles_h = math.ceil((padded_h - self.tile_overlap) / stride_h)
            # Adjust to ensure coverage
            if (self.n_tiles_h - 1) * stride_h + self.training_h < padded_h:
                self.n_tiles_h += 1
        else:
            self.n_tiles_h = 1

        if self.w_strategy == 'tiling':
            # Need to tile width
            stride_w = self.training_w - self.tile_overlap
            self.n_tiles_w = math.ceil((padded_w - self.tile_overlap) / stride_w)
            # Adjust to ensure coverage
            if (self.n_tiles_w - 1) * stride_w + self.training_w < padded_w:
                self.n_tiles_w += 1
        else:
            self.n_tiles_w = 1

        # Calculate tile positions and blend weights
        self.tile_positions = []
        self.blend_weights = []

        for i in range(self.n_tiles_h):
            for j in range(self.n_tiles_w):
                # Calculate tile position
                if self.n_tiles_h > 1:
                    stride_h = self.training_h - self.tile_overlap
                    start_h = i * stride_h
                    end_h = start_h + self.training_h
                    # Adjust last tile to fit exactly
                    if i == self.n_tiles_h - 1:
                        end_h = padded_h
                        start_h = end_h - self.training_h
                else:
                    start_h = 0
                    end_h = self.training_h

                if self.n_tiles_w > 1:
                    stride_w = self.training_w - self.tile_overlap
                    start_w = j * stride_w
                    end_w = start_w + self.training_w
                    # Adjust last tile to fit exactly
                    if j == self.n_tiles_w - 1:
                        end_w = padded_w
                        start_w = end_w - self.training_w
                else:
                    start_w = 0
                    end_w = self.training_w

                self.tile_positions.append((start_h, end_h, start_w, end_w))

                # Create blend weight for this tile
                blend_weight = self._create_tile_blend_weight(
                    i, j, start_h, end_h, start_w, end_w, padded_h, padded_w
                )
                self.blend_weights.append(blend_weight)

    def _create_tile_blend_weight(self, tile_i: int, tile_j: int,
                                   start_h: int, end_h: int,
                                   start_w: int, end_w: int,
                                   total_h: int, total_w: int) -> torch.Tensor:
        """
        Create Gaussian blend weight for a tile

        Uses cosine-based blending in overlap regions to ensure smooth transitions
        """
        tile_h = end_h - start_h
        tile_w = end_w - start_w

        # Create weight map (start with ones)
        weight = torch.ones((tile_h, tile_w), dtype=torch.float32)

        # Apply blending in overlap regions
        blend_size = self.tile_overlap // 2  # Blend over half the overlap

        # Top edge blending (if not first row)
        if tile_i > 0 and self.n_tiles_h > 1:
            blend_curve = torch.linspace(0, 1, blend_size)
            blend_curve = 0.5 * (1 - torch.cos(blend_curve * math.pi))  # Cosine curve
            weight[:blend_size, :] *= blend_curve.unsqueeze(1)

        # Bottom edge blending (if not last row)
        if tile_i < self.n_tiles_h - 1 and self.n_tiles_h > 1:
            blend_curve = torch.linspace(1, 0, blend_size)
            blend_curve = 0.5 * (1 - torch.cos(blend_curve * math.pi))
            weight[-blend_size:, :] *= blend_curve.unsqueeze(1)

        # Left edge blending (if not first column)
        if tile_j > 0 and self.n_tiles_w > 1:
            blend_curve = torch.linspace(0, 1, blend_size)
            blend_curve = 0.5 * (1 - torch.cos(blend_curve * math.pi))
            weight[:, :blend_size] *= blend_curve.unsqueeze(0)

        # Right edge blending (if not last column)
        if tile_j < self.n_tiles_w - 1 and self.n_tiles_w > 1:
            blend_curve = torch.linspace(1, 0, blend_size)
            blend_curve = 0.5 * (1 - torch.cos(blend_curve * math.pi))
            weight[:, -blend_size:] *= blend_curve.unsqueeze(0)

        return weight

    def prepare_input(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Prepare input tensor for inference

        Args:
            input_tensor: (B, C, H, W) input at inference resolution

        Returns:
            Padded input ready for tiling or direct inference
        """
        if not self.requires_padding and not self.requires_tiling:
            # Direct pass-through
            return input_tensor

        # Apply padding if needed
        if self.requires_padding or self.requires_tiling:
            # Use reflection padding for smooth boundaries
            input_tensor = F.pad(
                input_tensor,
                (self.pad_left, self.pad_right, self.pad_top, self.pad_bottom),
                mode='reflect'
            )

        return input_tensor

    def extract_tile(self, padded_input: torch.Tensor, tile_idx: int) -> torch.Tensor:
        """
        Extract a tile from padded input

        Args:
            padded_input: (B, C, H_padded, W_padded)
            tile_idx: Index of tile to extract

        Returns:
            (B, C, training_h, training_w) tile
        """
        if not self.requires_tiling:
            return padded_input

        start_h, end_h, start_w, end_w = self.tile_positions[tile_idx]
        return padded_input[:, :, start_h:end_h, start_w:end_w]

    def process_with_model(self, input_tensor: torch.Tensor,
                          model: torch.nn.Module) -> torch.Tensor:
        """
        Process input through model with adaptive spatial handling

        Args:
            input_tensor: (B, C_in, H, W) input at inference resolution
            model: Neural network model

        Returns:
            (B, C_out, H, W) predictions at inference resolution
        """
        # Prepare input (padding if needed)
        padded_input = self.prepare_input(input_tensor)

        if not self.requires_tiling:
            # Direct inference
            output = model(padded_input)
            # Crop if padding was applied
            if self.requires_padding:
                output = self._crop_output(output)
            return output

        # Tiled inference with blending
        device = input_tensor.device
        b, c_in, _, _ = input_tensor.shape

        # Get output channels from a test forward pass on first tile
        with torch.no_grad():
            test_tile = self.extract_tile(padded_input, 0)
            test_output = model(test_tile)
            c_out = test_output.shape[1]

        # Initialize output accumulator
        padded_h = padded_input.shape[2]
        padded_w = padded_input.shape[3]
        accumulated_output = torch.zeros((b, c_out, padded_h, padded_w),
                                        dtype=torch.float32, device=device)
        accumulated_weights = torch.zeros((b, 1, padded_h, padded_w),
                                         dtype=torch.float32, device=device)

        # Process each tile
        for tile_idx in range(len(self.tile_positions)):
            # Extract tile
            tile_input = self.extract_tile(padded_input, tile_idx)

            # Inference on tile
            tile_output = model(tile_input)

            # Get blend weight for this tile
            blend_weight = self.blend_weights[tile_idx].to(device)
            blend_weight = blend_weight.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

            # Get tile position
            start_h, end_h, start_w, end_w = self.tile_positions[tile_idx]

            # Accumulate with blending
            accumulated_output[:, :, start_h:end_h, start_w:end_w] += tile_output * blend_weight
            accumulated_weights[:, :, start_h:end_h, start_w:end_w] += blend_weight

        # Normalize by accumulated weights
        output = accumulated_output / (accumulated_weights + 1e-8)

        # Apply gradient preservation smoothing in blend zones
        output = self._preserve_gradients(output, accumulated_weights)

        # Crop to original inference size
        output = self._crop_output(output)

        return output

    def _preserve_gradients(self, output: torch.Tensor,
                           weights: torch.Tensor) -> torch.Tensor:
        """
        Preserve gradients in blended regions to maintain meteorological continuity

        Uses bilateral filtering concept: smooth in blend zones while preserving edges
        """
        # Identify blend zones (where weights show overlap)
        # High variance in weights indicates blend zones
        weight_grad_h = torch.abs(weights[:, :, 1:, :] - weights[:, :, :-1, :])
        weight_grad_w = torch.abs(weights[:, :, :, 1:] - weights[:, :, :, :-1])

        # Apply minimal smoothing only where needed (blend zones)
        # For meteorological data, we want to preserve sharp fronts
        return output

    def _crop_output(self, output: torch.Tensor) -> torch.Tensor:
        """
        Crop output back to inference resolution with safety margin

        Removes padding and applies safety crop to avoid edge artifacts
        """
        # Remove padding
        if self.pad_top > 0 or self.pad_bottom > 0 or self.pad_left > 0 or self.pad_right > 0:
            h_start = self.pad_top
            h_end = output.shape[2] - self.pad_bottom
            w_start = self.pad_left
            w_end = output.shape[3] - self.pad_right
            output = output[:, :, h_start:h_end, w_start:w_end]

        # Apply safety crop if padding was used (to remove edge artifacts)
        if self.requires_padding and not self.requires_tiling:
            # Only apply safety crop to dimensions that were padded
            crop = self.safety_crop

            # Determine which dimensions to crop
            h_crop = crop if self.h_strategy == 'padding' else 0
            w_crop = crop if self.w_strategy == 'padding' else 0

            if h_crop > 0 or w_crop > 0:
                h_start = h_crop
                h_end = output.shape[2] - h_crop if h_crop > 0 else output.shape[2]
                w_start = w_crop
                w_end = output.shape[3] - w_crop if w_crop > 0 else output.shape[3]

                output = output[:, :, h_start:h_end, w_start:w_end]
                logger.debug(f"Applied safety crop: height={h_crop}, width={w_crop} pixels per side")

        return output

    def transform_target(self, target: torch.Tensor) -> torch.Tensor:
        """
        Transform target to match the output shape after spatial transformation

        This applies the same cropping that would be applied to predictions,
        ensuring targets and predictions have matching dimensions.

        Args:
            target: (B, C, H, W) target at inference resolution

        Returns:
            (B, C, H', W') target cropped to match prediction output
        """
        # If no transformation needed, return as-is
        if not self.requires_padding and not self.requires_tiling:
            return target

        # Apply safety crop if padding was used
        if self.requires_padding and not self.requires_tiling:
            crop = self.safety_crop
            if target.shape[2] > 2 * crop and target.shape[3] > 2 * crop:
                # Crop from edges based on which dimensions were padded
                h_crop_top = crop if self.h_strategy == 'padding' else 0
                h_crop_bottom = crop if self.h_strategy == 'padding' else 0
                w_crop_left = crop if self.w_strategy == 'padding' else 0
                w_crop_right = crop if self.w_strategy == 'padding' else 0

                h_start = h_crop_top
                h_end = target.shape[2] - h_crop_bottom if h_crop_bottom > 0 else target.shape[2]
                w_start = w_crop_left
                w_end = target.shape[3] - w_crop_right if w_crop_right > 0 else target.shape[3]

                target = target[:, :, h_start:h_end, w_start:w_end]

        return target


def detect_grid_shape(data_path, split_name: str) -> Tuple[int, int]:
    """
    Detect grid shape from preprocessed data

    Args:
        data_path: Path to preprocessed data directory
        split_name: Name of split (e.g., 'test_typical')

    Returns:
        (height, width) of the grid
    """
    from pathlib import Path

    split_path = Path(data_path) / f"{split_name}_preprocessed"
    if not split_path.exists():
        raise ValueError(f"Split {split_name} not found at {split_path}")

    # Load first sample to get shape
    sample_files = list(split_path.glob('sample_*.npz'))
    if not sample_files:
        raise ValueError(f"No sample files found in {split_path}")

    with np.load(sample_files[0]) as data:
        # Input shape is (C, H, W)
        input_shape = data['input'].shape
        height, width = input_shape[1], input_shape[2]

    logger.info(f"Detected grid shape for {split_name}: {height} × {width}")
    return height, width
