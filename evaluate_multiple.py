#!/usr/bin/env python
"""
Multi-Model Evaluation Script for WRF Downscaling
Compares multiple models (U-Net and Random Forest) with comprehensive visualizations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import argparse
import logging
from pathlib import Path
import json
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.metrics import r2_score
from typing import Optional
import warnings
import pickle
import os
warnings.filterwarnings('ignore')

# Suppress sklearn parallel processing verbose output
os.environ['PYTHONWARNINGS'] = 'ignore'

# Import adaptive spatial transformation
from adaptive_spatial import AdaptiveSpatialTransform, detect_grid_shape

# Set publication-quality plot parameters
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 14

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# Define consistent color palette for models
COLOR_PALETTE = [
    '#1f77b4',  # Blue
    '#ff7f0e',  # Orange
    '#2ca02c',  # Green
    '#d62728',  # Red
    '#9467bd',  # Purple
    '#8c564b',  # Brown
    '#e377c2',  # Pink
    '#7f7f7f',  # Gray
    '#bcbd22',  # Olive
    '#17becf',  # Cyan
    '#aec7e8',  # Light Blue
    '#ffbb78',  # Light Orange
    '#98df8a',  # Light Green
    '#ff9896',  # Light Red
    '#c5b0d5',  # Light Purple
    '#c49c94',  # Light Brown
    '#f7b6d2',  # Light Pink
    '#c7c7c7',  # Light Gray
    '#dbdb8d',  # Light Olive
    '#9edae5',  # Light Cyan
]


class MultiModelEvaluator:
    def __init__(self, unet_paths=None, rf_paths=None,
                 data_path=None, output_dir=None, level_idx=None,
                 sample_selection_mode='best_mae', use_interpolation_baseline=False,
                 corrdiff_reg_path=None, corrdiff_diff_path=None):
        """
        Initialize multi-model evaluator for U-Net and/or Random Forest models

        Args:
            unet_paths: List of paths to U-Net model checkpoints
            rf_paths: List of paths to Random Forest model pickle files
            data_path: Path to preprocessed data
            output_dir: Output directory for results
            level_idx: Optional specific level to evaluate (None for auto-selection)
            sample_selection_mode: 'best_mae' for best MAE across all variables, 'mean' for mean across all timesteps
            use_interpolation_baseline: Whether to include bilinear interpolation baseline
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'Using device: {self.device}')

        self.unet_paths = unet_paths or []
        self.rf_paths = rf_paths or []
        self.use_interpolation_baseline = use_interpolation_baseline
        self.corrdiff_reg_path = Path(corrdiff_reg_path) if corrdiff_reg_path else None
        self.corrdiff_diff_path = Path(corrdiff_diff_path) if corrdiff_diff_path else None

        if (not self.unet_paths and not self.rf_paths
                and not self.use_interpolation_baseline
                and self.corrdiff_reg_path is None):
            raise ValueError("Must provide at least one U-Net or RF model checkpoint, or use --intr flag, or provide --corrdiff_reg")

        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Handle both single level and list of levels
        if level_idx is not None:
            self.specified_level_indices = level_idx if isinstance(level_idx, list) else [level_idx]
        else:
            self.specified_level_indices = None
        self.selected_level_idx = None
        self.selected_sample_idx = None
        self.sample_selection_mode = sample_selection_mode

        # Track model types and names
        self.model_types = []  # 'interpolation', 'rf', or 'unet'
        self.model_names = []
        self.models = []
        self.configs = []
        self.checkpoint_paths = []  # Track all checkpoint paths

        # Adaptive spatial transformation (initialized per split)
        self.spatial_transforms = {}  # split_name -> AdaptiveSpatialTransform
        self.training_grid_shape = None  # Will be detected from first model

        # Statistical downscaling parameters for all variables (fitted from training data)
        # Using quadratic polynomial regression: y = c0 + c1*x + c2*x^2
        self.poly_stats = None  # Dict mapping output var name to {'coeffs': array, 'r2': float}

        # Extract names and types - order: interpolation, RF, UNet
        # 1. Add interpolation baseline first if requested
        if self.use_interpolation_baseline:
            self.model_names.append('Quadratic_Intr')
            self.model_types.append('interpolation')
            self.models.append(None)  # Placeholder - will compute dynamically
            self.checkpoint_paths.append(None)
            logger.info("Added quadratic interpolation baseline model (will be first in plots)")

        # 2. Add RF models
        for path in self.rf_paths:
            name = Path(path).stem
            self.model_names.append(f"{name}")
            self.model_types.append('rf')
            self.checkpoint_paths.append(Path(path))

        # 3. Add CorrDiff model (if provided) — appears before UNet models in plots
        if self.corrdiff_reg_path is not None:
            self.model_names.append('CorrDiff')
            self.model_types.append('corrdiff')
            self.checkpoint_paths.append(self.corrdiff_reg_path)
            logger.info("Added CorrDiff model (surface-only, regression + optional diffusion)")

        # 4. Add UNet models
        for path in self.unet_paths:
            self.model_names.append(Path(path).stem)
            self.model_types.append('unet')
            self.checkpoint_paths.append(Path(path))

        logger.info(f"Model names (ordered): {self.model_names}")
        logger.info(f"Model types (ordered): {self.model_types}")

        # Assign colors to models
        self.model_colors = {name: COLOR_PALETTE[i % len(COLOR_PALETTE)]
                            for i, name in enumerate(self.model_names)}

        # Load all models (UNet, RF, and/or CorrDiff; skip interpolation placeholder)
        # This will also rebuild self.configs to match model order
        if self.unet_paths or self.rf_paths or self.corrdiff_reg_path is not None:
            self.load_all_models()
        elif self.use_interpolation_baseline:
            # If only using interpolation baseline, load default config
            self.configs.append(self._load_default_config())

        # Use the first model's config for data loading parameters
        self.base_config = self.configs[0]
        self.output_vars = self.base_config['data']['variables']['output']
        self.var_names = [var['name'] for var in self.output_vars]
        self.levels = self.base_config['data'].get('levels', 39)

        # Load normalization parameters
        self._load_normalization_params()

        # Detect training grid shape from training data
        self._detect_training_grid_shape()

        # Fit statistical downscaling model for T2 and TSK if using interpolation baseline
        if self.use_interpolation_baseline:
            self._fit_statistical_downscaling()

        # Variable full names mapping
        self.var_full_names = {
            'T': 'Temperature',
            'U': 'U-Wind',
            'V': 'V-Wind',
            'RH': 'Relative Humidity',
            'P': 'Pressure',
            'Q': 'Mixing Ratio',
            'T2': '2m Temperature',
            'TSK': 'Skin Temperature',
            'Q2': '2m Mixing Ratio',
            'RH2': '2m Relative Humidity',
            'U10': '10m U-Wind',
            'V10': '10m V-Wind',
            'PSFC': 'Surface Pressure'
        }

        # Extract actual pressure levels from WRF data
        # This will replace the hardcoded values with actual pressure at interpolated levels
        self.pressure_levels = self._extract_pressure_levels_from_wrf()

        logger.info(f"Initialized evaluator with {len(self.models)} models")
        logger.info(f"  U-Net models: {sum(1 for t in self.model_types if t == 'unet')}")
        logger.info(f"  RF models: {sum(1 for t in self.model_types if t == 'rf')}")
        logger.info(f"Output variables: {self.var_names}")
        logger.info(f"Vertical levels: {self.levels}")
        if self.training_grid_shape:
            logger.info(f"Training grid shape: {self.training_grid_shape[0]} × {self.training_grid_shape[1]}")


    def load_all_models(self):
        """Load all model checkpoints (U-Net and/or RF models)"""

        # Track where we are in the model lists
        # Interpolation baseline is already at index 0 if present
        rf_start_idx = 1 if self.use_interpolation_baseline else 0
        unet_start_idx = rf_start_idx + len(self.rf_paths)

        # Load RF models first (they come after interpolation)
        for idx, checkpoint_path in enumerate(self.rf_paths):
            logger.info(f"\nLoading RF model {idx+1}/{len(self.rf_paths)}: {checkpoint_path}")

            with open(checkpoint_path, 'rb') as f:
                rf_model = pickle.load(f)

            # Silence verbose output from sklearn RF predictions
            # Set verbose=0 for all estimators in the MultiOutputRegressor
            if hasattr(rf_model, 'estimators_'):
                for estimator in rf_model.estimators_:
                    if hasattr(estimator, 'verbose'):
                        estimator.verbose = 0

            self.models.append(rf_model)
            logger.info(f"Loaded RF model from {checkpoint_path}")

        # Load CorrDiff model (if provided) — before UNet models to match plot order
        if self.corrdiff_reg_path is not None:
            import sys as _sys
            _corrdiff_dir = str(Path(__file__).parent / 'corrdiff_comparison')
            if _corrdiff_dir not in _sys.path:
                _sys.path.insert(0, _corrdiff_dir)
            from inference import CorrDiffFullWrapper, CorrDiffRegressionWrapper

            if self.corrdiff_diff_path is not None:
                corrdiff_model = CorrDiffFullWrapper(
                    str(self.corrdiff_reg_path), str(self.corrdiff_diff_path),
                    self.device)
                logger.info(f"Loaded CorrDiff (regression + diffusion): reg={self.corrdiff_reg_path}, diff={self.corrdiff_diff_path}")
            else:
                corrdiff_model = CorrDiffRegressionWrapper(
                    str(self.corrdiff_reg_path), self.device)
                logger.info(f"Loaded CorrDiff (regression only): {self.corrdiff_reg_path}")

            self.models.append(corrdiff_model)

        # Load U-Net models last (they come after CorrDiff)
        for idx, checkpoint_path in enumerate(self.unet_paths):
            logger.info(f"\nLoading U-Net model {idx+1}/{len(self.unet_paths)}: {checkpoint_path}")

            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

            if 'config' not in checkpoint:
                raise ValueError(f"Checkpoint {checkpoint_path} does not contain config!")

            config = checkpoint['config']
            # The structural prior uses the statistics of the evaluated dataset
            config.setdefault('model', {})['residual_norm_json'] = str(self.data_path / 'inference_info' / 'normalization_params.json')
            self.configs.append(config)

            # Create model
            from model import create_adaptive_model
            model = create_adaptive_model(config, None)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            model = model.to(self.device)
            model.eval()

            self.models.append(model)
            logger.info(f"Loaded U-Net from epoch {checkpoint.get('epoch', 'unknown')}")

        # Rebuild config list to match model order exactly
        # At this point:
        # - self.models contains: [None (if interpolation), RF models..., CorrDiff (if any), UNet models...]
        # - self.configs contains: [UNet configs only]
        # We need to build a new config list that matches self.models order

        if self.rf_paths or self.use_interpolation_baseline or self.corrdiff_reg_path is not None:
            if not self.configs:
                if self.corrdiff_reg_path is not None and not self.rf_paths and not self.use_interpolation_baseline:
                    # CorrDiff-only run: load default config from config.yaml
                    self.configs.append(self._load_default_config())
                else:
                    raise ValueError("RF/interpolation models require at least one U-Net model config for data loading parameters. "
                                   "Please provide at least one U-Net model or implement separate config loading.")

            logger.info("\nRebuilding config list to match model order...")

            # Build mapping: UNet config -> expected features
            unet_configs_by_features = {}
            unet_start_idx = (1 if self.use_interpolation_baseline else 0) + len(self.rf_paths)

            for config_idx, unet_config in enumerate(self.configs):
                unet_model_idx = unet_start_idx + config_idx
                if unet_model_idx < len(self.models):
                    unet_model = self.models[unet_model_idx]
                    if hasattr(unet_model, 'base_channels'):
                        channels = unet_model.base_channels
                        unet_configs_by_features[channels] = unet_config
                        logger.info(f"UNet config {config_idx} maps to {channels} input channels")

            # Build new config list matching model order
            new_configs = []

            for model_idx, (model, model_type) in enumerate(zip(self.models, self.model_types)):
                if model_type == 'interpolation':
                    # Interpolation can use any config (doesn't matter)
                    new_configs.append(self.configs[0])
                    logger.info(f"Model {model_idx} (Quadratic_Intr): using first available config")

                elif model_type == 'rf':
                    # RF model - find config with matching features
                    if hasattr(model, 'estimators_') and model.estimators_:
                        expected_features = model.estimators_[0].n_features_in_

                        if expected_features in unet_configs_by_features:
                            matched_config = unet_configs_by_features[expected_features]
                            new_configs.append(matched_config)
                            logger.info(f"Model {model_idx} (RF): matched config with {expected_features} features")
                        else:
                            # Fallback: count channels in configs
                            matched_config = None
                            for unet_config in self.configs:
                                levels = unet_config.get('data', {}).get('levels', 10)
                                input_vars = unet_config.get('data', {}).get('variables', {}).get('input', [])
                                total_channels = sum(levels if var.get('is_3d', False) else 1 for var in input_vars)

                                if total_channels == expected_features:
                                    matched_config = unet_config
                                    logger.info(f"Model {model_idx} (RF): matched config by counting {total_channels} channels")
                                    break

                            if matched_config is None:
                                logger.error(f"Model {model_idx} (RF): expects {expected_features} features but no matching config found!")
                                matched_config = self.configs[0]

                            new_configs.append(matched_config)
                    else:
                        logger.warning(f"Model {model_idx} (RF): cannot determine features, using first config")
                        new_configs.append(self.configs[0])

                elif model_type == 'unet':
                    # UNet model - configs are already in order, just use next one
                    unet_idx = sum(1 for i in range(model_idx) if self.model_types[i] == 'unet')
                    new_configs.append(self.configs[unet_idx])
                    logger.info(f"Model {model_idx} (UNet): using config {unet_idx}")

                elif model_type == 'corrdiff':
                    # CorrDiff has no stored config; borrow the first available UNet config
                    # (used only for data loading parameters, not for the model architecture)
                    fallback = self.configs[0] if self.configs else self._load_default_config()
                    new_configs.append(fallback)
                    logger.info(f"Model {model_idx} (CorrDiff): using borrowed config for data loading")

            # Replace old config list with properly ordered one
            self.configs = new_configs
            logger.info(f"Config list rebuilt: {len(self.configs)} configs for {len(self.models)} models")

    def _load_default_config(self):
        """Load default config from config.yaml for interpolation baseline"""
        import yaml
        config_path = Path('config.yaml')
        if not config_path.exists():
            raise ValueError("config.yaml not found. Needed for interpolation baseline.")

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        logger.info("Loaded default config from config.yaml for interpolation baseline")
        return config

    def _load_normalization_params(self):
        """Load normalization parameters for denormalization"""
        norm_paths = [
            self.data_path / 'inference_info' / 'normalization_params.json',
            self.data_path / 'normalization_params.json',
            self.data_path / 'training_preprocessed' / 'metadata.json'
        ]

        self.norm_params = None
        for norm_path in norm_paths:
            if norm_path.exists():
                try:
                    with open(norm_path, 'r') as f:
                        data = json.load(f)

                    if 'normalization_params' in data:
                        self.norm_params = data['normalization_params']
                    elif 'normalization_parameters' in data:
                        self.norm_params = data['normalization_parameters']
                    else:
                        self.norm_params = data

                    logger.info(f"Loaded normalization parameters from {norm_path}")
                    break
                except Exception as e:
                    logger.warning(f"Could not load {norm_path}: {e}")

        if self.norm_params is None:
            logger.warning("No normalization parameters found - results will be in normalized units")

    def _detect_training_grid_shape(self):
        """Detect grid shape from training data"""
        try:
            training_shape = detect_grid_shape(self.data_path, 'training')
            self.training_grid_shape = training_shape
            logger.info(f"Detected training grid shape: {training_shape[0]} × {training_shape[1]}")
        except Exception as e:
            logger.warning(f"Could not detect training grid shape: {e}")
            logger.warning("Adaptive spatial transformation will be disabled")
            self.training_grid_shape = None

    def _fit_statistical_downscaling(self):
        """
        Fit quadratic polynomial regression from input variables to output variables
        using training data. This creates a statistical downscaling baseline.
        """
        logger.info("Fitting quadratic statistical downscaling model for all variables from training data...")

        try:
            # Load a sample of training data
            training_dir = self.data_path / 'training_preprocessed'
            if not training_dir.exists():
                logger.warning(f"Training directory {training_dir} not found. Will use direct copy for interpolation.")
                return

            # Load sample files (use first 100 samples to save time)
            sample_files = sorted(training_dir.glob('sample_*.npz'))[:100]

            if not sample_files:
                logger.warning("No training files found. Will use direct copy for interpolation.")
                return

            # Define input and output variable mapping
            # Input: U(10), V(10), T(10), RH(10), P(10), PSFC(1) = 51 channels (or +2 for static)
            # Output: T(10), U(10), V(10), RH(10), T2(1), TSK(1) = 42 channels

            input_var_mapping = {
                'U': 0,  # Start index
                'V': self.levels,
                'T': self.levels * 2,
                'RH': self.levels * 3,
                'P': self.levels * 4,
                'PSFC': self.levels * 5,
            }

            # Collect samples for each output variable
            # We'll fit: output_var = f(corresponding_input_var)
            # For 3D vars: fit each level separately
            # For T2/TSK: use lowest level T as predictor

            samples_dict = {}  # {output_var_name: {'input': [], 'output': []}}

            logger.info(f"Sampling from {len(sample_files)} training files...")
            for sample_file in sample_files:
                try:
                    # Load npz file with 'input' and 'output' keys
                    with np.load(sample_file) as data:
                        if 'input' not in data or 'output' not in data:
                            logger.warning(f"Skipping {sample_file.name}: missing input/output keys")
                            continue

                        inputs = data['input']  # (C, H, W) or (B, C, H, W)
                        targets = data['output']  # (C, H, W) or (B, C, H, W)

                        # Add batch dimension if needed
                        if inputs.ndim == 3:
                            inputs = inputs[np.newaxis, ...]  # (1, C, H, W)
                        if targets.ndim == 3:
                            targets = targets[np.newaxis, ...]  # (1, C, H, W)

                        # Process each output variable
                        out_idx = 0
                        for var in self.output_vars:
                            var_name = var['name']
                            is_3d = var.get('is_3d', False)
                            num_channels = self.levels if is_3d else 1

                            if var_name not in samples_dict:
                                samples_dict[var_name] = {'input': [], 'output': []}

                            if var_name in input_var_mapping:
                                # 3D variable: use corresponding input channels
                                in_idx = input_var_mapping[var_name]
                                input_data = inputs[:, in_idx:in_idx+num_channels, :, :]
                                output_data = targets[:, out_idx:out_idx+num_channels, :, :]
                            elif var_name in ['T2', 'TSK']:
                                # Use lowest level T as predictor
                                t_idx = input_var_mapping['T']
                                input_data = inputs[:, t_idx:t_idx+1, :, :]  # Level 0 only
                                output_data = targets[:, out_idx:out_idx+1, :, :]
                            else:
                                out_idx += num_channels
                                continue

                            # Flatten and append
                            samples_dict[var_name]['input'].append(input_data.flatten())
                            samples_dict[var_name]['output'].append(output_data.flatten())

                            out_idx += num_channels

                except Exception as e:
                    logger.warning(f"Error loading {sample_file.name}: {e}")
                    continue

            if not samples_dict:
                logger.warning("No valid training samples found. Will use direct copy for interpolation.")
                return

            # Fit quadratic polynomials for each variable
            self.poly_stats = {}
            degree = 2  # Fixed quadratic

            for var_name, data in samples_dict.items():
                if not data['input']:
                    continue

                # Concatenate all samples
                input_all = np.concatenate(data['input'])
                output_all = np.concatenate(data['output'])

                # Subsample for faster fitting (use 1M random samples if more available)
                max_samples = 1_000_000
                if len(input_all) > max_samples:
                    indices = np.random.choice(len(input_all), max_samples, replace=False)
                    input_all = input_all[indices]
                    output_all = output_all[indices]

                # Fit quadratic polynomial
                coeffs = np.polyfit(input_all, output_all, degree)
                pred = np.polyval(coeffs, input_all)
                r2 = 1 - np.sum((output_all - pred)**2) / np.sum((output_all - np.mean(output_all))**2)

                self.poly_stats[var_name] = {
                    'coeffs': coeffs.tolist(),
                    'r2': float(r2)
                }

                logger.info(f"{var_name}: y = {coeffs[0]:.4e}*x² + {coeffs[1]:.4e}*x + {coeffs[2]:.4e} (R² = {r2:.4f})")

            logger.info(f"Fitted quadratic models for {len(self.poly_stats)} variables from training data")

        except Exception as e:
            logger.error(f"Error fitting statistical downscaling model: {e}")
            logger.warning("Will use direct copy for interpolation")
            import traceback
            traceback.print_exc()

    def _extract_pressure_levels_from_wrf(self):
        """
        Extract actual pressure levels from WRF output data

        This reads a sample WRF file and computes the average pressure at each
        of the interpolated vertical levels used in the model.

        Returns:
            numpy.ndarray: Pressure levels in hPa (from surface to top)
        """
        try:
            import xarray as xr
            from scipy.interpolate import interp1d

            # Get training split configuration
            config_path = Path('config.yaml')
            if not config_path.exists():
                logger.warning("config.yaml not found, using hardcoded pressure levels")
                return np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 100])

            import yaml
            with open(config_path) as f:
                config = yaml.safe_load(f)

            # Get training WRF output path
            training_wrf_path = config['data']['paths']['training'].get('wrf_output')
            if not training_wrf_path:
                logger.warning("No training WRF output path in config, using hardcoded pressure levels")
                return np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 100])

            # Find a sample WRF file
            wrf_path = Path(training_wrf_path)
            if not wrf_path.exists():
                logger.warning(f"WRF path {wrf_path} does not exist, using hardcoded pressure levels")
                return np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 100])

            wrf_files = sorted(wrf_path.glob('wrfout_d0*'))
            if not wrf_files:
                logger.warning(f"No WRF files found in {wrf_path}, using hardcoded pressure levels")
                return np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 100])

            # Use the first file as sample
            sample_file = wrf_files[0]
            logger.info(f"Extracting pressure levels from {sample_file}")

            # Open the WRF file
            with xr.open_dataset(sample_file) as ds:
                # Extract pressure: P (perturbation) + PB (base state)
                # This matches the preprocessing logic in preprocess.py line 478
                p_pert = ds['P'].values  # Perturbation pressure (Pa)
                p_base = ds['PB'].values  # Base state pressure (Pa)
                pressure_pa = p_pert + p_base  # Total pressure in Pa

                # Squeeze time dimension if present
                if pressure_pa.ndim == 4:  # (time, levels, y, x)
                    pressure_pa = pressure_pa[0]  # Take first timestep

                # Get native WRF levels
                native_levels = pressure_pa.shape[0]
                logger.info(f"Native WRF levels: {native_levels}")

                # Compute spatial average pressure at each level
                # This gives us the mean pressure profile
                pressure_profile = np.mean(pressure_pa, axis=(1, 2))  # Average over y, x

                # Convert to hPa
                pressure_profile_hpa = pressure_profile / 100.0

                logger.info(f"Native pressure range: {pressure_profile_hpa.min():.1f} - {pressure_profile_hpa.max():.1f} hPa")

                # Now interpolate to the configured number of output levels
                # This matches the preprocessing interpolation in preprocess.py lines 197-202
                output_levels = self.levels

                # Level coordinates for interpolation (same as preprocessing)
                native_level_coords = np.linspace(0, 1, native_levels)
                output_level_coords = np.linspace(0, 1, output_levels)

                # Interpolate pressure profile
                f = interp1d(native_level_coords, pressure_profile_hpa,
                           kind='linear', bounds_error=False, fill_value='extrapolate')
                interpolated_pressure = f(output_level_coords)

                # Sort in descending order (surface to top of atmosphere)
                interpolated_pressure = np.sort(interpolated_pressure)[::-1]

                logger.info(f"Extracted {output_levels} pressure levels from WRF data:")
                for i, p in enumerate(interpolated_pressure):
                    logger.info(f"  Level {i}: {p:.1f} hPa")

                return interpolated_pressure

        except Exception as e:
            logger.error(f"Error extracting pressure levels from WRF: {e}")
            logger.warning("Falling back to hardcoded pressure levels")
            import traceback
            traceback.print_exc()
            return np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 100])

    def _get_spatial_transform(self, split_name: str) -> Optional[AdaptiveSpatialTransform]:
        """
        Get or create adaptive spatial transform for a split

        Args:
            split_name: Name of the split (e.g., 'test_typical', 'calgary')

        Returns:
            AdaptiveSpatialTransform or None if not needed/possible
        """
        # Check if already created
        if split_name in self.spatial_transforms:
            return self.spatial_transforms[split_name]

        # Check if we have training grid shape
        if self.training_grid_shape is None:
            logger.warning(f"No training grid shape available - cannot create adaptive transform for {split_name}")
            return None

        # Detect inference grid shape
        try:
            inference_shape = detect_grid_shape(self.data_path, split_name)
        except Exception as e:
            logger.warning(f"Could not detect grid shape for {split_name}: {e}")
            return None

        # Create transform
        transform = AdaptiveSpatialTransform(
            training_shape=self.training_grid_shape,
            inference_shape=inference_shape,
            safety_crop=20,
            tile_overlap=128
        )

        # Cache it
        self.spatial_transforms[split_name] = transform

        return transform

    def denormalize(self, data, var_name):
        """Denormalize data using stored parameters"""
        if self.norm_params is None:
            return data

        if 'output' in self.norm_params and var_name in self.norm_params['output']:
            params = self.norm_params['output'][var_name]
        elif var_name in self.norm_params:
            params = self.norm_params[var_name]
        else:
            return data

        method = params.get('method', 'standard')

        if method in ['standard', 'standardize']:
            mean = params.get('mean', 0)
            std = params.get('std', 1)
            return data * std + mean
        elif method in ['minmax', 'normalize']:
            min_val = params.get('min', 0)
            max_val = params.get('max', 1)
            return data * (max_val - min_val) + min_val
        else:
            return data

    def _denormalize_input(self, data, var_name):
        """
        Denormalize input data.
        Lookup order: norm_params['input'][var] → norm_params['output'][var] → norm_params[var]
        Input variables (T, U, V, RH, …) often share the same normalization as output variables,
        so falling through to the output params gives correct physical units.
        """
        if self.norm_params is None:
            return data

        params = None
        if 'input' in self.norm_params and var_name in self.norm_params['input']:
            params = self.norm_params['input'][var_name]
        elif 'output' in self.norm_params and var_name in self.norm_params['output']:
            params = self.norm_params['output'][var_name]
        elif var_name in self.norm_params:
            params = self.norm_params[var_name]

        if params is None:
            return data

        method = params.get('method', 'standard')
        if method in ['standard', 'standardize']:
            return data * params.get('std', 1) + params.get('mean', 0)
        elif method in ['minmax', 'normalize']:
            return data * (params.get('max', 1) - params.get('min', 0)) + params.get('min', 0)
        return data

    def _build_input_var_mapping(self):
        """
        Build a mapping from output variable name to its corresponding input channel info.
        Returns dict: {out_var_name: {'start_idx': int, 'is_3d': bool, 'use_level': int or None}}
        use_level=None means use self.selected_level_idx for 3D vars.

        The input channels follow the standard NARR/met_em ordering:
          U(levels), V(levels), T(levels), RH(levels), P(levels), PSFC(1), [static...]
        This fallback is used when the config does not explicitly list input variables.
        """
        # The checkpoint config stores input variables with auto-generated names
        # (e.g. 'auto_var3d_0') that cannot be matched to physical names.
        # Always use the known NARR/met_em channel ordering instead, which matches
        # the preprocessing pipeline and _fit_statistical_downscaling():
        #   U(levels), V(levels), T(levels), RH(levels), P(levels), PSFC(1), [static…]
        input_idx = {
            'U':    (0,                  True),
            'V':    (self.levels,         True),
            'T':    (self.levels * 2,     True),
            'RH':   (self.levels * 3,     True),
            'P':    (self.levels * 4,     True),
            'PSFC': (self.levels * 5,     False),
        }

        # Mappings for output variables that don't have a 1-to-1 input counterpart
        fallbacks = {
            'T2':  'T',
            'TSK': 'T',
            'Q2':  'Q',
            'RH2': 'RH',
            'U10': 'U',
            'V10': 'V',
        }

        mapping = {}
        for var in self.output_vars:
            out_name = var['name']
            if out_name in input_idx:
                start, is_3d = input_idx[out_name]
                mapping[out_name] = {'start_idx': start, 'is_3d': is_3d,
                                     'use_level': None, 'input_var': out_name}
            else:
                fb = fallbacks.get(out_name)
                if fb and fb in input_idx:
                    start, _ = input_idx[fb]
                    mapping[out_name] = {'start_idx': start, 'is_3d': True,
                                         'use_level': 0, 'input_var': fb}

        logger.info(f"  _build_input_var_mapping: mapped {list(mapping.keys())} "
                    f"(levels={self.levels})")
        return mapping

    def _ensure_config_structure(self, config):
        """Ensure config has the structure expected by WRFDataset"""
        # Create a copy to avoid modifying the original
        validated_config = config.copy()

        # Ensure 'model' key exists
        if 'model' not in validated_config:
            validated_config['model'] = {}

        # Ensure 'data' key exists
        if 'data' not in validated_config:
            validated_config['data'] = {}

        # Set default values if not present
        if 'use_static_features' not in validated_config['model']:
            validated_config['model']['use_static_features'] = True

        if 'levels' not in validated_config['data']:
            validated_config['data']['levels'] = self.levels

        # Ensure variables info is present
        if 'variables' not in validated_config['data']:
            validated_config['data']['variables'] = {
                'output': self.output_vars
            }

        return validated_config

    def load_test_data(self, split_name='test_typical', config=None):
        """Load test data with specified config"""
        from data_loader import WRFDataset

        # Use provided config or default to base config
        if config is None:
            config = self.base_config

        # Ensure config has required structure for WRFDataset
        config = self._ensure_config_structure(config)

        # Check if the split exists
        split_path = self.data_path / f"{split_name}_preprocessed"
        if not split_path.exists():
            raise ValueError(f"Split {split_name} not found at {split_path}")

        # WRFDataset expects the parent directory and will add {split}_preprocessed
        dataset = WRFDataset(
            str(self.data_path),
            config=config,
            split=split_name
        )

        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0
        )

        logger.info(f"Loaded {len(dataset)} samples from {split_name}")
        return dataloader

    def _get_title_suffix(self):
        """Get title suffix based on sample selection mode"""
        if self.sample_selection_mode == 'mean':
            return f"Level {self.selected_level_idx}, Mean across samples"
        else:
            return f"Level {self.selected_level_idx}, Sample {self.selected_sample_idx}"

    def _save_dpi(self, fig):
        """Return a DPI that keeps the figure within PNG pixel limits (~178 Mpx)."""
        w_in, h_in = fig.get_size_inches()
        for dpi in (300, 200, 150, 100):
            if w_in * dpi * h_in * dpi < 170_000_000:
                return dpi
        return 100

    def select_best_level_and_sample(self, split_name='test_typical', max_samples=10):
        """
        Select the level and sample with lowest RMSE for the last model

        Args:
            split_name: Which split to use for selection
            max_samples: Number of samples to use for evaluation

        Returns:
            best_level_idx: Index of the level with lowest RMSE
            best_sample_idx: Index of the sample with lowest RMSE (or None for mean mode)
        """
        logger.info(f"\n{'='*80}")
        logger.info("LEVEL AND SAMPLE SELECTION - Analyzing last model")
        logger.info(f"Sample selection mode: {self.sample_selection_mode}")
        logger.info(f"{'='*80}")

        # Use the last model's config for data loading
        last_model_config = self.configs[-1]
        last_model_type = self.model_types[-1]

        dataloader = self.load_test_data(split_name, config=last_model_config)
        last_model = self.models[-1]

        # Get adaptive spatial transform for this split
        spatial_transform = self._get_spatial_transform(split_name)

        # Compute RMSE for each level
        level_rmse = {level: [] for level in range(self.levels)}

        if self.sample_selection_mode == 'best_mae':
            # Track MAE per sample for all variables
            sample_mae_all = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Level/sample selection")):
                if batch_idx >= max_samples:
                    break

                # Unpack tuple (input, output)
                inputs, targets = batch
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # Get predictions based on model type with adaptive spatial handling
                if last_model_type == 'unet':
                    if spatial_transform is not None:
                        predictions = spatial_transform.process_with_model(inputs, last_model)
                        # Apply same spatial transformation to targets
                        targets = spatial_transform.transform_target(targets)
                    else:
                        predictions = last_model(inputs)
                elif last_model_type == 'rf':
                    predictions = self._predict_with_rf_model(last_model, inputs, spatial_transform)
                    # Apply spatial transformation to targets if needed
                    if spatial_transform is not None:
                        targets = spatial_transform.transform_target(targets)
                else:
                    raise ValueError(f"Unknown model type: {last_model_type}")

                # Convert to numpy
                pred_np = predictions.cpu().numpy()
                target_np = targets.cpu().numpy()

                # Calculate MAE for all variables if in best_mae mode
                if self.sample_selection_mode == 'best_mae':
                    # Calculate MAE across all channels and spatial dimensions
                    mae_all = np.mean(np.abs(pred_np - target_np))
                    sample_mae_all.append((batch_idx, mae_all))

                # Calculate RMSE for each level
                channel_idx = 0
                for var in self.output_vars:
                    is_3d = var.get('is_3d', False)
                    num_channels = self.levels if is_3d else 1

                    if is_3d:
                        for level in range(self.levels):
                            pred_level = pred_np[:, channel_idx + level, :, :]
                            target_level = target_np[:, channel_idx + level, :, :]
                            rmse = np.sqrt(np.mean((pred_level - target_level)**2))
                            level_rmse[level].append(rmse)

                    channel_idx += num_channels

        # Average RMSE across all variables and samples for each level
        avg_rmse_per_level = {level: np.mean(rmses) for level, rmses in level_rmse.items()}

        # Find best level
        best_level = min(avg_rmse_per_level, key=avg_rmse_per_level.get)

        logger.info(f"\nLevel RMSE Analysis (top 10 best levels):")
        sorted_levels = sorted(avg_rmse_per_level.items(), key=lambda x: x[1])
        for level, rmse in sorted_levels[:10]:
            marker = " <-- SELECTED" if level == best_level else ""
            logger.info(f"  Level {level:2d}: RMSE = {rmse:.6f}{marker}")

        # Select sample based on mode
        if self.sample_selection_mode == 'best_mae':
            best_sample_idx, best_sample_mae = min(sample_mae_all, key=lambda x: x[1])

            logger.info(f"\nSample MAE Analysis for all variables (top 10 best samples):")
            sorted_samples = sorted(sample_mae_all, key=lambda x: x[1])
            for idx, (sample_idx, mae) in enumerate(sorted_samples[:10]):
                marker = " <-- SELECTED" if sample_idx == best_sample_idx else ""
                logger.info(f"  Sample {sample_idx:2d}: MAE (all variables) = {mae:.6f}{marker}")

            logger.info(f"\nSelected Level: {best_level} (RMSE: {avg_rmse_per_level[best_level]:.6f})")
            logger.info(f"Selected Sample: {best_sample_idx} (MAE: {best_sample_mae:.6f})")

            return best_level, best_sample_idx
        else:  # mean mode
            logger.info(f"\nSelected Level: {best_level} (RMSE: {avg_rmse_per_level[best_level]:.6f})")
            logger.info(f"Sample mode: MEAN across all timesteps")

            return best_level, None

    def evaluate_all_models(self, split_name='test_typical', max_samples=10):
        """
        Evaluate all models (U-Net and/or RF) and return predictions

        Args:
            split_name: Which split to evaluate
            max_samples: Number of samples to evaluate

        Returns:
            results: Dictionary containing predictions, targets, and metrics for all models
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"EVALUATING ALL MODELS on {split_name}")
        if self.sample_selection_mode == 'best_mae':
            logger.info(f"Using selected sample: {self.selected_sample_idx}")
        else:
            logger.info(f"Using mean across {max_samples} samples")
        logger.info(f"{'='*80}")

        # Storage for predictions and targets
        if self.sample_selection_mode == 'mean':
            # Use incremental averaging to save memory
            all_predictions = {name: None for name in self.model_names}
            all_targets = None
            all_inputs = None
            sample_counts = {name: 0 for name in self.model_names}
            target_count = 0
        else:
            all_predictions = {name: None for name in self.model_names}
            all_targets = None
            all_inputs = None

        # Storage for LU_INDEX (static, doesn't need averaging)
        lu_index_data = None

        # Get adaptive spatial transform for this split
        spatial_transform = self._get_spatial_transform(split_name)

        # Determine actual sample index to use for this split
        # (in case selected_sample_idx is larger than available samples)
        if self.sample_selection_mode == 'best_mae' and self.selected_sample_idx is not None:
            split_path = self.data_path / f"{split_name}_preprocessed"
            sample_files = list(split_path.glob('sample_*.npz'))
            num_samples_in_split = len(sample_files)

            if self.selected_sample_idx >= num_samples_in_split:
                actual_sample_idx = min(self.selected_sample_idx, num_samples_in_split - 1)
                logger.warning(f"Selected sample index {self.selected_sample_idx} exceeds available samples ({num_samples_in_split}) in {split_name}")
                logger.warning(f"Using sample index {actual_sample_idx} instead")
            else:
                actual_sample_idx = self.selected_sample_idx
        else:
            actual_sample_idx = self.selected_sample_idx

        # Build evaluation order: evaluate CorrDiff last so that if its diffusion
        # sampler triggers a CUDA error the other models are already done.
        # The plot order (self.model_names) is unchanged.
        eval_indices = list(range(len(self.models)))
        corrdiff_indices = [i for i in eval_indices if self.model_types[i] == 'corrdiff']
        non_corrdiff_indices = [i for i in eval_indices if self.model_types[i] != 'corrdiff']
        eval_order = non_corrdiff_indices + corrdiff_indices

        # Evaluate each model
        for model_idx in eval_order:
            model = self.models[model_idx]
            model_name = self.model_names[model_idx]
            model_type = self.model_types[model_idx]
            config = self.configs[model_idx]

            logger.info(f"\nEvaluating model {model_idx+1}/{len(self.models)}: {model_name} (type: {model_type})")

            # Log config details for debugging
            use_static = config.get('data', {}).get('use_static_features', False)
            logger.info(f"  Config: use_static_features={use_static}")

            data_config = config
            if model_type == 'corrdiff':
                # CorrDiff needs all 53 input channels (including static LU_INDEX, HGT_M)
                # because INPUT_SURFACE_INDICES references channels 51 and 52.
                import copy
                data_config = copy.deepcopy(config)
                data_config.setdefault('model', {})['use_static_features'] = True
                data_config.setdefault('data', {})['use_static_features'] = True
            dataloader = self.load_test_data(split_name, config=data_config)

            with torch.no_grad():
                for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Evaluating {model_name}")):
                    if self.sample_selection_mode == 'mean':
                        if batch_idx >= max_samples:
                            break

                        try:
                            inputs, targets = batch
                            inputs = inputs.to(self.device)
                            targets = targets.to(self.device)

                            # Get predictions based on model type with adaptive spatial handling
                            if model_type == 'unet':
                                if spatial_transform is not None:
                                    predictions = spatial_transform.process_with_model(inputs, model)
                                else:
                                    predictions = model(inputs)
                            elif model_type == 'rf':
                                predictions = self._predict_with_rf_model(model, inputs, spatial_transform)
                            elif model_type == 'interpolation':
                                predictions = self._predict_with_interpolation(inputs, spatial_transform)
                            elif model_type == 'corrdiff':
                                predictions = self._predict_with_corrdiff(model, inputs)

                            # Transform targets to match prediction shape (only need to do this once)
                            if model_idx == 0:
                                if spatial_transform is not None:
                                    transformed_targets = spatial_transform.transform_target(targets)
                                else:
                                    transformed_targets = targets

                                # Incremental averaging for targets
                                target_array = transformed_targets.cpu().numpy()
                                if all_targets is None:
                                    all_targets = target_array.copy()
                                    target_count = 1
                                else:
                                    # Validate dimensions
                                    if target_array.shape != all_targets.shape:
                                        logger.warning(f"Skipping sample {batch_idx}: dimension mismatch (expected {all_targets.shape}, got {target_array.shape})")
                                        continue
                                    # Update running average: new_mean = old_mean + (new_value - old_mean) / count
                                    target_count += 1
                                    all_targets += (target_array - all_targets) / target_count

                                # Load input data and LU_INDEX directly from npz (most reliable;
                                # bypasses any static-feature stripping done by the dataloader)
                                if lu_index_data is None or all_inputs is None:
                                    try:
                                        split_path = self.data_path / f"{split_name}_preprocessed"
                                        sample_files = sorted(split_path.glob('sample_*.npz'))
                                        if batch_idx < len(sample_files):
                                            with np.load(sample_files[batch_idx]) as data:
                                                raw_input = data['input']  # Shape: (C, H, W)
                                                if lu_index_data is None and raw_input.shape[0] > 51:
                                                    lu_index_data = raw_input[51, :, :]
                                                if all_inputs is None:
                                                    # Add batch dim: (1, C, H, W)
                                                    all_inputs = raw_input[np.newaxis, ...]
                                    except Exception as e:
                                        logger.warning(f"Could not load input/LU_INDEX from npz: {e}")

                            # Incremental averaging for predictions
                            pred_array = predictions.cpu().numpy()
                            if all_predictions[model_name] is None:
                                all_predictions[model_name] = pred_array.copy()
                                sample_counts[model_name] = 1
                            else:
                                # Validate dimensions
                                if pred_array.shape != all_predictions[model_name].shape:
                                    logger.warning(f"Skipping sample {batch_idx} for {model_name}: dimension mismatch (expected {all_predictions[model_name].shape}, got {pred_array.shape})")
                                    continue
                                # Update running average
                                sample_counts[model_name] += 1
                                all_predictions[model_name] += (pred_array - all_predictions[model_name]) / sample_counts[model_name]

                        except Exception as e:
                            logger.warning(f"Error processing sample {batch_idx} for model {model_name}: {e}. Skipping.")
                            import traceback
                            traceback.print_exc()
                            # If CUDA is in a bad state, stop this model immediately
                            # to avoid corrupting subsequent models
                            if 'CUDA' in str(e) or 'device-side assert' in str(e):
                                logger.error(f"CUDA error detected for {model_name} — aborting this model's evaluation.")
                                try:
                                    torch.cuda.synchronize()
                                except RuntimeError:
                                    pass
                                torch.cuda.empty_cache()
                                break
                            continue

                    else:
                        # Only process the selected sample
                        if batch_idx == actual_sample_idx:
                            inputs, targets = batch
                            inputs = inputs.to(self.device)
                            targets = targets.to(self.device)

                            # Get predictions based on model type with adaptive spatial handling
                            if model_type == 'unet':
                                if spatial_transform is not None:
                                    predictions = spatial_transform.process_with_model(inputs, model)
                                else:
                                    predictions = model(inputs)
                            elif model_type == 'rf':
                                predictions = self._predict_with_rf_model(model, inputs, spatial_transform)
                            elif model_type == 'interpolation':
                                predictions = self._predict_with_interpolation(inputs, spatial_transform)
                            elif model_type == 'corrdiff':
                                predictions = self._predict_with_corrdiff(model, inputs)

                            # Transform targets to match prediction shape (only need to do this once)
                            if model_idx == 0:
                                if spatial_transform is not None:
                                    transformed_targets = spatial_transform.transform_target(targets)
                                else:
                                    transformed_targets = targets
                                all_targets = transformed_targets.cpu().numpy()

                                # Load input data and LU_INDEX directly from npz (most reliable;
                                # bypasses any static-feature stripping done by the dataloader)
                                try:
                                    split_path = self.data_path / f"{split_name}_preprocessed"
                                    sample_files = sorted(split_path.glob('sample_*.npz'))
                                    if actual_sample_idx < len(sample_files):
                                        with np.load(sample_files[actual_sample_idx]) as data:
                                            raw_input = data['input']  # Shape: (C, H, W)
                                            # Add batch dim: (1, C, H, W)
                                            all_inputs = raw_input[np.newaxis, ...]
                                            if raw_input.shape[0] > 51:
                                                lu_index_data = raw_input[51, :, :]
                                except Exception as e:
                                    logger.warning(f"Could not load input from npz: {e}")
                                    all_inputs = inputs.cpu().numpy()  # fallback

                            all_predictions[model_name] = predictions.cpu().numpy()
                            break

                        if batch_idx > actual_sample_idx:
                            break

            # Synchronize and free GPU memory between models to prevent
            # stale CUDA errors from poisoning the next model's evaluation
            if self.device.type == 'cuda':
                try:
                    torch.cuda.synchronize()
                except RuntimeError as e:
                    logger.error(f"CUDA sync error after {model_name}: {e}")
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass

        # Report averaging results if in mean mode
        if self.sample_selection_mode == 'mean':
            # With incremental averaging, all_predictions and all_targets are already averaged
            # They already have batch dimension (1, C, H, W) so no need to expand
            # Log the sample counts
            logger.info(f"Completed incremental averaging:")
            logger.info(f"  Targets: {target_count} samples averaged")
            for model_name in self.model_names:
                logger.info(f"  {model_name}: {sample_counts[model_name]} samples averaged")

        # Check which models have valid predictions and warn about failures
        failed_models = [name for name, pred in all_predictions.items() if pred is None]
        if failed_models:
            logger.warning(f"The following models failed to generate predictions for {split_name} and will be excluded from this split: {failed_models}")

        # Filter predictions dict to only valid predictions
        all_predictions = {name: pred for name, pred in all_predictions.items() if pred is not None}

        if not all_predictions:
            raise ValueError(f"No valid predictions were generated for any model in {split_name}")

        # Save original model_names and temporarily replace with valid ones for this split
        original_model_names = self.model_names
        self.model_names = [name for name in original_model_names if name in all_predictions]

        try:
            # Calculate metrics
            metrics = self.calculate_metrics(all_predictions, all_targets)

            # Log metrics
            logger.info(f"\n{'='*80}")
            logger.info("EVALUATION METRICS")
            logger.info(f"{'='*80}")

            for model_name in self.model_names:
                logger.info(f"\n{model_name}:")
                for var_name in self.var_names:
                    if var_name in metrics[model_name]:
                        m = metrics[model_name][var_name]
                        logger.info(f"  {var_name}:")
                        logger.info(f"    RMSE: {m['rmse']:.6f}")
                        logger.info(f"    MAE:  {m['mae']:.6f}")
                        logger.info(f"    Corr: {m['correlation']:.6f}")

            return {
                'predictions': all_predictions,
                'targets': all_targets,
                'inputs': all_inputs,
                'metrics': metrics,
                'lu_index': lu_index_data
            }
        finally:
            # Restore original model_names so failed models in this split don't affect other splits
            self.model_names = original_model_names

    def evaluate_time_series(self, split_name='test_typical', max_samples=None):
        """
        Evaluate models over time series and extract spatial statistics for each timestep

        Args:
            split_name: Which split to evaluate
            max_samples: Maximum number of samples to process (None = all)

        Returns:
            Dictionary with time series data for all models and variables
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"TIME SERIES EVALUATION on {split_name}")
        logger.info(f"{'='*80}")

        # Get adaptive spatial transform for this split
        spatial_transform = self._get_spatial_transform(split_name)

        # Get sample files and extract timestamps
        split_path = self.data_path / f"{split_name}_preprocessed"
        sample_files = sorted(split_path.glob('sample_*.npz'))

        if max_samples:
            sample_files = sample_files[:max_samples]

        logger.info(f"Processing {len(sample_files)} timesteps")

        # Storage for time series (spatial mean/std for each variable at each timestep)
        # Note: timestamps will be added only for successfully processed samples
        time_series_data = {
            'timestamps': [],
            'ground_truth': {},
            'models': {name: {} for name in self.model_names}
        }

        # Initialize storage for each output variable
        for var in self.output_vars:
            var_name = var['name']
            time_series_data['ground_truth'][var_name] = {'mean': [], 'std': [], 'min': [], 'max': []}
            for model_name in self.model_names:
                time_series_data['models'][model_name][var_name] = {'mean': [], 'std': [], 'min': [], 'max': []}

        # Process each timestep
        for timestep_idx, sample_file in enumerate(tqdm(sample_files, desc="Processing time series")):
            try:
                # Extract timestamp from filename
                timestamp_str = sample_file.stem.replace('sample_', '')
                dt = pd.to_datetime(timestamp_str, format='%Y%m%d_%H%M%S')

                # Load sample data directly from file
                with np.load(sample_file) as data:
                    inputs_np = data['input']  # Shape: (C_in, H, W)
                    targets_np = data['output']  # Shape: (C_out, H, W)
                if any(c and c.get('data', {}).get('rh_at_air_temperature', False) for c in self.configs):
                    import humidity
                    targets_np = humidity.derive_target(humidity.load(self.data_path / 'inference_info'), inputs_np, targets_np)

                # Convert to torch tensors and add batch dimension
                inputs = torch.from_numpy(inputs_np).unsqueeze(0).float().to(self.device)  # (1, C_in, H, W)
                targets = torch.from_numpy(targets_np).unsqueeze(0).float().to(self.device)  # (1, C_out, H, W)

                # Transform targets if needed for spatial adaptation
                if spatial_transform is not None:
                    transformed_targets = spatial_transform.transform_target(targets)
                else:
                    transformed_targets = targets

                # Process ground truth statistics for each variable
                channel_idx = 0
                for var in self.output_vars:
                    var_name = var['name']
                    is_3d = var.get('is_3d', False)
                    num_channels = self.levels if is_3d else 1

                    # Extract all channels for this variable
                    var_data = transformed_targets[0, channel_idx:channel_idx + num_channels, :, :].cpu().numpy()

                    # Denormalize
                    var_data_denorm = self.denormalize(var_data, var_name)

                    # Compute spatial statistics (across all levels and spatial dimensions)
                    time_series_data['ground_truth'][var_name]['mean'].append(float(np.mean(var_data_denorm)))
                    time_series_data['ground_truth'][var_name]['std'].append(float(np.std(var_data_denorm)))
                    time_series_data['ground_truth'][var_name]['min'].append(float(np.min(var_data_denorm)))
                    time_series_data['ground_truth'][var_name]['max'].append(float(np.max(var_data_denorm)))

                    channel_idx += num_channels

                # Get predictions from each model
                for model_idx, (model, model_name, model_type, config) in enumerate(
                    zip(self.models, self.model_names, self.model_types, self.configs)):

                    with torch.no_grad():
                        # Prepare model-specific inputs (handle static feature exclusion)
                        use_static = config['model'].get('use_static_features', True)
                        model_inputs = inputs

                        if not use_static and inputs.shape[1] == 53:
                            # Model doesn't use static features, remove last 2 channels
                            model_inputs = inputs[:, :51, :, :]

                        # Get predictions based on model type
                        if model_type == 'unet':
                            if spatial_transform is not None:
                                predictions = spatial_transform.process_with_model(model_inputs, model)
                            else:
                                predictions = model(model_inputs)
                        elif model_type == 'rf':
                            predictions = self._predict_with_rf_model(model, model_inputs, spatial_transform)

                        # Process predictions for each variable
                        channel_idx = 0
                        for var in self.output_vars:
                            var_name = var['name']
                            is_3d = var.get('is_3d', False)
                            num_channels = self.levels if is_3d else 1

                            # Extract all channels for this variable
                            var_data = predictions[0, channel_idx:channel_idx + num_channels, :, :].cpu().numpy()

                            # Denormalize
                            var_data_denorm = self.denormalize(var_data, var_name)

                            # Compute spatial statistics
                            time_series_data['models'][model_name][var_name]['mean'].append(float(np.mean(var_data_denorm)))
                            time_series_data['models'][model_name][var_name]['std'].append(float(np.std(var_data_denorm)))
                            time_series_data['models'][model_name][var_name]['min'].append(float(np.min(var_data_denorm)))
                            time_series_data['models'][model_name][var_name]['max'].append(float(np.max(var_data_denorm)))

                            channel_idx += num_channels

                # If we made it here, all processing was successful, so add the timestamp
                time_series_data['timestamps'].append(dt)

            except Exception as e:
                logger.warning(f"Error processing timestep {timestep_idx} ({sample_file.name}): {e}. Skipping.")
                continue

        logger.info(f"Completed time series evaluation: {len(time_series_data['timestamps'])} timesteps processed")
        return time_series_data

    def _predict_with_rf_model(self, rf_model, inputs, spatial_transform=None):
        """
        Generate predictions using Random Forest model
        Automatically handles models trained with/without static features

        Args:
            rf_model: Random Forest model (sklearn MultiOutputRegressor)
            inputs: (B, C_in, H, W) low-resolution inputs
            spatial_transform: Optional AdaptiveSpatialTransform for handling different grid sizes

        Returns:
            (B, C_out, H, W) predictions as torch tensor
        """
        # Detect expected feature count from RF model
        expected_features = rf_model.estimators_[0].n_features_in_

        # Handle adaptive spatial transformation
        if spatial_transform is not None:
            # For RF, we need to process in tiles and aggregate
            # Use the spatial transform's tiling mechanism
            return spatial_transform.process_with_model(inputs, self._rf_predict_wrapper(rf_model, expected_features))
        else:
            # Direct prediction without spatial transformation
            B, C_in, H, W = inputs.shape

            # Remove static features if RF model doesn't expect them
            if expected_features < C_in:
                static_channels = C_in - expected_features
                logger.info(f"RF model expects {expected_features} features, removing last {static_channels} static channels from {C_in} input channels")
                inputs = inputs[:, :-static_channels, :, :]
                C_in = expected_features

            # Reshape from (B, C_in, H, W) to (B*H*W, C_in)
            inputs_np = inputs.cpu().numpy()
            inputs_reshaped = inputs_np.transpose(0, 2, 3, 1).reshape(-1, C_in)

            # Predict with RF (suppress verbose parallel output)
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                # Temporarily redirect stdout to suppress joblib parallel output
                import sys
                from io import StringIO
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                try:
                    predictions_reshaped = rf_model.predict(inputs_reshaped)
                finally:
                    sys.stdout = old_stdout

            # Get output channels (number of output features)
            C_out = predictions_reshaped.shape[1]

            # Reshape back to (B, C_out, H, W)
            predictions = predictions_reshaped.reshape(B, H, W, C_out).transpose(0, 3, 1, 2)

            return torch.from_numpy(predictions).float().to(self.device)

    def _rf_predict_wrapper(self, rf_model, expected_features):
        """
        Create a wrapper function for RF model that matches the interface expected by spatial transform
        Automatically handles models trained with/without static features

        Args:
            rf_model: Random Forest model
            expected_features: Number of features the RF model expects

        Returns:
            A callable that takes (B, C_in, H, W) tensor and returns (B, C_out, H, W) tensor
        """
        def predict_fn(inputs_tensor):
            B, C_in, H, W = inputs_tensor.shape

            # Remove static features if RF model doesn't expect them
            if expected_features < C_in:
                static_channels = C_in - expected_features
                inputs_tensor = inputs_tensor[:, :-static_channels, :, :]
                C_in = expected_features

            # Reshape from (B, C_in, H, W) to (B*H*W, C_in)
            inputs_np = inputs_tensor.cpu().numpy()
            inputs_reshaped = inputs_np.transpose(0, 2, 3, 1).reshape(-1, C_in)

            # Predict with RF (suppress verbose parallel output)
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                # Temporarily redirect stdout to suppress joblib parallel output
                import sys
                from io import StringIO
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                try:
                    predictions_reshaped = rf_model.predict(inputs_reshaped)
                finally:
                    sys.stdout = old_stdout

            # Get output channels
            C_out = predictions_reshaped.shape[1]

            # Reshape back to (B, C_out, H, W)
            predictions = predictions_reshaped.reshape(B, H, W, C_out).transpose(0, 3, 1, 2)

            return torch.from_numpy(predictions).float().to(inputs_tensor.device)

        return predict_fn

    def _predict_with_interpolation(self, inputs, spatial_transform=None):
        """
        Generate predictions using bilinear interpolation baseline
        Since met_em is already interpolated to the target grid, we can use it directly
        Note: T2 and TSK are not available in met_em, so they will be filled with zeros

        Args:
            inputs: (B, C_in, H, W) low-resolution inputs (met_em data)
            spatial_transform: Optional AdaptiveSpatialTransform for handling different grid sizes

        Returns:
            (B, C_out, H, W) predictions as torch tensor
        """
        # The inputs already contain the interpolated met_em data
        # We need to map input channels to output channels
        # Standard WRF variable order from preprocessing:
        # Input: U(10), V(10), T(10), RH(10), P(10), PSFC(1), [optional: static_LU_INDEX(1), static_HGT_M(1)]
        # Output: T(10), U(10), V(10), RH(10), T2(1), TSK(1) = 42 channels

        B, C_in, H, W = inputs.shape
        logger.info(f"Interpolation baseline: input shape {inputs.shape}")

        # Determine input structure based on channel count
        # With static features: 5×10 + 1 + 2 = 53 channels
        # Without static features: 5×10 + 1 = 51 channels
        has_static = (C_in == self.levels * 5 + 3)  # 53 for levels=10

        if has_static:
            logger.info(f"Interpolation baseline: Detected input WITH static features ({C_in} channels)")
            # Input order: U, V, T, RH, P, PSFC, LU_INDEX, HGT_M
            input_mapping = {
                'U': (0, self.levels),
                'V': (self.levels, self.levels),
                'T': (self.levels * 2, self.levels),
                'RH': (self.levels * 3, self.levels),
                'P': (self.levels * 4, self.levels),
                'PSFC': (self.levels * 5, 1),
                'static_LU_INDEX': (self.levels * 5 + 1, 1),
                'static_HGT_M': (self.levels * 5 + 2, 1),
            }
        else:
            logger.info(f"Interpolation baseline: Detected input WITHOUT static features ({C_in} channels)")
            # Input order: U, V, T, RH, P, PSFC
            input_mapping = {
                'U': (0, self.levels),
                'V': (self.levels, self.levels),
                'T': (self.levels * 2, self.levels),
                'RH': (self.levels * 3, self.levels),
                'P': (self.levels * 4, self.levels),
                'PSFC': (self.levels * 5, 1),
            }

        # Create output tensor
        output_channels = sum(self.levels if (var.get('is_3d', False) if isinstance(var, dict) else getattr(var, 'is_3d', False)) else 1
                             for var in self.output_vars)
        predictions = torch.zeros(B, output_channels, H, W, device=inputs.device)

        # Map input channels to output channels based on known output order
        # Output order: T, U, V, RH, T2, TSK
        output_idx = 0
        for var in self.output_vars:
            var_name = var['name'] if isinstance(var, dict) else var.name
            is_3d = var.get('is_3d', False) if isinstance(var, dict) else getattr(var, 'is_3d', False)
            num_channels = self.levels if is_3d else 1

            # Check if we have polynomial stats for this variable
            if self.poly_stats is not None and var_name in self.poly_stats:
                # Use quadratic polynomial statistical downscaling
                # Get input data for this variable
                if var_name in input_mapping:
                    # Use corresponding input variable
                    input_start, _ = input_mapping[var_name]
                    input_data = inputs[:, input_start:input_start+num_channels, :, :]
                elif var_name in ['T2', 'TSK']:
                    # Use lowest level T as predictor
                    t_start, _ = input_mapping['T']
                    input_data = inputs[:, t_start:t_start+1, :, :].expand(-1, num_channels, -1, -1)
                else:
                    logger.warning(f"No input mapping for {var_name}, using zeros")
                    output_idx += num_channels
                    continue

                # Apply quadratic polynomial: y = c0*x² + c1*x + c2
                input_np = input_data.cpu().numpy()
                output_np = np.polyval(self.poly_stats[var_name]['coeffs'], input_np)
                predictions[:, output_idx:output_idx+num_channels, :, :] = \
                    torch.from_numpy(output_np).float().to(inputs.device)
                logger.info(f"{var_name}: Using quadratic model (R²={self.poly_stats[var_name]['r2']:.4f})")

            elif var_name in input_mapping:
                # No polynomial model, use direct copy from input
                input_start, input_channels = input_mapping[var_name]
                logger.info(f"Copying {var_name}: input[{input_start}:{input_start+input_channels}] -> output[{output_idx}:{output_idx+num_channels}]")
                predictions[:, output_idx:output_idx+num_channels, :, :] = \
                    inputs[:, input_start:input_start+input_channels, :, :]

            elif var_name in ['T2', 'TSK']:
                # No polynomial model, use lowest level T as fallback
                t_start, _ = input_mapping['T']
                t_lowest = inputs[:, t_start, :, :]
                predictions[:, output_idx, :, :] = t_lowest
                logger.info(f"Deriving {var_name} from lowest level T (no statistical model): input[{t_start}] -> output[{output_idx}]")

            else:
                # Unknown variable - should not happen
                logger.warning(f"Variable {var_name} not available and no derivation method, using zeros for output channels [{output_idx}:{output_idx+num_channels}]")

            output_idx += num_channels

        if spatial_transform is not None:
            # Apply spatial transformation if needed
            # Note: met_em should already be on the right grid, but handle just in case
            predictions = spatial_transform.transform_target(predictions)

        logger.info(f"Interpolation baseline: output shape {predictions.shape}, non-zero values: {(predictions != 0).sum().item()}/{predictions.numel()}")
        return predictions

    def _predict_with_corrdiff(self, model, inputs):
        """
        Run CorrDiff inference and expand the surface-only output to the full 42-channel layout.

        CorrDiff is trained on surface level only and produces 6 output channels:
          [T@L0, U@L0, V@L0, RH@L0, T2, TSK]
        mapped to OUTPUT_SURFACE_INDICES = [0, 10, 20, 30, 40, 41] within the full
        42-channel output tensor.  All other channels (upper-air levels L1..L9 for
        T/U/V/RH) are filled with NaN so that level-specific plots show no data for
        those levels rather than misleading zeros.

        Args:
            model: CorrDiffRegressionWrapper or CorrDiffFullWrapper instance
            inputs: (B, C_in, H, W) tensor on self.device (full 53-channel CASPER input)

        Returns:
            (B, 42, H, W) tensor on self.device with surface channels filled and
            upper-air channels set to NaN.
        """
        import sys as _sys
        _corrdiff_dir = str(Path(__file__).parent / 'corrdiff_comparison')
        if _corrdiff_dir not in _sys.path:
            _sys.path.insert(0, _corrdiff_dir)
        from corrdiff_dataset import OUTPUT_SURFACE_INDICES

        N_OUT_FULL = 42
        B, _, H, W = inputs.shape

        with torch.no_grad():
            surface_pred = model(inputs)  # (B, 6, H, W) — normalized space
            # Clamp to catch numerical explosions from diffusion sampling
            surface_pred = surface_pred.clamp(-1e6, 1e6)

        full_pred = torch.full((B, N_OUT_FULL, H, W), float('nan'),
                               device=inputs.device, dtype=surface_pred.dtype)
        for ch_surface, ch_full in enumerate(OUTPUT_SURFACE_INDICES):
            full_pred[:, ch_full, :, :] = surface_pred[:, ch_surface, :, :]

        logger.info(f"CorrDiff prediction: surface shape {surface_pred.shape} "
                    f"-> expanded to {full_pred.shape}")
        return full_pred

    def calculate_metrics(self, predictions_dict, targets):
        """Calculate metrics for models with valid predictions"""
        # Create metrics dict for all model names (already filtered to valid ones)
        metrics = {name: {} for name in self.model_names}

        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            # Extract data at selected level
            if is_3d:
                target_data = targets[:, channel_idx + self.selected_level_idx, :, :]
            else:
                target_data = targets[:, channel_idx, :, :]

            # Denormalize
            target_data = self.denormalize(target_data, var_name)

            # Iterate over valid model names
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]

                # Denormalize
                pred_data = self.denormalize(pred_data, var_name)

                # Calculate metrics
                rmse = np.sqrt(np.mean((pred_data - target_data)**2))
                mae = np.mean(np.abs(pred_data - target_data))
                correlation = np.corrcoef(pred_data.flatten(), target_data.flatten())[0, 1]
                bias = np.mean(pred_data - target_data)

                metrics[model_name][var_name] = {
                    'rmse': float(rmse),
                    'mae': float(mae),
                    'correlation': float(correlation),
                    'bias': float(bias)
                }

            channel_idx += num_channels

        return metrics

    def create_spatial_comparison(self, results, split_name):
        """Create spatial comparison visualization with metrics in error plots"""
        logger.info("Creating spatial comparison visualization...")

        predictions_dict = results['predictions']
        targets = results['targets']
        metrics = results['metrics']

        n_models = len(self.model_names)
        n_vars = len(self.var_names)

        # Layout: 1 row Ground Truth + n_models rows predictions + n_models rows errors
        # Structure: GT | Model1 | Model2 | ... | Error1 | Error2 | ...
        n_rows = 1 + n_models + n_models

        fig = plt.figure(figsize=(5*n_vars, 4*n_rows))

        # Create gridspec
        gs = gridspec.GridSpec(n_rows, n_vars, figure=fig,
                              hspace=0.3, wspace=0.3)

        # Add title
        fig.suptitle(f'Spatial Comparison - {split_name} ({self._get_title_suffix()})',
                     fontsize=16, fontweight='bold', y=0.995)

        # First, collect all predictions and errors for each variable
        all_predictions = {}
        all_errors = {}

        for model_name in self.model_names:
            all_predictions[model_name] = {}
            all_errors[model_name] = {}

        # Extract all data first
        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            # Extract target once
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)

            # Store predictions and errors for each model
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)
                error_field = pred_field - target_field

                all_predictions[model_name][var_name] = pred_field
                all_errors[model_name][var_name] = error_field

            channel_idx += num_channels

        # Now plot: Row 0 = Ground Truth
        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            var_full_name = self.var_full_names.get(var_name, var_name)
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            # Extract target
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)

            # Determine color ranges
            vmin = target_field.min()
            vmax = target_field.max()

            # Row 0: Ground Truth
            ax_gt = fig.add_subplot(gs[0, var_idx])
            im_gt = ax_gt.imshow(target_field, cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax, origin='lower')
            ax_gt.set_title(f'{var_full_name}', fontsize=11, fontweight='bold')
            if var_idx == 0:
                ax_gt.set_ylabel('Ground Truth', fontsize=10, fontweight='bold')
            ax_gt.set_xticks([])
            ax_gt.set_yticks([])
            plt.colorbar(im_gt, ax=ax_gt, fraction=0.046, pad=0.04)

            channel_idx += num_channels

        # Rows 1 to n_models: Model Predictions
        for model_idx, model_name in enumerate(self.model_names):
            row_idx = 1 + model_idx

            channel_idx = 0
            for var_idx, var in enumerate(self.output_vars):
                var_name = var['name']
                is_3d = var.get('is_3d', False)
                num_channels = self.levels if is_3d else 1

                # Extract target for color range
                if is_3d:
                    target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    target_field = targets[0, channel_idx, :, :]

                target_field = self.denormalize(target_field, var_name)
                vmin = target_field.min()
                vmax = target_field.max()

                pred_field = all_predictions[model_name][var_name]

                ax_pred = fig.add_subplot(gs[row_idx, var_idx])
                im_pred = ax_pred.imshow(pred_field, cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax, origin='lower')
                ax_pred.set_title('', fontsize=11)
                if var_idx == 0:
                    ax_pred.set_ylabel(f'{model_name}', fontsize=10, fontweight='bold')
                ax_pred.set_xticks([])
                ax_pred.set_yticks([])
                plt.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04)

                channel_idx += num_channels

        # Calculate error ranges per variable (across all models for consistency)
        error_ranges_per_var = {}
        for var in self.output_vars:
            var_name = var['name']
            # Collect all errors for this variable across all models
            var_errors = []
            for model_name in self.model_names:
                var_errors.append(all_errors[model_name][var_name].flatten())
            var_errors_concat = np.concatenate(var_errors)
            error_p5 = np.percentile(var_errors_concat, 5)
            error_p95 = np.percentile(var_errors_concat, 95)
            vmax_err = max(abs(error_p5), abs(error_p95))
            error_ranges_per_var[var_name] = vmax_err

        # Rows n_models+1 to end: Errors
        for model_idx, model_name in enumerate(self.model_names):
            row_idx = 1 + n_models + model_idx

            for var_idx, var in enumerate(self.output_vars):
                var_name = var['name']
                error_field = all_errors[model_name][var_name]
                vmax_err = error_ranges_per_var[var_name]

                ax_diff = fig.add_subplot(gs[row_idx, var_idx])
                im_diff = ax_diff.imshow(error_field, cmap='RdBu_r', aspect='auto',
                                         vmin=-vmax_err, vmax=vmax_err, origin='lower')
                ax_diff.set_title('', fontsize=11)
                if var_idx == 0:
                    ax_diff.set_ylabel(f'{model_name}\nDifference', fontsize=10, fontweight='bold')
                ax_diff.set_xticks([])
                ax_diff.set_yticks([])
                plt.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04)

                # Add metrics text in top-left corner
                if var_name in metrics[model_name]:
                    m = metrics[model_name][var_name]
                    metrics_text = (f"MAE: {m['mae']:.3f}\n"
                                  f"RMSE: {m['rmse']:.3f}\n"
                                  f"Corr: {m['correlation']:.3f}\n"
                                  f"Bias: {m['bias']:.3f}")
                    ax_diff.text(0.02, 0.98, metrics_text, transform=ax_diff.transAxes,
                                fontsize=9, verticalalignment='top',
                                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0, 1, 0.99])
        output_path = self.output_dir / f'spatial_comparison_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved spatial comparison to {output_path}")

    def compute_power_spectrum_2d_isotropic(self, field):
        """Compute 2D isotropic power spectrum"""
        field = field - np.mean(field)

        fft_field = np.fft.fft2(field)
        power = np.abs(fft_field) ** 2

        kx = np.fft.fftfreq(field.shape[1])
        ky = np.fft.fftfreq(field.shape[0])
        kx, ky = np.meshgrid(kx, ky)
        k = np.sqrt(kx**2 + ky**2)

        k_bins = np.linspace(0, 0.5, 50)
        k_centers = (k_bins[1:] + k_bins[:-1]) / 2

        power_spectrum = []
        for i in range(len(k_bins)-1):
            mask = (k >= k_bins[i]) & (k < k_bins[i+1])
            if mask.sum() > 0:
                power_spectrum.append(power[mask].mean())
            else:
                power_spectrum.append(np.nan)

        return k_centers, np.array(power_spectrum)

    def create_power_spectra(self, results, split_name):
        """Create power spectra comparison for all models"""
        logger.info("Creating power spectra comparison...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Power Spectra Comparison - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            ax = axes[var_idx]

            # Extract and plot target
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)
            k_target, spec_target = self.compute_power_spectrum_2d_isotropic(target_field)

            valid_target = ~np.isnan(spec_target) & (spec_target > 0)
            ax.loglog(k_target[valid_target], spec_target[valid_target],
                     'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

            # Plot each model
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)
                k_pred, spec_pred = self.compute_power_spectrum_2d_isotropic(pred_field)

                valid_pred = ~np.isnan(spec_pred) & (spec_pred > 0)
                ax.loglog(k_pred[valid_pred], spec_pred[valid_pred],
                         '--', label=model_name, linewidth=2, alpha=0.8,
                         color=self.model_colors[model_name])

            ax.set_xlabel('Wavenumber', fontsize=11)
            ax.set_ylabel('Power Spectrum', fontsize=11)
            ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
            if var_idx == 0:  # Only show legend on first subplot
                ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3, which='both')

            # Add spectral error metrics (Relative L2 Error in log space)
            metrics_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)
                k_pred, spec_pred = self.compute_power_spectrum_2d_isotropic(pred_field)

                # Compute Relative L2 Error in log space (lower is better)
                # This measures how well the model captures the spectral content
                valid_mask = (~np.isnan(spec_target)) & (~np.isnan(spec_pred)) & (spec_target > 0) & (spec_pred > 0)
                if valid_mask.sum() > 0:
                    log_target = np.log10(spec_target[valid_mask])
                    log_pred = np.log10(spec_pred[valid_mask])
                    spectral_error = np.sqrt(np.mean((log_pred - log_target)**2)) / (np.std(log_target) + 1e-10)
                    metrics_lines.append(f'{model_name}: {spectral_error:.3f}')

            metrics_text = 'Spectral Error:\n' + '\n'.join(metrics_lines)
            ax.text(0.02, 0.02, metrics_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'power_spectra_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved power spectra to {output_path}")

    def create_autocorrelation_plots(self, results, split_name):
        """Create spatial autocorrelation comparison for all models"""
        logger.info("Creating spatial autocorrelation comparison...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Spatial Autocorrelation - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        # Helper function for spatial autocorrelation
        def spatial_autocorr_2d(field):
            """Compute 2D spatial autocorrelation"""
            field_centered = field - np.mean(field)
            fft = np.fft.fft2(field_centered)
            power = np.abs(fft)**2
            autocorr = np.fft.ifft2(power).real
            autocorr = np.fft.fftshift(autocorr)
            autocorr = autocorr / (autocorr.max() + 1e-10)
            return autocorr

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            ax = axes[var_idx]

            # Extract target field (2D, not flattened)
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)

            # Compute and plot target autocorrelation
            autocorr_target = spatial_autocorr_2d(target_field)
            center_y = autocorr_target.shape[0] // 2
            center_x = autocorr_target.shape[1] // 2
            # Only use positive lags (right side of center)
            autocorr_target_positive = autocorr_target[center_y, center_x:]
            lag_x = np.arange(0, len(autocorr_target_positive))

            ax.plot(lag_x, autocorr_target_positive,
                   'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

            # Plot each model
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)

                autocorr_pred = spatial_autocorr_2d(pred_field)
                autocorr_pred_positive = autocorr_pred[center_y, center_x:]
                ax.plot(lag_x, autocorr_pred_positive,
                       '--', label=model_name, linewidth=2, alpha=0.8,
                       color=self.model_colors[model_name])

            ax.set_xlabel('Spatial Lag (grid points)', fontsize=11)
            ax.set_ylabel('Autocorrelation', fontsize=11)
            ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
            if var_idx == 0:  # Only show legend on first subplot
                ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3)

            # Limit x-axis to reasonable range (positive lags only)
            max_lag = min(50, len(lag_x))
            ax.set_xlim([0, max_lag])

            # Add autocorrelation correlation metrics
            metrics_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)

                autocorr_pred = spatial_autocorr_2d(pred_field)

                # Compute correlation between autocorrelation functions (positive lags only)
                autocorr_corr = np.corrcoef(autocorr_target_positive.flatten(),
                                           autocorr_pred[center_y, center_x:].flatten())[0, 1]
                metrics_lines.append(f'{model_name}: {autocorr_corr:.3f}')

            metrics_text = 'Autocorr Match:\n' + '\n'.join(metrics_lines)
            ax.text(0.98, 0.02, metrics_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'autocorrelation_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved autocorrelation to {output_path}")

    def create_distribution_plots(self, results, split_name):
        """Create distribution plots"""
        logger.info("Creating distribution plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        # Create single row of distribution plots
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Distributions - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            # ============ DISTRIBUTION PLOT ============
            ax_dist = axes[var_idx]

            # Extract target
            if is_3d:
                target_data = targets[:, channel_idx + self.selected_level_idx, :, :]
            else:
                target_data = targets[:, channel_idx, :, :]

            target_data_flat = self.denormalize(target_data, var_name).flatten()

            # Compute percentiles for extreme event detection
            p10 = np.percentile(target_data_flat, 10)
            p90 = np.percentile(target_data_flat, 90)

            # Plot target distribution
            hist_target, bins = np.histogram(target_data_flat, bins=100, density=True)
            bin_centers = (bins[1:] + bins[:-1]) / 2

            # Remove zeros for log plot
            valid = hist_target > 0
            ax_dist.semilogy(bin_centers[valid], hist_target[valid],
                       'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

            # Plot each model with recall
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]

                pred_data = self.denormalize(pred_data, var_name).flatten()

                # Compute recall for extremes
                true_extremes = (target_data_flat <= p10) | (target_data_flat >= p90)
                pred_extremes = (pred_data <= p10) | (pred_data >= p90)

                true_positives = np.sum(true_extremes & pred_extremes)
                total_extremes = np.sum(true_extremes)
                recall = true_positives / total_extremes if total_extremes > 0 else 0

                # Plot distribution
                hist_pred, _ = np.histogram(pred_data, bins=bins, density=True)
                valid_pred = hist_pred > 0
                ax_dist.semilogy(bin_centers[valid_pred], hist_pred[valid_pred],
                           '--', label=f'{model_name}',
                           linewidth=2, alpha=0.8,
                           color=self.model_colors[model_name])

            ax_dist.set_xlabel(f'{var_name} Value', fontsize=11)
            ax_dist.set_ylabel('log(PDF)', fontsize=11)
            ax_dist.set_title(f'{var_name} - Distribution', fontsize=12, fontweight='bold')
            if var_idx == 0:  # Only show legend on first subplot
                ax_dist.legend(fontsize=9, loc='upper left', framealpha=0.9)
            ax_dist.grid(True, alpha=0.3)

            # Add vertical lines for percentiles
            ylim = ax_dist.get_ylim()
            ax_dist.axvline(p10, color='gray', linestyle=':', alpha=0.5, linewidth=1)
            ax_dist.axvline(p90, color='gray', linestyle=':', alpha=0.5, linewidth=1)

            # Add K-S statistic text box (measures distribution agreement)
            from scipy.stats import ks_2samp

            ks_text_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]

                pred_data = self.denormalize(pred_data, var_name).flatten()

                # Kolmogorov-Smirnov statistic (lower is better)
                # Measures the maximum difference between cumulative distributions
                # Range: [0, 1], where 0 = identical distributions
                ks_stat, _ = ks_2samp(target_data_flat, pred_data)

                ks_text_lines.append(f'{model_name}: {ks_stat:.3f}')

            ks_text = 'K-S Statistic:\n' + '\n'.join(ks_text_lines)
            ax_dist.text(0.98, 0.98, ks_text, transform=ax_dist.transAxes,
                   fontsize=9, verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'distributions_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved distributions to {output_path}")

    def create_kde_plots(self, results, split_name):
        """Create KDE plots for each variable"""
        logger.info("Creating KDE plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Kernel Density Estimation - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            ax = axes[var_idx]

            # Extract target
            if is_3d:
                target_data = targets[:, channel_idx + self.selected_level_idx, :, :]
            else:
                target_data = targets[:, channel_idx, :, :]

            target_data = self.denormalize(target_data, var_name).flatten()

            # Create KDE for target
            try:
                kde_target = gaussian_kde(target_data)
                x_range = np.linspace(target_data.min(), target_data.max(), 200)
                kde_target_values = kde_target(x_range)

                ax.plot(x_range, kde_target_values,
                       'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

                # Plot each model
                for model_name in self.model_names:
                    predictions = predictions_dict[model_name]

                    if is_3d:
                        pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                    else:
                        pred_data = predictions[:, channel_idx, :, :]

                    pred_data = self.denormalize(pred_data, var_name).flatten()

                    # Create KDE for prediction
                    kde_pred = gaussian_kde(pred_data)
                    kde_pred_values = kde_pred(x_range)

                    ax.plot(x_range, kde_pred_values,
                           '--', label=model_name,
                           linewidth=2, alpha=0.8,
                           color=self.model_colors[model_name])

                ax.set_xlabel(f'{var_name} Value', fontsize=11)
                ax.set_ylabel('Density', fontsize=11)
                ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
                if var_idx == 0:  # Only show legend on first subplot
                    ax.legend(fontsize=9, loc='best', framealpha=0.9)
                ax.grid(True, alpha=0.3)

                # Add KL divergence metrics
                metrics_lines = []
                for model_name in self.model_names:
                    predictions = predictions_dict[model_name]

                    if is_3d:
                        pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                    else:
                        pred_data = predictions[:, channel_idx, :, :]

                    pred_data = self.denormalize(pred_data, var_name).flatten()

                    # Compute KL divergence (use histogram approximation for stability)
                    hist_target, bins = np.histogram(target_data, bins=50, density=True)
                    hist_pred, _ = np.histogram(pred_data, bins=bins, density=True)

                    # Add small epsilon to avoid log(0)
                    eps = 1e-10
                    hist_target = hist_target + eps
                    hist_pred = hist_pred + eps

                    # Normalize
                    hist_target = hist_target / hist_target.sum()
                    hist_pred = hist_pred / hist_pred.sum()

                    # KL divergence: sum(p * log(p/q))
                    kl_div = np.sum(hist_target * np.log(hist_target / hist_pred))
                    metrics_lines.append(f'{model_name}: {kl_div:.3f}')

                metrics_text = 'KL Divergence:\n' + '\n'.join(metrics_lines)
                ax.text(0.98, 0.98, metrics_text, transform=ax.transAxes,
                       fontsize=9, verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            except Exception as e:
                logger.warning(f"Could not create KDE for {var_name}: {e}")
                ax.text(0.5, 0.5, f'KDE not available\n({str(e)})',
                       transform=ax.transAxes, ha='center', va='center')

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'kde_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved KDE plots to {output_path}")

    def create_calibration_plots(self, results, split_name):
        """Create model calibration plots with many points per model and separate rank histograms"""
        logger.info("Creating calibration plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        n_models = len(self.model_names)

        # Create figure with 2 rows per variable: Std vs RMSE, then rank histograms for each model
        fig = plt.figure(figsize=(14, 5*n_vars))
        gs = gridspec.GridSpec(n_vars, n_models + 1, figure=fig, hspace=0.4, wspace=0.3)

        fig.suptitle(f'Model Calibration - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            # Extract target
            if is_3d:
                target_data = targets[:, channel_idx + self.selected_level_idx, :, :]
            else:
                target_data = targets[:, channel_idx, :, :]

            target_data = self.denormalize(target_data, var_name)

            # Column 0: Std vs RMSE with many points per model
            ax_std = fig.add_subplot(gs[var_idx, 0])

            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]

                pred_data = self.denormalize(pred_data, var_name)

                # Calculate RMSE and std for many spatial regions (create many points)
                # Break spatial dimensions into patches
                h, w = pred_data.shape[1], pred_data.shape[2]
                patch_size = 30  # Size of each patch
                rmse_points = []
                std_points = []

                for i in range(0, h - patch_size, patch_size):
                    for j in range(0, w - patch_size, patch_size):
                        pred_patch = pred_data[:, i:i+patch_size, j:j+patch_size]
                        target_patch = target_data[:, i:i+patch_size, j:j+patch_size]

                        rmse = np.sqrt(np.mean((pred_patch - target_patch)**2))
                        std = np.std(pred_patch)

                        rmse_points.append(rmse)
                        std_points.append(std)

                ax_std.scatter(rmse_points, std_points,
                             alpha=0.5, s=20, label=model_name,
                             color=self.model_colors[model_name])

            # Add diagonal reference line
            max_val = max(ax_std.get_xlim()[1], ax_std.get_ylim()[1])
            ax_std.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1.5)

            ax_std.set_xlabel('RMSE', fontsize=11)
            ax_std.set_ylabel('Standard Deviation', fontsize=11)
            ax_std.set_title(f'{var_name} - Spread vs Error', fontsize=11, fontweight='bold')
            if var_idx == 0:  # Only show legend on first subplot
                ax_std.legend(fontsize=9, loc='best', framealpha=0.9)
            ax_std.grid(True, alpha=0.3)

            # First pass: collect all quantiles to determine common axes range and remove outliers
            all_target_quantiles = []
            all_pred_quantiles = []

            target_flat = target_data.flatten()

            # Remove outliers from target using percentiles (5th to 95th)
            target_p5 = np.percentile(target_flat, 5)
            target_p95 = np.percentile(target_flat, 95)
            target_mask = (target_flat >= target_p5) & (target_flat <= target_p95)
            target_flat_filtered = target_flat[target_mask]

            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]

                pred_data = self.denormalize(pred_data, var_name)
                pred_flat = pred_data.flatten()

                # Apply same mask to predictions
                pred_flat_filtered = pred_flat[target_mask]

                # Sample for speed
                n_samples = min(10000, len(pred_flat_filtered))
                indices = np.random.choice(len(pred_flat_filtered), n_samples, replace=False)

                pred_sample = pred_flat_filtered[indices]
                target_sample = target_flat_filtered[indices]

                # Compute quantiles
                n_quantiles = 100
                quantiles = np.linspace(0, 100, n_quantiles)
                pred_quantiles = np.percentile(pred_sample, quantiles)
                target_quantiles = np.percentile(target_sample, quantiles)

                all_target_quantiles.append(target_quantiles)
                all_pred_quantiles.append(pred_quantiles)

            # Determine common axes range across all models
            all_target_quantiles = np.concatenate(all_target_quantiles)
            all_pred_quantiles = np.concatenate(all_pred_quantiles)
            axis_min = min(all_target_quantiles.min(), all_pred_quantiles.min())
            axis_max = max(all_target_quantiles.max(), all_pred_quantiles.max())

            # Second pass: create Q-Q plots with common axes
            for model_idx, model_name in enumerate(self.model_names):
                ax_qq = fig.add_subplot(gs[var_idx, model_idx + 1])

                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]

                pred_data = self.denormalize(pred_data, var_name)
                pred_flat = pred_data.flatten()

                # Apply same mask to predictions
                pred_flat_filtered = pred_flat[target_mask]

                # Sample for speed
                n_samples = min(10000, len(pred_flat_filtered))
                indices = np.random.choice(len(pred_flat_filtered), n_samples, replace=False)

                pred_sample = pred_flat_filtered[indices]
                target_sample = target_flat_filtered[indices]

                # Compute quantiles
                n_quantiles = 100
                quantiles = np.linspace(0, 100, n_quantiles)
                pred_quantiles = np.percentile(pred_sample, quantiles)
                target_quantiles = np.percentile(target_sample, quantiles)

                # Plot Q-Q
                ax_qq.scatter(target_quantiles, pred_quantiles,
                            alpha=0.5, s=20, color=self.model_colors[model_name])

                # Add 1:1 reference line using common axis range
                ax_qq.plot([axis_min, axis_max], [axis_min, axis_max],
                          'k--', alpha=0.5, linewidth=1.5, label='Perfect')

                # Compute R² for quantiles
                r2 = r2_score(target_quantiles, pred_quantiles)

                ax_qq.set_xlabel('Target Quantiles', fontsize=10)
                ax_qq.set_ylabel('Predicted Quantiles', fontsize=10)
                ax_qq.set_title(f'{model_name}\nQ-Q Plot (R²={r2:.3f})',
                              fontsize=10, fontweight='bold')
                if var_idx == 0:  # Only show legend on first row
                    ax_qq.legend(fontsize=8, loc='best')
                ax_qq.grid(True, alpha=0.3)
                ax_qq.set_aspect('equal', adjustable='box')

                # Set common axes range for all models (easier comparison)
                ax_qq.set_xlim(axis_min, axis_max)
                ax_qq.set_ylim(axis_min, axis_max)

            channel_idx += num_channels

        output_path = self.output_dir / f'calibration_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved calibration plots to {output_path}")

    def create_spatial_autocorrelation(self, results, split_name):
        """Create spatial autocorrelation comparison"""
        logger.info("Creating spatial autocorrelation plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Spatial Autocorrelation - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        def spatial_autocorr_2d(field):
            """Compute 2D spatial autocorrelation"""
            field_centered = field - np.mean(field)
            fft = np.fft.fft2(field_centered)
            power = np.abs(fft)**2
            autocorr = np.fft.ifft2(power).real
            autocorr = np.fft.fftshift(autocorr)
            autocorr = autocorr / (autocorr.max() + 1e-10)
            return autocorr

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            ax = axes[var_idx]

            # Extract target
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)

            # Compute and plot target autocorrelation
            autocorr_target = spatial_autocorr_2d(target_field)
            center_y = autocorr_target.shape[0] // 2
            center_x = autocorr_target.shape[1] // 2
            # Only use positive lags (right side of center)
            autocorr_target_positive = autocorr_target[center_y, center_x:]
            lag_x = np.arange(0, len(autocorr_target_positive))

            ax.plot(lag_x, autocorr_target_positive,
                   'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

            # Plot each model
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)

                autocorr_pred = spatial_autocorr_2d(pred_field)
                autocorr_pred_positive = autocorr_pred[center_y, center_x:]
                ax.plot(lag_x, autocorr_pred_positive,
                       '--', label=model_name, linewidth=2, alpha=0.8,
                       color=self.model_colors[model_name])

            ax.set_xlabel('Spatial Lag (grid points)', fontsize=11)
            ax.set_ylabel('Autocorrelation', fontsize=11)
            ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
            if var_idx == 0:  # Only show legend on first subplot
                ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3)

            # Limit x-axis to reasonable range (positive lags only)
            max_lag = min(50, len(lag_x))
            ax.set_xlim([0, max_lag])

            # Add autocorrelation correlation metrics
            metrics_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)

                autocorr_pred = spatial_autocorr_2d(pred_field)

                # Compute correlation between autocorrelation functions (positive lags only)
                autocorr_corr = np.corrcoef(autocorr_target_positive.flatten(),
                                           autocorr_pred[center_y, center_x:].flatten())[0, 1]
                metrics_lines.append(f'{model_name}: {autocorr_corr:.3f}')

            metrics_text = 'Autocorr Match:\n' + '\n'.join(metrics_lines)
            ax.text(0.98, 0.02, metrics_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'spatial_autocorrelation_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved spatial autocorrelation to {output_path}")

    def create_temperature_humidity_relationships(self, results, split_name):
        """Create temperature-humidity scatter plots for physical consistency validation"""
        logger.info("Creating temperature-humidity relationship plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        # Find T2 and humidity indices
        # T2 is 2D, but humidity might be 3D (RH) or 2D (RH2, Q2)
        t2_idx = None
        humidity_idx = None
        humidity_var_name = None
        humidity_is_3d = False

        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            if var_name == 'T2':
                t2_idx = channel_idx
            elif var_name in ['Q2', 'RH2', 'QVAPOR']:
                # 2D humidity variable
                humidity_idx = channel_idx
                humidity_var_name = var_name
                humidity_is_3d = False
            elif var_name in ['RH', 'QVAPOR'] and is_3d and humidity_idx is None:
                # 3D humidity variable - use selected level
                humidity_idx = channel_idx + self.selected_level_idx
                humidity_var_name = f'{var_name}[L{self.selected_level_idx}]'
                humidity_is_3d = True

            channel_idx += num_channels

        if t2_idx is None or humidity_idx is None:
            logger.warning(f"Cannot create T-humidity plots: T2 index={t2_idx}, humidity index={humidity_idx}")
            return

        # Create figure with subplots for each model
        n_models = len(self.model_names)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        if n_models == 1:
            axes = [axes]

        fig.suptitle(f'Temperature-Humidity Relationships - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        # Extract and denormalize target data
        target_t = self.denormalize(targets[:, t2_idx, :, :], 'T2').flatten()

        # Get base variable name for denormalization
        humidity_base_name = humidity_var_name.split('[')[0] if '[' in humidity_var_name else humidity_var_name
        target_humidity = self.denormalize(targets[:, humidity_idx, :, :], humidity_base_name).flatten()

        # Sample for visualization (too many points slow down plotting)
        n_samples = min(10000, len(target_t))
        indices = np.random.choice(len(target_t), n_samples, replace=False)
        target_t_sample = target_t[indices]
        target_humidity_sample = target_humidity[indices]

        # Plot each model
        for model_idx, model_name in enumerate(self.model_names):
            ax = axes[model_idx]
            predictions = predictions_dict[model_name]

            # Extract and denormalize predictions
            pred_t = self.denormalize(predictions[:, t2_idx, :, :], 'T2').flatten()
            pred_humidity = self.denormalize(predictions[:, humidity_idx, :, :], humidity_base_name).flatten()

            pred_t_sample = pred_t[indices]
            pred_humidity_sample = pred_humidity[indices]

            # Plot WRF ground truth
            ax.scatter(target_t_sample, target_humidity_sample,
                      c='black', alpha=0.3, s=10, label='WRF', rasterized=True)

            # Plot model predictions
            ax.scatter(pred_t_sample, pred_humidity_sample,
                      c=self.model_colors[model_name], alpha=0.3, s=10,
                      label=model_name, rasterized=True)

            # Compute correlation for both
            corr_wrf = np.corrcoef(target_t, target_humidity)[0, 1]
            corr_model = np.corrcoef(pred_t, pred_humidity)[0, 1]

            ax.set_xlabel('Temperature (T2)', fontsize=11)
            ax.set_ylabel(f'Humidity ({humidity_var_name})', fontsize=11)
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3)

            # Add correlation text
            corr_text = f'Corr (WRF): {corr_wrf:.3f}\nCorr (Model): {corr_model:.3f}'
            ax.text(0.02, 0.98, corr_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        output_path = self.output_dir / f'temperature_humidity_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved temperature-humidity relationships to {output_path}")

    def create_vertical_profiles(self, results, split_name):
        """Create vertical profile comparisons for 3D variables with distribution visualization"""
        logger.info("Creating vertical profile plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        # Find 3D variables
        var_3d_info = []
        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            if is_3d:
                var_3d_info.append({
                    'name': var_name,
                    'start_idx': channel_idx,
                    'num_levels': num_channels
                })

            channel_idx += num_channels

        if not var_3d_info:
            logger.warning("No 3D variables found for vertical profile analysis")
            return

        n_vars = len(var_3d_info)

        # Create figure: one column per variable (horizontal layout)
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 6))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Vertical Profiles - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        # Extract profiles with spatial distribution
        for var_idx, var_info in enumerate(var_3d_info):
            var_name = var_info['name']
            var_full_name = self.var_full_names.get(var_name, var_name)
            start_idx = var_info['start_idx']
            num_levels = var_info['num_levels']

            ax = axes[var_idx]

            # Extract target data for this variable across all levels
            target_3d = targets[0, start_idx:start_idx+num_levels, :, :]  # (levels, H, W)

            # Denormalize
            target_3d_denorm = np.stack([
                self.denormalize(target_3d[lev], var_name) for lev in range(num_levels)
            ])

            # Get pressure levels (use first num_levels from the array)
            pressure_levels = self.pressure_levels[:num_levels]

            # Collect statistics for all levels first
            gt_medians = []
            gt_p5 = []
            gt_p25 = []
            gt_p75 = []
            gt_p95 = []

            for lev in range(num_levels):
                values = target_3d_denorm[lev].flatten()
                percentiles = [5, 25, 50, 75, 95]
                pct_values = np.percentile(values, percentiles)
                gt_p5.append(pct_values[0])
                gt_p25.append(pct_values[1])
                gt_medians.append(pct_values[2])
                gt_p75.append(pct_values[3])
                gt_p95.append(pct_values[4])

            # Plot ground truth with connected line
            ax.plot(gt_medians, pressure_levels, 'k-', linewidth=2, label='Ground Truth', alpha=0.8)
            ax.plot(gt_medians, pressure_levels, 'ko', markersize=6, alpha=0.8)

            # Plot ranges as filled areas
            for lev in range(num_levels):
                pressure = pressure_levels[lev]
                # Plot range (5th to 95th percentile)
                ax.plot([gt_p5[lev], gt_p95[lev]], [pressure, pressure], 'k-', linewidth=1, alpha=0.5)
                # Plot IQR (25th to 75th percentile)
                ax.plot([gt_p25[lev], gt_p75[lev]], [pressure, pressure], 'k-', linewidth=3, alpha=0.7)

            # Plot model predictions and compute profile RMSE
            profile_rmse_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                pred_3d = predictions[0, start_idx:start_idx+num_levels, :, :]

                # Denormalize
                pred_3d_denorm = np.stack([
                    self.denormalize(pred_3d[lev], var_name) for lev in range(num_levels)
                ])

                color = self.model_colors[model_name]

                # Collect statistics for all levels
                model_medians = []
                model_p5 = []
                model_p25 = []
                model_p75 = []
                model_p95 = []

                for lev in range(num_levels):
                    values = pred_3d_denorm[lev].flatten()
                    percentiles = [5, 25, 50, 75, 95]
                    pct_values = np.percentile(values, percentiles)
                    model_p5.append(pct_values[0])
                    model_p25.append(pct_values[1])
                    model_medians.append(pct_values[2])
                    model_p75.append(pct_values[3])
                    model_p95.append(pct_values[4])

                # Compute profile RMSE (between median profiles)
                profile_rmse = np.sqrt(np.mean((np.array(model_medians) - np.array(gt_medians))**2))

                # Plot model with connected line
                ax.plot(model_medians, pressure_levels, '-', color=color, linewidth=2,
                       label=model_name, alpha=0.8)
                ax.plot(model_medians, pressure_levels, 'o', color=color, markersize=6, alpha=0.8)

                # Plot ranges
                for lev in range(num_levels):
                    pressure = pressure_levels[lev]
                    # Plot range with transparency
                    ax.plot([model_p5[lev], model_p95[lev]], [pressure, pressure], '-',
                           color=color, linewidth=1, alpha=0.4)
                    # Plot IQR
                    ax.plot([model_p25[lev], model_p75[lev]], [pressure, pressure], '-',
                           color=color, linewidth=3, alpha=0.6)

                # Store RMSE for display
                profile_rmse_lines.append(f'{model_name}: {profile_rmse:.3f}')

            ax.set_xlabel(f'{var_full_name}', fontsize=11)
            ax.set_ylabel('Pressure (hPa)', fontsize=11)
            ax.set_title(f'{var_full_name}', fontsize=12, fontweight='bold')
            ax.invert_yaxis()  # Convention: low pressure (high altitude) at top
            ax.grid(True, alpha=0.3, axis='y')

            # Only show legend in first plot
            if var_idx == 0:
                ax.legend(fontsize=9, loc='best', framealpha=0.9)

            # Add profile RMSE text box
            rmse_text = 'Profile RMSE:\n' + '\n'.join(profile_rmse_lines)
            ax.text(0.02, 0.02, rmse_text, transform=ax.transAxes,
                   fontsize=8, verticalalignment='bottom',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0, 1, 0.99])
        output_path = self.output_dir / f'vertical_profiles_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved vertical profiles to {output_path}")

    def create_cross_variable_gradients(self, results, split_name):
        """Create combined cross-variable gradient and joint distribution plots"""
        logger.info("Creating combined gradient and joint distribution plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_models = len(self.model_names)

        # Find variable indices and build pairs
        var_indices = {}
        var_is_3d = {}
        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            var_indices[var_name] = channel_idx
            var_is_3d[var_name] = is_3d
            channel_idx += num_channels

        # Define variable pairs to analyze
        pair_info = []  # Store (var1_name, var2_name, var1_idx, var2_idx, display_name1, display_name2)

        # Try T2 with humidity
        if 'T2' in var_indices:
            t2_idx = var_indices['T2']

            # Try 2D humidity first
            if 'Q2' in var_indices:
                q2_idx = var_indices['Q2']
                pair_info.append(('T2', 'Q2', t2_idx, q2_idx, 'T2', 'Q2'))
            elif 'RH2' in var_indices:
                rh2_idx = var_indices['RH2']
                pair_info.append(('T2', 'RH2', t2_idx, rh2_idx, 'T2', 'RH2'))
            elif 'RH' in var_indices and var_is_3d['RH']:
                # Use 3D RH at selected level
                rh_idx = var_indices['RH'] + self.selected_level_idx
                pair_info.append(('T2', 'RH', t2_idx, rh_idx, 'T2', f'RH[L{self.selected_level_idx}]'))

        # Try U-V winds
        if 'U10' in var_indices and 'V10' in var_indices:
            pair_info.append(('U10', 'V10', var_indices['U10'], var_indices['V10'], 'U10', 'V10'))
        elif 'U' in var_indices and 'V' in var_indices and var_is_3d['U'] and var_is_3d['V']:
            # Use 3D U,V at selected level
            u_idx = var_indices['U'] + self.selected_level_idx
            v_idx = var_indices['V'] + self.selected_level_idx
            pair_info.append(('U', 'V', u_idx, v_idx, f'U[L{self.selected_level_idx}]', f'V[L{self.selected_level_idx}]'))

        if not pair_info:
            logger.warning("No suitable variable pairs found for gradient analysis")
            return

        # Create figure: 1 row GT + n_models rows + n_models error rows × (n_pairs * 2) columns
        # Layout: For each pair: Gradient | Joint Distribution
        n_pairs = len(pair_info)
        n_rows = 1 + n_models + n_models
        n_cols = n_pairs * 2  # 2 columns per pair (gradient + joint distribution)

        # Calculate adaptive figure size
        width_per_col = 4.5
        height_per_row = 4 if n_rows <= 4 else 3.5

        fig, axes = plt.subplots(n_rows, n_cols,
                                figsize=(width_per_col*n_cols, height_per_row*n_rows))

        if n_rows == 1 and n_cols == 1:
            axes = axes.reshape(1, 1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle(f'Cross-Variable Gradients and Joint Distributions - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        # Collect both gradient and joint distribution data
        all_wrf_gradient_data = []
        all_model_gradient_data = {name: [] for name in self.model_names}
        all_wrf_joint_data = []
        all_model_joint_data = {name: [] for name in self.model_names}

        for pair_idx, (var1_base, var2_base, var1_idx, var2_idx, var1_display, var2_display) in enumerate(pair_info):
            # Extract target data
            target_var1 = self.denormalize(targets[0, var1_idx, :, :], var1_base)
            target_var2 = self.denormalize(targets[0, var2_idx, :, :], var2_base)

            # ========== GRADIENT DATA ==========

            # Compute gradients
            grad_y_var1_target, grad_x_var1_target = np.gradient(target_var1)
            grad_y_var2_target, grad_x_var2_target = np.gradient(target_var2)

            # Gradient magnitude
            grad_mag_var1_target = np.sqrt(grad_x_var1_target**2 + grad_y_var1_target**2)
            grad_mag_var2_target = np.sqrt(grad_x_var2_target**2 + grad_y_var2_target**2)

            # Flatten for 2D histogram
            grad_mag_var1_target_flat = grad_mag_var1_target.flatten()
            grad_mag_var2_target_flat = grad_mag_var2_target.flatten()

            # Remove near-zero gradients for better visualization
            # Keep only significant gradients (above 1% of 95th percentile)
            threshold_var1 = np.percentile(grad_mag_var1_target_flat, 95) * 0.01
            threshold_var2 = np.percentile(grad_mag_var2_target_flat, 95) * 0.01
            mask = (grad_mag_var1_target_flat > threshold_var1) & (grad_mag_var2_target_flat > threshold_var2)

            grad_mag_var1_target_flat = grad_mag_var1_target_flat[mask]
            grad_mag_var2_target_flat = grad_mag_var2_target_flat[mask]

            # Determine bin ranges (using data that passed threshold)
            var1_min = grad_mag_var1_target_flat.min()
            var1_max = np.percentile(grad_mag_var1_target_flat, 99)
            var2_min = grad_mag_var2_target_flat.min()
            var2_max = np.percentile(grad_mag_var2_target_flat, 99)

            n_bins = 50
            bins_var1 = np.linspace(var1_min, var1_max, n_bins)
            bins_var2 = np.linspace(var2_min, var2_max, n_bins)

            # Compute WRF 2D histogram
            hist_wrf, _, _ = np.histogram2d(
                grad_mag_var1_target_flat, grad_mag_var2_target_flat,
                bins=[bins_var1, bins_var2], density=True
            )
            corr_wrf = np.corrcoef(grad_mag_var1_target_flat, grad_mag_var2_target_flat)[0, 1]

            all_wrf_gradient_data.append({
                'hist': hist_wrf,
                'corr': corr_wrf,
                'extent': [var1_min, var1_max, var2_min, var2_max],
                'var1_display': var1_display,
                'var2_display': var2_display
            })

            # Compute model gradient histograms
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                pred_var1 = self.denormalize(predictions[0, var1_idx, :, :], var1_base)
                pred_var2 = self.denormalize(predictions[0, var2_idx, :, :], var2_base)

                grad_y_var1_pred, grad_x_var1_pred = np.gradient(pred_var1)
                grad_y_var2_pred, grad_x_var2_pred = np.gradient(pred_var2)

                grad_mag_var1_pred = np.sqrt(grad_x_var1_pred**2 + grad_y_var1_pred**2)
                grad_mag_var2_pred = np.sqrt(grad_x_var2_pred**2 + grad_y_var2_pred**2)

                grad_mag_var1_pred_flat = grad_mag_var1_pred.flatten()
                grad_mag_var2_pred_flat = grad_mag_var2_pred.flatten()

                # Apply same mask to model predictions for fair comparison
                grad_mag_var1_pred_flat = grad_mag_var1_pred_flat[mask]
                grad_mag_var2_pred_flat = grad_mag_var2_pred_flat[mask]

                hist_model, _, _ = np.histogram2d(
                    grad_mag_var1_pred_flat, grad_mag_var2_pred_flat,
                    bins=[bins_var1, bins_var2], density=True
                )
                corr_model = np.corrcoef(grad_mag_var1_pred_flat, grad_mag_var2_pred_flat)[0, 1]

                all_model_gradient_data[model_name].append({
                    'hist': hist_model,
                    'corr': corr_model
                })

            # ========== JOINT DISTRIBUTION DATA ==========
            # Use all samples for joint distribution (not just first sample)
            wrf_var1 = self.denormalize(targets[:, var1_idx, :, :], var1_base).flatten()
            wrf_var2 = self.denormalize(targets[:, var2_idx, :, :], var2_base).flatten()

            # Determine common bins for all plots
            n_bins_joint = 80
            var1_bins_joint = np.linspace(wrf_var1.min(), wrf_var1.max(), n_bins_joint)
            var2_bins_joint = np.linspace(wrf_var2.min(), wrf_var2.max(), n_bins_joint)

            # Compute WRF joint distribution histogram
            hist_wrf_joint, _, _ = np.histogram2d(wrf_var1, wrf_var2, bins=[var1_bins_joint, var2_bins_joint], density=True)

            all_wrf_joint_data.append({
                'hist': hist_wrf_joint,
                'bins': [var1_bins_joint, var2_bins_joint],
                'extent': [var1_bins_joint[0], var1_bins_joint[-1], var2_bins_joint[0], var2_bins_joint[-1]],
                'var1_display': var1_display,
                'var2_display': var2_display
            })

            # Compute model joint distributions
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                model_var1 = self.denormalize(predictions[:, var1_idx, :, :], var1_base).flatten()
                model_var2 = self.denormalize(predictions[:, var2_idx, :, :], var2_base).flatten()

                hist_model_joint, _, _ = np.histogram2d(model_var1, model_var2, bins=[var1_bins_joint, var2_bins_joint], density=True)

                all_model_joint_data[model_name].append({
                    'hist': hist_model_joint
                })

        # Now plot: For each pair, 2 columns (gradient | joint distribution)
        # Rows: 0 = GT, 1 to n_models = models, n_models+1 to end = errors
        for pair_idx in range(n_pairs):
            col_gradient = pair_idx * 2  # Left column for this pair
            col_joint = pair_idx * 2 + 1  # Right column for this pair

            wrf_grad_data = all_wrf_gradient_data[pair_idx]
            wrf_joint_data = all_wrf_joint_data[pair_idx]
            var1_display = wrf_grad_data['var1_display']
            var2_display = wrf_grad_data['var2_display']
            extent_grad = wrf_grad_data['extent']
            extent_joint = wrf_joint_data['extent']

            # Use logarithmic normalization for better visualization
            from matplotlib.colors import LogNorm

            # Determine color range from all gradient data
            all_hists = [wrf_grad_data['hist']]
            for model_name in self.model_names:
                all_hists.append(all_model_gradient_data[model_name][pair_idx]['hist'])

            # Find min/max for log scale (excluding zeros)
            all_nonzero = [h[h > 0] for h in all_hists if np.any(h > 0)]
            if all_nonzero:
                vmin_density = min(h.min() for h in all_nonzero)
                vmax_density = max(h.max() for h in all_nonzero)
            else:
                vmin_density = 1e-10
                vmax_density = 1.0

            # ===== GRADIENT PLOT (LEFT COLUMN) =====
            # Row 0: Ground Truth Gradient
            ax_wrf_grad = axes[0, col_gradient]
            # Replace zeros with small value for log scale
            hist_wrf_log = wrf_grad_data['hist'].copy()
            hist_wrf_log[hist_wrf_log == 0] = vmin_density * 0.1

            im_wrf_grad = ax_wrf_grad.imshow(hist_wrf_log.T, origin='lower', aspect='auto',
                                  extent=extent_grad, cmap='viridis',
                                  norm=LogNorm(vmin=vmin_density, vmax=vmax_density))
            ax_wrf_grad.set_xlabel(f'|∇{var1_display}|', fontsize=10)
            ax_wrf_grad.set_ylabel(f'|∇{var2_display}|', fontsize=10)
            ax_wrf_grad.set_title(f'{var1_display}-{var2_display} Gradients', fontsize=11, fontweight='bold')
            if pair_idx == 0:
                ax_wrf_grad.set_ylabel(f'Ground Truth\n|∇{var2_display}|', fontsize=10, fontweight='bold')
            plt.colorbar(im_wrf_grad, ax=ax_wrf_grad, fraction=0.046, pad=0.04, label='log(Density)')
            ax_wrf_grad.text(0.02, 0.98, f'Corr: {wrf_grad_data["corr"]:.3f}', transform=ax_wrf_grad.transAxes,
                       fontsize=9, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # Rows 1 to n_models: Models (Gradients)
            for model_idx, model_name in enumerate(self.model_names):
                model_grad_data = all_model_gradient_data[model_name][pair_idx]
                row_idx = 1 + model_idx

                ax_model = axes[row_idx, col_gradient]
                # Replace zeros with small value for log scale
                hist_model_log = model_grad_data['hist'].copy()
                hist_model_log[hist_model_log == 0] = vmin_density * 0.1

                im_model = ax_model.imshow(hist_model_log.T, origin='lower', aspect='auto',
                                          extent=extent_grad, cmap='viridis',
                                          norm=LogNorm(vmin=vmin_density, vmax=vmax_density))
                ax_model.set_xlabel(f'|∇{var1_display}|', fontsize=10)
                ax_model.set_ylabel(f'|∇{var2_display}|', fontsize=10)
                ax_model.set_title('', fontsize=11)
                if pair_idx == 0:
                    ax_model.set_ylabel(f'{model_name}\n|∇{var2_display}|', fontsize=10, fontweight='bold')
                plt.colorbar(im_model, ax=ax_model, fraction=0.046, pad=0.04, label='log(Density)')
                ax_model.text(0.02, 0.98, f'Corr: {model_grad_data["corr"]:.3f}', transform=ax_model.transAxes,
                             fontsize=9, verticalalignment='top',
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # Rows n_models+1 to end: Errors (difference in log space for gradients)
            for model_idx, model_name in enumerate(self.model_names):
                model_grad_data = all_model_gradient_data[model_name][pair_idx]
                row_idx = 1 + n_models + model_idx

                # Compute difference in log space
                hist_wrf_safe = wrf_grad_data['hist'].copy()
                hist_model_safe = model_grad_data['hist'].copy()
                # Avoid log(0) by replacing zeros with small value
                hist_wrf_safe[hist_wrf_safe == 0] = vmin_density * 0.1
                hist_model_safe[hist_model_safe == 0] = vmin_density * 0.1

                # Difference in log space: log(model) - log(GT)
                log_diff = np.log10(hist_model_safe) - np.log10(hist_wrf_safe)
                vmax_diff = np.abs(log_diff).max()

                ax_diff = axes[row_idx, col_gradient]
                im_diff = ax_diff.imshow(log_diff.T, origin='lower', aspect='auto',
                                        extent=extent_grad, cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff)
                ax_diff.set_xlabel(f'|∇{var1_display}|', fontsize=10)
                ax_diff.set_ylabel(f'|∇{var2_display}|', fontsize=10)
                ax_diff.set_title('', fontsize=11)
                if pair_idx == 0:
                    ax_diff.set_ylabel(f'{model_name} Diff\n|∇{var2_display}|', fontsize=10, fontweight='bold')
                plt.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04, label='Δ log(Density)')

                rmse_log = np.sqrt(np.mean(log_diff**2))
                corr_diff = model_grad_data['corr'] - wrf_grad_data['corr']
                ax_diff.text(0.02, 0.98, f'RMSE(log): {rmse_log:.3f}\nΔCorr: {corr_diff:+.3f}',
                            transform=ax_diff.transAxes, fontsize=9, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # ===== JOINT DISTRIBUTION PLOTS (RIGHT COLUMN) =====
            # Determine color range for joint distributions
            all_joint_hists = [wrf_joint_data['hist']]
            for model_name in self.model_names:
                all_joint_hists.append(all_model_joint_data[model_name][pair_idx]['hist'])

            # Find min/max for log scale (excluding zeros)
            all_joint_nonzero = [h[h > 0] for h in all_joint_hists if np.any(h > 0)]
            if all_joint_nonzero:
                vmin_joint = min(h.min() for h in all_joint_nonzero)
                vmax_joint = max(h.max() for h in all_joint_nonzero)
            else:
                vmin_joint = 1e-10
                vmax_joint = 1.0

            # Row 0: Ground Truth Joint Distribution
            ax_wrf_joint = axes[0, col_joint]
            hist_wrf_joint_log = wrf_joint_data['hist'].copy()
            hist_wrf_joint_log[hist_wrf_joint_log == 0] = vmin_joint * 0.1

            im_wrf_joint = ax_wrf_joint.imshow(hist_wrf_joint_log.T, origin='lower', aspect='auto',
                                  extent=extent_joint, cmap='viridis',
                                  norm=LogNorm(vmin=vmin_joint, vmax=vmax_joint))
            ax_wrf_joint.set_xlabel(f'{var1_display}', fontsize=10)
            ax_wrf_joint.set_ylabel(f'{var2_display}', fontsize=10)
            ax_wrf_joint.set_title(f'{var1_display}-{var2_display} Joint Dist', fontsize=11, fontweight='bold')
            plt.colorbar(im_wrf_joint, ax=ax_wrf_joint, fraction=0.046, pad=0.04, label='log(Density)')

            # Rows 1 to n_models: Model Joint Distributions
            for model_idx, model_name in enumerate(self.model_names):
                model_joint_data = all_model_joint_data[model_name][pair_idx]
                row_idx = 1 + model_idx

                ax_model_joint = axes[row_idx, col_joint]
                hist_model_joint_log = model_joint_data['hist'].copy()
                hist_model_joint_log[hist_model_joint_log == 0] = vmin_joint * 0.1

                im_model_joint = ax_model_joint.imshow(hist_model_joint_log.T, origin='lower', aspect='auto',
                                          extent=extent_joint, cmap='viridis',
                                          norm=LogNorm(vmin=vmin_joint, vmax=vmax_joint))
                ax_model_joint.set_xlabel(f'{var1_display}', fontsize=10)
                ax_model_joint.set_ylabel(f'{var2_display}', fontsize=10)
                plt.colorbar(im_model_joint, ax=ax_model_joint, fraction=0.046, pad=0.04, label='log(Density)')

            # Rows n_models+1 to end: Joint Distribution Errors
            for model_idx, model_name in enumerate(self.model_names):
                model_joint_data = all_model_joint_data[model_name][pair_idx]
                row_idx = 1 + n_models + model_idx

                # Compute difference in log space
                hist_wrf_joint_safe = wrf_joint_data['hist'].copy()
                hist_model_joint_safe = model_joint_data['hist'].copy()
                hist_wrf_joint_safe[hist_wrf_joint_safe == 0] = vmin_joint * 0.1
                hist_model_joint_safe[hist_model_joint_safe == 0] = vmin_joint * 0.1

                log_diff_joint = np.log10(hist_model_joint_safe) - np.log10(hist_wrf_joint_safe)
                vmax_diff_joint = np.abs(log_diff_joint).max()

                ax_diff_joint = axes[row_idx, col_joint]
                im_diff_joint = ax_diff_joint.imshow(log_diff_joint.T, origin='lower', aspect='auto',
                                        extent=extent_joint, cmap='RdBu_r', vmin=-vmax_diff_joint, vmax=vmax_diff_joint)
                ax_diff_joint.set_xlabel(f'{var1_display}', fontsize=10)
                ax_diff_joint.set_ylabel(f'{var2_display}', fontsize=10)
                plt.colorbar(im_diff_joint, ax=ax_diff_joint, fraction=0.046, pad=0.04, label='Δ log(Density)')

                rmse_log_joint = np.sqrt(np.mean(log_diff_joint**2))
                ax_diff_joint.text(0.02, 0.98, f'RMSE(log): {rmse_log_joint:.3f}',
                            transform=ax_diff_joint.transAxes, fontsize=9, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0, 1, 0.99])
        output_path = self.output_dir / f'gradients_and_joint_distributions_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved combined gradients and joint distributions to {output_path}")

    # =========================================================================
    # NEW ENHANCED FIGURES (with Input, transposed layout, no error maps)
    # =========================================================================

    def create_spatial_comparison_enhanced(self, results, split_name):
        """
        Enhanced spatial comparison: variables as ROWS, sources as COLUMNS.
        Columns: [Input, Ground Truth, Model1, Model2, ...]
        No error maps. RMSE and Bias shown as text on each prediction panel.
        """
        logger.info("Creating enhanced spatial comparison (transposed, with input)...")

        predictions_dict = results['predictions']
        targets = results['targets']
        inputs_arr = results.get('inputs')
        metrics = results['metrics']

        n_models = len(self.model_names)
        n_vars = len(self.var_names)

        # Build input variable mapping
        input_map = self._build_input_var_mapping() if inputs_arr is not None else {}

        # Layout: rows = variables, cols = [Input, GT, Model1, Model2, ...]
        has_input_col = inputs_arr is not None and len(input_map) > 0
        n_cols = (1 if has_input_col else 0) + 1 + n_models  # Input + GT + models
        col_offset = 1 if has_input_col else 0  # GT column index
        col_gt = col_offset
        col_model_start = col_gt + 1

        fig = plt.figure(figsize=(4.5 * n_cols, 4 * n_vars))
        gs = gridspec.GridSpec(n_vars, n_cols, figure=fig, hspace=0.35, wspace=0.3)

        fig.suptitle(f'Spatial Comparison (Enhanced) - {split_name} ({self._get_title_suffix()})',
                     fontsize=16, fontweight='bold', y=0.998)

        # Column headers
        col_labels = []
        if has_input_col:
            col_labels.append('Input')
        col_labels.append('Ground Truth')
        col_labels += self.model_names

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            var_full_name = self.var_full_names.get(var_name, var_name)
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            # ---- Ground Truth ----
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]
            target_field = self.denormalize(target_field, var_name)

            vmin_gt = float(target_field.min())
            vmax_gt = float(target_field.max())

            # ---- Input field ----
            inp_is_3d = False
            if has_input_col and var_name in input_map:
                info = input_map[var_name]
                inp_is_3d = info['is_3d']
                lvl = info['use_level'] if info['use_level'] is not None else self.selected_level_idx
                if inp_is_3d:
                    inp_field_raw = inputs_arr[0, info['start_idx'] + lvl, :, :]
                else:
                    inp_field_raw = inputs_arr[0, info['start_idx'], :, :]
                inp_field = self._denormalize_input(inp_field_raw, info['input_var'])
            else:
                inp_field = None

            # GT and all model predictions share the GT-derived color range.
            # For 3D variables the Input panel uses its own independent color range
            # (the input is at a coarser resolution and may span a different value range).
            # For 2D variables the input also uses the GT range.

            # Plot Input column
            if has_input_col:
                ax_in = fig.add_subplot(gs[var_idx, 0])
                if inp_field is not None:
                    vmin_in = float(inp_field.min()) if inp_is_3d else vmin_gt
                    vmax_in = float(inp_field.max()) if inp_is_3d else vmax_gt
                    im_in = ax_in.imshow(inp_field, cmap='viridis', aspect='auto',
                                         vmin=vmin_in, vmax=vmax_in, origin='lower')
                    plt.colorbar(im_in, ax=ax_in, fraction=0.046, pad=0.04)
                else:
                    ax_in.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax_in.transAxes)
                if var_idx == 0:
                    ax_in.set_title('Input', fontsize=11, fontweight='bold')
                ax_in.set_ylabel(f'{var_full_name}', fontsize=10, fontweight='bold')
                ax_in.set_xticks([])
                ax_in.set_yticks([])

            # Plot Ground Truth column
            ax_gt = fig.add_subplot(gs[var_idx, col_gt])
            im_gt = ax_gt.imshow(target_field, cmap='viridis', aspect='auto',
                                  vmin=vmin_gt, vmax=vmax_gt, origin='lower')
            if var_idx == 0:
                ax_gt.set_title('Ground Truth', fontsize=11, fontweight='bold')
            if not has_input_col:
                ax_gt.set_ylabel(f'{var_full_name}', fontsize=10, fontweight='bold')
            ax_gt.set_xticks([])
            ax_gt.set_yticks([])
            plt.colorbar(im_gt, ax=ax_gt, fraction=0.046, pad=0.04)

            # Plot each model
            for model_idx, model_name in enumerate(self.model_names):
                predictions = predictions_dict[model_name]
                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]
                pred_field = self.denormalize(pred_field, var_name)

                vmin_pred = vmin_gt
                vmax_pred = vmax_gt

                ax_pred = fig.add_subplot(gs[var_idx, col_model_start + model_idx])
                im_pred = ax_pred.imshow(pred_field, cmap='viridis', aspect='auto',
                                          vmin=vmin_pred, vmax=vmax_pred, origin='lower')
                if var_idx == 0:
                    ax_pred.set_title(model_name, fontsize=11, fontweight='bold')
                ax_pred.set_xticks([])
                ax_pred.set_yticks([])
                plt.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04)

                # Add RMSE and Bias text
                if var_name in metrics.get(model_name, {}):
                    m = metrics[model_name][var_name]
                    txt = f"RMSE: {m['rmse']:.3f}\nBias: {m['bias']:.3f}"
                    ax_pred.text(0.02, 0.98, txt, transform=ax_pred.transAxes,
                                 fontsize=9, verticalalignment='top',
                                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout(rect=[0, 0, 1, 0.997])
        output_path = self.output_dir / f'spatial_comparison_enhanced_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved enhanced spatial comparison to {output_path}")

    def create_power_spectra_with_input(self, results, split_name):
        """Power spectra comparison including the input field spectrum."""
        logger.info("Creating power spectra with input...")

        predictions_dict = results['predictions']
        targets = results['targets']
        inputs_arr = results.get('inputs')

        input_map = self._build_input_var_mapping() if inputs_arr is not None else {}

        n_vars = len(self.var_names)
        fig, axes = plt.subplots(1, n_vars, figsize=(6 * n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Power Spectra (with Input) - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1
            ax = axes[var_idx]

            # Ground truth spectrum
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]
            target_field = self.denormalize(target_field, var_name)
            k_target, spec_target = self.compute_power_spectrum_2d_isotropic(target_field)
            valid_target = ~np.isnan(spec_target) & (spec_target > 0)
            ax.loglog(k_target[valid_target], spec_target[valid_target],
                      'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

            # Input spectrum
            if inputs_arr is not None and var_name in input_map:
                info = input_map[var_name]
                lvl = info['use_level'] if info['use_level'] is not None else self.selected_level_idx
                if info['is_3d']:
                    inp_field_raw = inputs_arr[0, info['start_idx'] + lvl, :, :]
                else:
                    inp_field_raw = inputs_arr[0, info['start_idx'], :, :]
                inp_field = self._denormalize_input(inp_field_raw, info['input_var'])
                k_inp, spec_inp = self.compute_power_spectrum_2d_isotropic(inp_field)
                valid_inp = ~np.isnan(spec_inp) & (spec_inp > 0)
                ax.loglog(k_inp[valid_inp], spec_inp[valid_inp],
                          'k--', label='Input', linewidth=2, alpha=0.7)

            # Model spectra
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]
                pred_field = self.denormalize(pred_field, var_name)
                k_pred, spec_pred = self.compute_power_spectrum_2d_isotropic(pred_field)
                valid_pred = ~np.isnan(spec_pred) & (spec_pred > 0)
                ax.loglog(k_pred[valid_pred], spec_pred[valid_pred],
                          '--', label=model_name, linewidth=2, alpha=0.8,
                          color=self.model_colors[model_name])

            ax.set_xlabel('Wavenumber', fontsize=11)
            ax.set_ylabel('Power Spectrum', fontsize=11)
            ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
            if var_idx == 0:
                ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3, which='both')

            # Spectral error metrics
            metrics_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]
                pred_field = self.denormalize(pred_field, var_name)
                _, spec_pred = self.compute_power_spectrum_2d_isotropic(pred_field)
                valid_mask = (~np.isnan(spec_target)) & (~np.isnan(spec_pred)) & (spec_target > 0) & (spec_pred > 0)
                if valid_mask.sum() > 0:
                    log_t = np.log10(spec_target[valid_mask])
                    log_p = np.log10(spec_pred[valid_mask])
                    spectral_error = np.sqrt(np.mean((log_p - log_t) ** 2)) / (np.std(log_t) + 1e-10)
                    metrics_lines.append(f'{model_name}: {spectral_error:.3f}')

            if metrics_lines:
                ax.text(0.02, 0.02, 'Spectral Error:\n' + '\n'.join(metrics_lines),
                        transform=ax.transAxes, fontsize=9, verticalalignment='bottom',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'power_spectra_with_input_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved power spectra with input to {output_path}")

    def create_distribution_plots_with_input(self, results, split_name):
        """Distribution plots including the input field distribution."""
        logger.info("Creating distribution plots with input...")

        predictions_dict = results['predictions']
        targets = results['targets']
        inputs_arr = results.get('inputs')

        input_map = self._build_input_var_mapping() if inputs_arr is not None else {}

        n_vars = len(self.var_names)
        fig, axes = plt.subplots(1, n_vars, figsize=(6 * n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Distributions (with Input) - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1
            ax = axes[var_idx]

            # Ground truth distribution
            if is_3d:
                target_data = targets[:, channel_idx + self.selected_level_idx, :, :]
            else:
                target_data = targets[:, channel_idx, :, :]
            target_data_flat = self.denormalize(target_data, var_name).flatten()

            p10 = np.percentile(target_data_flat, 10)
            p90 = np.percentile(target_data_flat, 90)

            hist_target, bins = np.histogram(target_data_flat, bins=100, density=True)
            bin_centers = (bins[1:] + bins[:-1]) / 2
            valid = hist_target > 0
            ax.semilogy(bin_centers[valid], hist_target[valid],
                        'k-', label='Ground Truth', linewidth=2.5, alpha=0.9)

            # Input distribution
            if inputs_arr is not None and var_name in input_map:
                info = input_map[var_name]
                lvl = info['use_level'] if info['use_level'] is not None else self.selected_level_idx
                if info['is_3d']:
                    inp_data = inputs_arr[:, info['start_idx'] + lvl, :, :]
                else:
                    inp_data = inputs_arr[:, info['start_idx'], :, :]
                inp_data_flat = self._denormalize_input(inp_data, info['input_var']).flatten()
                hist_inp, _ = np.histogram(inp_data_flat, bins=bins, density=True)
                valid_inp = hist_inp > 0
                ax.semilogy(bin_centers[valid_inp], hist_inp[valid_inp],
                            'k--', label='Input', linewidth=2, alpha=0.7)

            # Model distributions
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]
                pred_data_flat = self.denormalize(pred_data, var_name).flatten()
                hist_pred, _ = np.histogram(pred_data_flat, bins=bins, density=True)
                valid_pred = hist_pred > 0
                ax.semilogy(bin_centers[valid_pred], hist_pred[valid_pred],
                            '--', label=model_name, linewidth=2, alpha=0.8,
                            color=self.model_colors[model_name])

            ax.set_xlabel(f'{var_name} Value', fontsize=11)
            ax.set_ylabel('log(PDF)', fontsize=11)
            ax.set_title(f'{var_name} - Distribution', fontsize=12, fontweight='bold')
            if var_idx == 0:
                ax.legend(fontsize=9, loc='upper left', framealpha=0.9)
            ax.grid(True, alpha=0.3)
            ax.axvline(p10, color='gray', linestyle=':', alpha=0.5, linewidth=1)
            ax.axvline(p90, color='gray', linestyle=':', alpha=0.5, linewidth=1)

            # K-S statistics
            from scipy.stats import ks_2samp
            ks_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                if is_3d:
                    pred_data = predictions[:, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_data = predictions[:, channel_idx, :, :]
                pred_data_flat = self.denormalize(pred_data, var_name).flatten()
                ks_stat, _ = ks_2samp(target_data_flat, pred_data_flat)
                ks_lines.append(f'{model_name}: {ks_stat:.3f}')
            ax.text(0.98, 0.98, 'K-S Statistic:\n' + '\n'.join(ks_lines),
                    transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'distributions_with_input_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved distributions with input to {output_path}")

    def create_cross_variable_gradients_no_error(self, results, split_name):
        """
        Gradients and joint distributions WITHOUT error rows.
        RMSE (log-space) is shown as text on each model prediction panel.
        Layout: 1 GT row + n_models prediction rows (no error rows).
        """
        logger.info("Creating gradient and joint distribution plots (no error rows)...")

        predictions_dict = results['predictions']
        targets = results['targets']
        n_models = len(self.model_names)

        # Build variable index map
        var_indices = {}
        var_is_3d = {}
        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1
            var_indices[var_name] = channel_idx
            var_is_3d[var_name] = is_3d
            channel_idx += num_channels

        # Build variable pairs (same logic as create_cross_variable_gradients)
        pair_info = []
        if 'T2' in var_indices:
            t2_idx = var_indices['T2']
            if 'Q2' in var_indices:
                pair_info.append(('T2', 'Q2', t2_idx, var_indices['Q2'], 'T2', 'Q2'))
            elif 'RH2' in var_indices:
                pair_info.append(('T2', 'RH2', t2_idx, var_indices['RH2'], 'T2', 'RH2'))
            elif 'RH' in var_indices and var_is_3d['RH']:
                rh_idx = var_indices['RH'] + self.selected_level_idx
                pair_info.append(('T2', 'RH', t2_idx, rh_idx, 'T2', f'RH[L{self.selected_level_idx}]'))
        if 'U10' in var_indices and 'V10' in var_indices:
            pair_info.append(('U10', 'V10', var_indices['U10'], var_indices['V10'], 'U10', 'V10'))
        elif 'U' in var_indices and 'V' in var_indices and var_is_3d['U'] and var_is_3d['V']:
            u_idx = var_indices['U'] + self.selected_level_idx
            v_idx = var_indices['V'] + self.selected_level_idx
            pair_info.append(('U', 'V', u_idx, v_idx,
                              f'U[L{self.selected_level_idx}]', f'V[L{self.selected_level_idx}]'))

        if not pair_info:
            logger.warning("No suitable variable pairs found for gradient analysis (no error variant)")
            return

        n_pairs = len(pair_info)
        n_rows = 1 + n_models  # GT row + model rows (no error rows)
        n_cols = n_pairs * 2

        width_per_col = 4.5
        height_per_row = 4 if n_rows <= 4 else 3.5

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(width_per_col * n_cols, height_per_row * n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = axes.reshape(1, 1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle(f'Cross-Variable Gradients and Joint Distributions (No Error) - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        # Collect gradient and joint distribution data
        all_wrf_gradient_data = []
        all_model_gradient_data = {name: [] for name in self.model_names}
        all_wrf_joint_data = []
        all_model_joint_data = {name: [] for name in self.model_names}

        for pair_idx, (var1_base, var2_base, var1_idx, var2_idx, var1_display, var2_display) in enumerate(pair_info):
            target_var1 = self.denormalize(targets[0, var1_idx, :, :], var1_base)
            target_var2 = self.denormalize(targets[0, var2_idx, :, :], var2_base)

            # Gradient data
            gy1, gx1 = np.gradient(target_var1)
            gy2, gx2 = np.gradient(target_var2)
            gm1 = np.sqrt(gx1 ** 2 + gy1 ** 2).flatten()
            gm2 = np.sqrt(gx2 ** 2 + gy2 ** 2).flatten()

            thr1 = np.percentile(gm1, 95) * 0.01
            thr2 = np.percentile(gm2, 95) * 0.01
            mask = (gm1 > thr1) & (gm2 > thr2)
            gm1_f = gm1[mask]
            gm2_f = gm2[mask]

            var1_min, var1_max = gm1_f.min(), np.percentile(gm1_f, 99)
            var2_min, var2_max = gm2_f.min(), np.percentile(gm2_f, 99)
            bins_v1 = np.linspace(var1_min, var1_max, 50)
            bins_v2 = np.linspace(var2_min, var2_max, 50)

            hist_wrf, _, _ = np.histogram2d(gm1_f, gm2_f, bins=[bins_v1, bins_v2], density=True)
            corr_wrf = np.corrcoef(gm1_f, gm2_f)[0, 1]
            all_wrf_gradient_data.append({
                'hist': hist_wrf, 'corr': corr_wrf,
                'extent': [var1_min, var1_max, var2_min, var2_max],
                'var1_display': var1_display, 'var2_display': var2_display
            })

            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                pv1 = self.denormalize(predictions[0, var1_idx, :, :], var1_base)
                pv2 = self.denormalize(predictions[0, var2_idx, :, :], var2_base)
                gy1p, gx1p = np.gradient(pv1)
                gy2p, gx2p = np.gradient(pv2)
                gm1p = np.sqrt(gx1p ** 2 + gy1p ** 2).flatten()[mask]
                gm2p = np.sqrt(gx2p ** 2 + gy2p ** 2).flatten()[mask]
                hist_m, _, _ = np.histogram2d(gm1p, gm2p, bins=[bins_v1, bins_v2], density=True)
                corr_m = np.corrcoef(gm1p, gm2p)[0, 1]
                all_model_gradient_data[model_name].append({'hist': hist_m, 'corr': corr_m})

            # Joint distribution data
            wv1 = self.denormalize(targets[:, var1_idx, :, :], var1_base).flatten()
            wv2 = self.denormalize(targets[:, var2_idx, :, :], var2_base).flatten()
            v1b = np.linspace(wv1.min(), wv1.max(), 80)
            v2b = np.linspace(wv2.min(), wv2.max(), 80)
            hist_wj, _, _ = np.histogram2d(wv1, wv2, bins=[v1b, v2b], density=True)
            all_wrf_joint_data.append({
                'hist': hist_wj, 'bins': [v1b, v2b],
                'extent': [v1b[0], v1b[-1], v2b[0], v2b[-1]],
                'var1_display': var1_display, 'var2_display': var2_display
            })
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                mv1 = self.denormalize(predictions[:, var1_idx, :, :], var1_base).flatten()
                mv2 = self.denormalize(predictions[:, var2_idx, :, :], var2_base).flatten()
                hist_mj, _, _ = np.histogram2d(mv1, mv2, bins=[v1b, v2b], density=True)
                all_model_joint_data[model_name].append({'hist': hist_mj})

        # ---- Plotting ----
        from matplotlib.colors import LogNorm

        for pair_idx in range(n_pairs):
            col_grad = pair_idx * 2
            col_joint = pair_idx * 2 + 1

            wrf_gd = all_wrf_gradient_data[pair_idx]
            wrf_jd = all_wrf_joint_data[pair_idx]
            v1d = wrf_gd['var1_display']
            v2d = wrf_gd['var2_display']
            ext_g = wrf_gd['extent']
            ext_j = wrf_jd['extent']

            # Color ranges
            all_hg = [wrf_gd['hist']] + [all_model_gradient_data[n][pair_idx]['hist'] for n in self.model_names]
            nz_g = [h[h > 0] for h in all_hg if np.any(h > 0)]
            vmin_g = min(h.min() for h in nz_g) if nz_g else 1e-10
            vmax_g = max(h.max() for h in nz_g) if nz_g else 1.0

            all_hj = [wrf_jd['hist']] + [all_model_joint_data[n][pair_idx]['hist'] for n in self.model_names]
            nz_j = [h[h > 0] for h in all_hj if np.any(h > 0)]
            vmin_j = min(h.min() for h in nz_j) if nz_j else 1e-10
            vmax_j = max(h.max() for h in nz_j) if nz_j else 1.0

            # --- GT row ---
            # Gradient GT
            ax_g = axes[0, col_grad]
            hg = wrf_gd['hist'].copy()
            hg[hg == 0] = vmin_g * 0.1
            im_g = ax_g.imshow(hg.T, origin='lower', aspect='auto', extent=ext_g,
                                cmap='viridis', norm=LogNorm(vmin=vmin_g, vmax=vmax_g))
            ax_g.set_title(f'{v1d}-{v2d} Gradients', fontsize=11, fontweight='bold')
            if pair_idx == 0:
                ax_g.set_ylabel(f'Ground Truth\n|∇{v2d}|', fontsize=10, fontweight='bold')
            ax_g.set_xlabel(f'|∇{v1d}|', fontsize=10)
            plt.colorbar(im_g, ax=ax_g, fraction=0.046, pad=0.04, label='log(Density)')
            ax_g.text(0.02, 0.98, f'Corr: {wrf_gd["corr"]:.3f}', transform=ax_g.transAxes,
                      fontsize=9, verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # Joint GT
            ax_j = axes[0, col_joint]
            hj = wrf_jd['hist'].copy()
            hj[hj == 0] = vmin_j * 0.1
            im_j = ax_j.imshow(hj.T, origin='lower', aspect='auto', extent=ext_j,
                                cmap='viridis', norm=LogNorm(vmin=vmin_j, vmax=vmax_j))
            ax_j.set_title(f'{v1d}-{v2d} Joint Dist', fontsize=11, fontweight='bold')
            ax_j.set_xlabel(f'{v1d}', fontsize=10)
            ax_j.set_ylabel(f'{v2d}', fontsize=10)
            plt.colorbar(im_j, ax=ax_j, fraction=0.046, pad=0.04, label='log(Density)')

            # --- Model rows ---
            for model_idx, model_name in enumerate(self.model_names):
                row = 1 + model_idx
                mg = all_model_gradient_data[model_name][pair_idx]
                mj = all_model_joint_data[model_name][pair_idx]

                # Compute log-space RMSE vs GT for gradient
                hg_wrf_safe = wrf_gd['hist'].copy()
                hg_m_safe = mg['hist'].copy()
                hg_wrf_safe[hg_wrf_safe == 0] = vmin_g * 0.1
                hg_m_safe[hg_m_safe == 0] = vmin_g * 0.1
                rmse_log_g = np.sqrt(np.mean((np.log10(hg_m_safe) - np.log10(hg_wrf_safe)) ** 2))

                # Gradient model
                ax_gm = axes[row, col_grad]
                hgm = mg['hist'].copy()
                hgm[hgm == 0] = vmin_g * 0.1
                im_gm = ax_gm.imshow(hgm.T, origin='lower', aspect='auto', extent=ext_g,
                                     cmap='viridis', norm=LogNorm(vmin=vmin_g, vmax=vmax_g))
                if pair_idx == 0:
                    ax_gm.set_ylabel(f'{model_name}\n|∇{v2d}|', fontsize=10, fontweight='bold')
                ax_gm.set_xlabel(f'|∇{v1d}|', fontsize=10)
                plt.colorbar(im_gm, ax=ax_gm, fraction=0.046, pad=0.04, label='log(Density)')
                ax_gm.text(0.02, 0.98,
                           f'Corr: {mg["corr"]:.3f}\nRMSE(log): {rmse_log_g:.3f}',
                           transform=ax_gm.transAxes, fontsize=9, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

                # Compute log-space RMSE vs GT for joint dist
                hj_wrf_safe = wrf_jd['hist'].copy()
                hj_m_safe = mj['hist'].copy()
                hj_wrf_safe[hj_wrf_safe == 0] = vmin_j * 0.1
                hj_m_safe[hj_m_safe == 0] = vmin_j * 0.1
                rmse_log_j = np.sqrt(np.mean((np.log10(hj_m_safe) - np.log10(hj_wrf_safe)) ** 2))

                # Joint model
                ax_jm = axes[row, col_joint]
                hjm = mj['hist'].copy()
                hjm[hjm == 0] = vmin_j * 0.1
                im_jm = ax_jm.imshow(hjm.T, origin='lower', aspect='auto', extent=ext_j,
                                     cmap='viridis', norm=LogNorm(vmin=vmin_j, vmax=vmax_j))
                ax_jm.set_xlabel(f'{v1d}', fontsize=10)
                ax_jm.set_ylabel(f'{v2d}', fontsize=10)
                plt.colorbar(im_jm, ax=ax_jm, fraction=0.046, pad=0.04, label='log(Density)')
                ax_jm.text(0.02, 0.98, f'RMSE(log): {rmse_log_j:.3f}',
                           transform=ax_jm.transAxes, fontsize=9, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0, 1, 0.99])
        output_path = self.output_dir / f'gradients_joint_no_error_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved gradients/joint distributions (no error) to {output_path}")

    def create_vertical_profiles_with_input(self, results, split_name):
        """Vertical profiles including the input field profile for 3D variables."""
        logger.info("Creating vertical profiles with input...")

        predictions_dict = results['predictions']
        targets = results['targets']
        inputs_arr = results.get('inputs')

        input_map = self._build_input_var_mapping() if inputs_arr is not None else {}

        # Find 3D variables
        var_3d_info = []
        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1
            if is_3d:
                var_3d_info.append({'name': var_name, 'start_idx': channel_idx, 'num_levels': num_channels})
            channel_idx += num_channels

        if not var_3d_info:
            logger.warning("No 3D variables found for vertical profile analysis (with input)")
            return

        n_vars = len(var_3d_info)
        fig, axes = plt.subplots(1, n_vars, figsize=(6 * n_vars, 6))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Vertical Profiles (with Input) - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        for var_idx, var_info in enumerate(var_3d_info):
            var_name = var_info['name']
            var_full_name = self.var_full_names.get(var_name, var_name)
            start_idx = var_info['start_idx']
            num_levels = var_info['num_levels']
            ax = axes[var_idx]

            pressure_levels = self.pressure_levels[:num_levels]

            # Ground truth profile
            target_3d = targets[0, start_idx:start_idx + num_levels, :, :]
            target_3d_dn = np.stack([self.denormalize(target_3d[lev], var_name) for lev in range(num_levels)])
            gt_medians = [np.median(target_3d_dn[lev]) for lev in range(num_levels)]
            gt_p5 = [np.percentile(target_3d_dn[lev], 5) for lev in range(num_levels)]
            gt_p25 = [np.percentile(target_3d_dn[lev], 25) for lev in range(num_levels)]
            gt_p75 = [np.percentile(target_3d_dn[lev], 75) for lev in range(num_levels)]
            gt_p95 = [np.percentile(target_3d_dn[lev], 95) for lev in range(num_levels)]

            ax.plot(gt_medians, pressure_levels, 'k-', linewidth=2, label='Ground Truth', alpha=0.8)
            ax.plot(gt_medians, pressure_levels, 'ko', markersize=6, alpha=0.8)
            for lev in range(num_levels):
                p = pressure_levels[lev]
                ax.plot([gt_p5[lev], gt_p95[lev]], [p, p], 'k-', linewidth=1, alpha=0.5)
                ax.plot([gt_p25[lev], gt_p75[lev]], [p, p], 'k-', linewidth=3, alpha=0.7)

            # Input profile (if available and this var has a matching input)
            if inputs_arr is not None and var_name in input_map:
                info = input_map[var_name]
                if info['is_3d'] and info['use_level'] is None:
                    # 3D input: extract all levels
                    inp_num_levels = min(num_levels, inputs_arr.shape[1] - info['start_idx'])
                    inp_3d = inputs_arr[0, info['start_idx']:info['start_idx'] + inp_num_levels, :, :]
                    inp_3d_dn = np.stack([self._denormalize_input(inp_3d[lev], info['input_var']) for lev in range(inp_num_levels)])
                    inp_medians = [np.median(inp_3d_dn[lev]) for lev in range(inp_num_levels)]
                    inp_p5 = [np.percentile(inp_3d_dn[lev], 5) for lev in range(inp_num_levels)]
                    inp_p25 = [np.percentile(inp_3d_dn[lev], 25) for lev in range(inp_num_levels)]
                    inp_p75 = [np.percentile(inp_3d_dn[lev], 75) for lev in range(inp_num_levels)]
                    inp_p95 = [np.percentile(inp_3d_dn[lev], 95) for lev in range(inp_num_levels)]
                    inp_pressure = pressure_levels[:inp_num_levels]

                    ax.plot(inp_medians, inp_pressure, 'k--', linewidth=2, label='Input', alpha=0.7)
                    ax.plot(inp_medians, inp_pressure, 'k^', markersize=5, alpha=0.7)
                    for lev in range(inp_num_levels):
                        p = inp_pressure[lev]
                        ax.plot([inp_p5[lev], inp_p95[lev]], [p, p], 'k--', linewidth=1, alpha=0.4)
                        ax.plot([inp_p25[lev], inp_p75[lev]], [p, p], 'k--', linewidth=3, alpha=0.5)

            # Model profiles
            profile_rmse_lines = []
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                pred_3d = predictions[0, start_idx:start_idx + num_levels, :, :]
                pred_3d_dn = np.stack([self.denormalize(pred_3d[lev], var_name) for lev in range(num_levels)])
                color = self.model_colors[model_name]

                model_medians = [np.median(pred_3d_dn[lev]) for lev in range(num_levels)]
                model_p5 = [np.percentile(pred_3d_dn[lev], 5) for lev in range(num_levels)]
                model_p25 = [np.percentile(pred_3d_dn[lev], 25) for lev in range(num_levels)]
                model_p75 = [np.percentile(pred_3d_dn[lev], 75) for lev in range(num_levels)]
                model_p95 = [np.percentile(pred_3d_dn[lev], 95) for lev in range(num_levels)]

                profile_rmse = np.sqrt(np.mean((np.array(model_medians) - np.array(gt_medians)) ** 2))
                ax.plot(model_medians, pressure_levels, '-', color=color, linewidth=2,
                        label=model_name, alpha=0.8)
                ax.plot(model_medians, pressure_levels, 'o', color=color, markersize=6, alpha=0.8)
                for lev in range(num_levels):
                    p = pressure_levels[lev]
                    ax.plot([model_p5[lev], model_p95[lev]], [p, p], '-', color=color, linewidth=1, alpha=0.4)
                    ax.plot([model_p25[lev], model_p75[lev]], [p, p], '-', color=color, linewidth=3, alpha=0.6)
                profile_rmse_lines.append(f'{model_name}: {profile_rmse:.3f}')

            ax.set_xlabel(f'{var_full_name}', fontsize=11)
            ax.set_ylabel('Pressure (hPa)', fontsize=11)
            ax.set_title(f'{var_full_name}', fontsize=12, fontweight='bold')
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3, axis='y')
            if var_idx == 0:
                ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.text(0.02, 0.02, 'Profile RMSE:\n' + '\n'.join(profile_rmse_lines),
                    transform=ax.transAxes, fontsize=8, verticalalignment='bottom',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0, 1, 0.99])
        output_path = self.output_dir / f'vertical_profiles_with_input_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved vertical profiles with input to {output_path}")

    def create_multivariable_correlation_matrices(self, results, split_name):
        """Create spatial correlation matrices between all variable pairs"""
        logger.info("Creating multi-variable correlation matrices...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_models = len(self.model_names)

        # Extract all variables at selected level
        var_data_wrf = []
        var_data_models = {name: [] for name in self.model_names}
        var_labels = []

        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            if is_3d:
                # Use selected level
                target_data = self.denormalize(
                    targets[:, channel_idx + self.selected_level_idx, :, :],
                    var_name
                ).flatten()
                var_data_wrf.append(target_data)
                var_labels.append(f'{var_name}[L{self.selected_level_idx}]')

                for model_name in self.model_names:
                    pred_data = self.denormalize(
                        predictions_dict[model_name][:, channel_idx + self.selected_level_idx, :, :],
                        var_name
                    ).flatten()
                    var_data_models[model_name].append(pred_data)
            else:
                # 2D variable
                target_data = self.denormalize(
                    targets[:, channel_idx, :, :],
                    var_name
                ).flatten()
                var_data_wrf.append(target_data)
                var_labels.append(var_name)

                for model_name in self.model_names:
                    pred_data = self.denormalize(
                        predictions_dict[model_name][:, channel_idx, :, :],
                        var_name
                    ).flatten()
                    var_data_models[model_name].append(pred_data)

            channel_idx += num_channels

        n_vars = len(var_labels)

        # Compute correlation matrices
        corr_wrf = np.corrcoef(var_data_wrf)
        corr_models = {}
        for model_name in self.model_names:
            corr_models[model_name] = np.corrcoef(var_data_models[model_name])

        # Create figure: single row with GT | Model1 | Model2 | ... | Error1 | Error2 | ...
        # Layout: 1 row, (1 + n_models + n_models) columns
        n_cols = 1 + n_models + n_models
        fig, axes = plt.subplots(1, n_cols, figsize=(6*n_cols, 6))

        if n_cols == 1:
            axes = [axes]
        else:
            axes = axes.reshape(1, -1)[0]

        fig.suptitle(f'Multi-Variable Correlation Matrices with Differences - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        # Column 0: Ground Truth
        ax_wrf = axes[0]
        im = ax_wrf.imshow(corr_wrf, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax_wrf.set_title('Ground Truth', fontsize=12, fontweight='bold')
        ax_wrf.set_xticks(np.arange(n_vars))
        ax_wrf.set_yticks(np.arange(n_vars))
        ax_wrf.set_xticklabels(var_labels, rotation=45, ha='right', fontsize=9)
        ax_wrf.set_yticklabels(var_labels, fontsize=9)
        plt.colorbar(im, ax=ax_wrf, fraction=0.046, pad=0.04, label='Correlation')

        # Add correlation values as text
        for i in range(n_vars):
            for j in range(n_vars):
                ax_wrf.text(j, i, f'{corr_wrf[i, j]:.2f}',
                           ha="center", va="center",
                           color="black" if abs(corr_wrf[i, j]) < 0.5 else "white",
                           fontsize=7)

        # Columns 1 to n_models: Model predictions
        for model_idx, model_name in enumerate(self.model_names):
            col_idx = 1 + model_idx
            ax_model = axes[col_idx]
            im = ax_model.imshow(corr_models[model_name], cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
            ax_model.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax_model.set_xticks(np.arange(n_vars))
            ax_model.set_yticks(np.arange(n_vars))
            ax_model.set_xticklabels(var_labels, rotation=45, ha='right', fontsize=9)
            ax_model.set_yticklabels(var_labels, fontsize=9)
            plt.colorbar(im, ax=ax_model, fraction=0.046, pad=0.04, label='Correlation')

            # Add correlation values as text
            for i in range(n_vars):
                for j in range(n_vars):
                    ax_model.text(j, i, f'{corr_models[model_name][i, j]:.2f}',
                                 ha="center", va="center",
                                 color="black" if abs(corr_models[model_name][i, j]) < 0.5 else "white",
                                 fontsize=7)

        # Columns n_models+1 to end: Differences
        for model_idx, model_name in enumerate(self.model_names):
            col_idx = 1 + n_models + model_idx
            ax_diff = axes[col_idx]
            corr_diff = corr_models[model_name] - corr_wrf
            vmax_diff = max(abs(corr_diff.min()), abs(corr_diff.max()))
            im_diff = ax_diff.imshow(corr_diff, cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff, aspect='auto')
            ax_diff.set_title(f'{model_name}\nDifference', fontsize=12, fontweight='bold')
            ax_diff.set_xticks(np.arange(n_vars))
            ax_diff.set_yticks(np.arange(n_vars))
            ax_diff.set_xticklabels(var_labels, rotation=45, ha='right', fontsize=9)
            ax_diff.set_yticklabels(var_labels, fontsize=9)
            plt.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04, label='Δ Correlation')

            # Add difference values as text
            for i in range(n_vars):
                for j in range(n_vars):
                    ax_diff.text(j, i, f'{corr_diff[i, j]:+.2f}',
                                ha="center", va="center",
                                color="black" if abs(corr_diff[i, j]) < 0.3 else "white",
                                fontsize=7)

            # Compute matrix difference metrics
            rmse_corr = np.sqrt(np.mean(corr_diff**2))
            mae_corr = np.mean(np.abs(corr_diff))
            max_abs_diff = np.max(np.abs(corr_diff))

            # Add metrics text to difference plot
            ax_diff.text(0.02, 0.98, f'RMSE: {rmse_corr:.3f}\nMAE: {mae_corr:.3f}\nMax|Δ|: {max_abs_diff:.3f}',
                        transform=ax_diff.transAxes, fontsize=9,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        output_path = self.output_dir / f'multivariable_correlations_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved multi-variable correlation matrices to {output_path}")

    def create_joint_distributions(self, results, split_name):
        """Create 2D joint distribution histograms for key variable pairs"""
        logger.info("Creating joint distribution plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        # Find variable indices for key pairs
        var_indices = {}
        var_is_3d = {}
        channel_idx = 0
        for var in self.output_vars:
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            var_indices[var_name] = channel_idx
            var_is_3d[var_name] = is_3d
            channel_idx += num_channels

        # Define variable pairs for joint distributions
        pair_info = []  # Store (var1_name, var2_name, var1_idx, var2_idx, display_name1, display_name2)

        # Try T2 with humidity
        if 'T2' in var_indices:
            t2_idx = var_indices['T2']

            # Try 2D humidity first
            if 'Q2' in var_indices:
                q2_idx = var_indices['Q2']
                pair_info.append(('T2', 'Q2', t2_idx, q2_idx, 'T2', 'Q2'))
            elif 'RH2' in var_indices:
                rh2_idx = var_indices['RH2']
                pair_info.append(('T2', 'RH2', t2_idx, rh2_idx, 'T2', 'RH2'))
            elif 'RH' in var_indices and var_is_3d['RH']:
                # Use 3D RH at selected level
                rh_idx = var_indices['RH'] + self.selected_level_idx
                pair_info.append(('T2', 'RH', t2_idx, rh_idx, 'T2', f'RH[L{self.selected_level_idx}]'))

        # Try U-V winds
        if 'U10' in var_indices and 'V10' in var_indices:
            pair_info.append(('U10', 'V10', var_indices['U10'], var_indices['V10'], 'U10', 'V10'))
        elif 'U' in var_indices and 'V' in var_indices and var_is_3d['U'] and var_is_3d['V']:
            # Use 3D U,V at selected level
            u_idx = var_indices['U'] + self.selected_level_idx
            v_idx = var_indices['V'] + self.selected_level_idx
            pair_info.append(('U', 'V', u_idx, v_idx, f'U[L{self.selected_level_idx}]', f'V[L{self.selected_level_idx}]'))

        if not pair_info:
            logger.warning("No suitable variable pairs found for joint distribution analysis")
            return

        n_models = len(self.model_names)
        n_pairs = len(pair_info)

        # Create figure: 1 row GT + n_models rows + n_models error rows × n_pairs columns
        # Layout: GT | Model1 | Model2 | ... | Error1 | Error2 | ...
        n_rows = 1 + n_models + n_models

        # Calculate adaptive figure size
        width_per_col = 5 if n_pairs <= 2 else 4
        height_per_row = 4 if n_rows <= 4 else 3.5

        fig, axes = plt.subplots(n_rows, n_pairs,
                                figsize=(width_per_col*n_pairs, height_per_row*n_rows))

        if n_rows == 1 and n_pairs == 1:
            axes = axes.reshape(1, 1)
        elif n_pairs == 1:
            axes = axes.reshape(-1, 1)
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle(f'Joint Distributions with Differences - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold', y=0.995)

        # Collect all data first
        all_wrf_joint = []
        all_model_joint = {name: [] for name in self.model_names}

        for pair_idx, (var1_base, var2_base, var1_idx, var2_idx, var1_display, var2_display) in enumerate(pair_info):
            # Extract and denormalize WRF data
            wrf_var1 = self.denormalize(targets[:, var1_idx, :, :], var1_base).flatten()
            wrf_var2 = self.denormalize(targets[:, var2_idx, :, :], var2_base).flatten()

            # Determine common bins for all plots
            n_bins = 80
            var1_bins = np.linspace(wrf_var1.min(), wrf_var1.max(), n_bins)
            var2_bins = np.linspace(wrf_var2.min(), wrf_var2.max(), n_bins)

            # Compute WRF histogram once
            hist_wrf, _, _ = np.histogram2d(wrf_var1, wrf_var2, bins=[var1_bins, var2_bins], density=True)

            all_wrf_joint.append({
                'hist': hist_wrf,
                'bins': [var1_bins, var2_bins],
                'extent': [var1_bins[0], var1_bins[-1], var2_bins[0], var2_bins[-1]],
                'var1_display': var1_display,
                'var2_display': var2_display
            })

            # Compute model histograms
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]
                model_var1 = self.denormalize(predictions[:, var1_idx, :, :], var1_base).flatten()
                model_var2 = self.denormalize(predictions[:, var2_idx, :, :], var2_base).flatten()

                hist_model, _, _ = np.histogram2d(model_var1, model_var2, bins=[var1_bins, var2_bins], density=True)

                all_model_joint[model_name].append({
                    'hist': hist_model
                })

        # Now plot: Row 0 = Ground Truth, Rows 1-n_models = Models, Rows n_models+1-end = Errors
        for pair_idx in range(n_pairs):
            from matplotlib.colors import LogNorm

            wrf_data = all_wrf_joint[pair_idx]
            var1_display = wrf_data['var1_display']
            var2_display = wrf_data['var2_display']
            extent = wrf_data['extent']

            # Determine color range from all data (log scale)
            all_hists = [wrf_data['hist']]
            for model_name in self.model_names:
                all_hists.append(all_model_joint[model_name][pair_idx]['hist'])

            # Find min/max for log scale (excluding zeros)
            all_nonzero = [h[h > 0] for h in all_hists if np.any(h > 0)]
            if all_nonzero:
                vmin_density = min(h.min() for h in all_nonzero)
                vmax_density = max(h.max() for h in all_nonzero)
            else:
                vmin_density = 1e-10
                vmax_density = 1.0

            # Row 0: Ground Truth
            ax_wrf = axes[0, pair_idx]
            # Replace zeros with small value for log scale
            hist_wrf_log = wrf_data['hist'].copy()
            hist_wrf_log[hist_wrf_log == 0] = vmin_density * 0.1

            im_wrf = ax_wrf.imshow(hist_wrf_log.T, origin='lower', aspect='auto',
                                  extent=extent, cmap='viridis',
                                  norm=LogNorm(vmin=vmin_density, vmax=vmax_density))
            ax_wrf.set_xlabel(f'{var1_display}', fontsize=10)
            ax_wrf.set_ylabel(f'{var2_display}', fontsize=10)
            ax_wrf.set_title(f'{var1_display}-{var2_display}', fontsize=11, fontweight='bold')
            if pair_idx == 0:
                ax_wrf.set_ylabel(f'Ground Truth\n{var2_display}', fontsize=10, fontweight='bold')
            plt.colorbar(im_wrf, ax=ax_wrf, fraction=0.046, pad=0.04, label='log(Density)')

            # Rows 1 to n_models: Models
            for model_idx, model_name in enumerate(self.model_names):
                model_data = all_model_joint[model_name][pair_idx]
                row_idx = 1 + model_idx

                ax_model = axes[row_idx, pair_idx]
                # Replace zeros with small value for log scale
                hist_model_log = model_data['hist'].copy()
                hist_model_log[hist_model_log == 0] = vmin_density * 0.1

                im_model = ax_model.imshow(hist_model_log.T, origin='lower', aspect='auto',
                                          extent=extent, cmap='viridis',
                                          norm=LogNorm(vmin=vmin_density, vmax=vmax_density))
                ax_model.set_xlabel(f'{var1_display}', fontsize=10)
                ax_model.set_ylabel(f'{var2_display}', fontsize=10)
                ax_model.set_title('', fontsize=11)
                if pair_idx == 0:
                    ax_model.set_ylabel(f'{model_name}\n{var2_display}', fontsize=10, fontweight='bold')
                plt.colorbar(im_model, ax=ax_model, fraction=0.046, pad=0.04, label='log(Density)')

            # Rows n_models+1 to end: Errors (difference in log space)
            for model_idx, model_name in enumerate(self.model_names):
                model_data = all_model_joint[model_name][pair_idx]
                row_idx = 1 + n_models + model_idx

                # Compute difference in log space
                hist_wrf_safe = wrf_data['hist'].copy()
                hist_model_safe = model_data['hist'].copy()
                # Avoid log(0) by replacing zeros with small value
                hist_wrf_safe[hist_wrf_safe == 0] = vmin_density * 0.1
                hist_model_safe[hist_model_safe == 0] = vmin_density * 0.1

                # Difference in log space: log(model) - log(GT)
                log_diff = np.log10(hist_model_safe) - np.log10(hist_wrf_safe)
                vmax_diff = np.abs(log_diff).max()

                ax_diff = axes[row_idx, pair_idx]
                im_diff = ax_diff.imshow(log_diff.T, origin='lower', aspect='auto',
                                        extent=extent, cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff)
                ax_diff.set_xlabel(f'{var1_display}', fontsize=10)
                ax_diff.set_ylabel(f'{var2_display}', fontsize=10)
                ax_diff.set_title('', fontsize=11)
                if pair_idx == 0:
                    ax_diff.set_ylabel(f'{model_name} Diff\n{var2_display}', fontsize=10, fontweight='bold')
                plt.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04, label='Δ log(Density)')

                # Compute metrics in log space
                rmse_log = np.sqrt(np.mean(log_diff**2))

                # Also compute chi-square distance in original space for reference
                hist_wrf_norm = wrf_data['hist'] / (wrf_data['hist'].sum() + 1e-10)
                hist_model_norm = model_data['hist'] / (model_data['hist'].sum() + 1e-10)
                chi2 = np.sum((hist_wrf_norm - hist_model_norm)**2 / (hist_wrf_norm + hist_model_norm + 1e-10))

                ax_diff.text(0.02, 0.98, f'RMSE(log): {rmse_log:.3f}\nχ² dist: {chi2:.3f}',
                            transform=ax_diff.transAxes, fontsize=9,
                            verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout(rect=[0, 0, 1, 0.99])
        output_path = self.output_dir / f'joint_distributions_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved joint distributions to {output_path}")

    def create_gradient_magnitude_distributions(self, results, split_name):
        """Create gradient magnitude distribution plots for each variable"""
        logger.info("Creating gradient magnitude distribution plots...")

        predictions_dict = results['predictions']
        targets = results['targets']

        n_vars = len(self.var_names)
        n_models = len(self.model_names)

        # Create figure
        fig, axes = plt.subplots(1, n_vars, figsize=(6*n_vars, 5))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Gradient Magnitude Distributions - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            ax = axes[var_idx]

            # Extract target
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)

            # Compute gradient magnitude for target
            grad_y_target, grad_x_target = np.gradient(target_field)
            grad_mag_target = np.sqrt(grad_x_target**2 + grad_y_target**2)
            grad_mag_target_flat = grad_mag_target.flatten()

            # Remove zeros for better visualization
            grad_mag_target_nonzero = grad_mag_target_flat[grad_mag_target_flat > 0]

            # Plot target distribution
            hist_target, bins = np.histogram(grad_mag_target_nonzero, bins=100, density=True)
            bin_centers = (bins[1:] + bins[:-1]) / 2

            # Plot on log scale
            valid_target = hist_target > 0
            ax.semilogy(bin_centers[valid_target], hist_target[valid_target],
                       'k-', label='WRF', linewidth=2.5, alpha=0.9)

            # Plot each model
            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)

                # Compute gradient magnitude
                grad_y_pred, grad_x_pred = np.gradient(pred_field)
                grad_mag_pred = np.sqrt(grad_x_pred**2 + grad_y_pred**2)
                grad_mag_pred_flat = grad_mag_pred.flatten()

                # Remove zeros
                grad_mag_pred_nonzero = grad_mag_pred_flat[grad_mag_pred_flat > 0]

                # Plot distribution
                hist_pred, _ = np.histogram(grad_mag_pred_nonzero, bins=bins, density=True)
                valid_pred = hist_pred > 0
                ax.semilogy(bin_centers[valid_pred], hist_pred[valid_pred],
                           '--', label=model_name, linewidth=2, alpha=0.8,
                           color=self.model_colors[model_name])

            ax.set_xlabel(f'|∇{var_name}|', fontsize=11)
            ax.set_ylabel('log(PDF)', fontsize=11)
            ax.set_title(f'{var_name} Gradient Magnitude', fontsize=12, fontweight='bold')
            if var_idx == 0:
                ax.legend(fontsize=9, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3)

            # Compute EMD (Earth Mover's Distance) for model comparison
            from scipy.stats import wasserstein_distance

            stats_lines = []

            for model_name in self.model_names:
                predictions = predictions_dict[model_name]

                if is_3d:
                    pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                else:
                    pred_field = predictions[0, channel_idx, :, :]

                pred_field = self.denormalize(pred_field, var_name)

                grad_y_pred, grad_x_pred = np.gradient(pred_field)
                grad_mag_pred = np.sqrt(grad_x_pred**2 + grad_y_pred**2)
                grad_mag_pred_nonzero = grad_mag_pred.flatten()[grad_mag_pred.flatten() > 0]

                # Wasserstein distance (Earth Mover's Distance) - lower is better
                # Measures the "cost" to transform one distribution into another
                wasserstein_dist = wasserstein_distance(grad_mag_target_nonzero, grad_mag_pred_nonzero)

                stats_lines.append(f'{model_name}: {wasserstein_dist:.3f}')

            stats_text = 'EMD:\n' + '\n'.join(stats_lines)
            ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
                   fontsize=8, verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'gradient_magnitude_distributions_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved gradient magnitude distributions to {output_path}")

    def create_time_series_plots(self, time_series_data, split_name):
        """
        Create time series plots showing ground truth and model predictions over time
        Detects temporal gaps (>2 hours) and creates separate figures for each continuous period
        """
        logger.info("Creating time series plots...")

        timestamps = time_series_data['timestamps']
        if len(timestamps) == 0:
            logger.warning("No timestamps available for time series plots")
            return

        # Sort timestamps and detect gaps
        timestamps_df = pd.DataFrame({'datetime': timestamps, 'original_idx': range(len(timestamps))})
        timestamps_df = timestamps_df.sort_values('datetime').reset_index(drop=True)

        # Detect gaps of more than 2 hours
        time_diffs = timestamps_df['datetime'].diff()
        gap_threshold = pd.Timedelta(hours=2)
        gap_mask = time_diffs > gap_threshold

        # Assign period IDs based on gaps
        period_ids = gap_mask.cumsum()
        timestamps_df['period_id'] = period_ids

        # Group by period
        periods = []
        for period_id in timestamps_df['period_id'].unique():
            period_data = timestamps_df[timestamps_df['period_id'] == period_id]
            period_start = period_data['datetime'].min()
            period_end = period_data['datetime'].max()
            period_name = f"{period_start.strftime('%Y-%m-%d_%H%M')}_to_{period_end.strftime('%Y-%m-%d_%H%M')}"
            periods.append({
                'id': period_id,
                'name': period_name,
                'indices': period_data['original_idx'].tolist(),
                'timestamps': period_data['datetime'].tolist(),
                'start': period_start,
                'end': period_end,
                'count': len(period_data)
            })

        logger.info(f"Found {len(periods)} continuous time periods:")
        for p in periods:
            duration = p['end'] - p['start']
            logger.info(f"  Period {p['id']}: {p['start']} to {p['end']} ({p['count']} samples, {duration})")

        # Create a figure for each continuous period
        for period in periods:
            period_indices = period['indices']
            period_timestamps = period['timestamps']
            period_name = period['name']

            # Extract data for this period
            n_vars = len(self.output_vars)
            fig, axes = plt.subplots(n_vars, 1, figsize=(16, 4*n_vars))
            if n_vars == 1:
                axes = [axes]

            fig.suptitle(f'Time Series Analysis - {split_name}\n{period["start"].strftime("%Y-%m-%d %H:%M")} to {period["end"].strftime("%Y-%m-%d %H:%M")} ({period["count"]} samples)',
                        fontsize=16, fontweight='bold', y=0.995)

            for var_idx, var in enumerate(self.output_vars):
                var_name = var['name']
                var_full_name = self.var_full_names.get(var_name, var_name)
                ax = axes[var_idx]

                # Extract ground truth data for this period
                gt_mean = [time_series_data['ground_truth'][var_name]['mean'][i] for i in period_indices]

                # Plot ground truth mean
                ax.plot(period_timestamps, gt_mean, 'k-', label='WRF (Ground Truth)',
                       linewidth=2.5, alpha=0.9, zorder=10)

                # Plot each model
                for model_idx, model_name in enumerate(self.model_names):
                    model_mean = [time_series_data['models'][model_name][var_name]['mean'][i] for i in period_indices]

                    color = self.model_colors[model_name]
                    ax.plot(period_timestamps, model_mean, '--', label=model_name,
                           linewidth=2, alpha=0.8, color=color, zorder=8-model_idx)

                # Formatting
                ax.set_ylabel(f'{var_full_name}\n(Spatial Mean)', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=10, loc='best', framealpha=0.9, ncol=min(4, len(self.model_names)+1))

                # Format x-axis
                import matplotlib.dates as mdates
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
                ax.xaxis.set_major_locator(mdates.AutoDateLocator())
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

                # Add RMSE comparison text
                rmse_lines = []
                for model_name in self.model_names:
                    model_mean_full = [time_series_data['models'][model_name][var_name]['mean'][i] for i in period_indices]
                    rmse = np.sqrt(np.mean((np.array(model_mean_full) - np.array(gt_mean))**2))
                    rmse_lines.append(f'{model_name}: {rmse:.4f}')

                rmse_text = 'Temporal RMSE:\n' + '\n'.join(rmse_lines)
                ax.text(0.02, 0.98, rmse_text, transform=ax.transAxes,
                       fontsize=9, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # Add common x-label
            axes[-1].set_xlabel('Date and Time', fontsize=12, fontweight='bold')

            plt.tight_layout()
            output_path = self.output_dir / f'time_series_{split_name}_{period_name}.png'
            plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
            plt.close()
            logger.info(f"Saved time series plot for period {period['id']} to {output_path}")

    def create_bias_by_landuse_boxplot(self, results, split_name):
        """Create boxplot of mean error (bias) per land use index for all models"""
        logger.info("Creating bias by land use boxplot...")

        # Extract base split name (remove _level_X suffix if present)
        base_split_name = split_name.rsplit('_level_', 1)[0] if '_level_' in split_name else split_name

        predictions_dict = results['predictions']
        targets = results['targets']
        lu_index = results.get('lu_index')

        if lu_index is None:
            logger.warning("LU_INDEX data not available, skipping bias by land use plot")
            return

        # Debug: Check LU_INDEX data (before denormalization)
        logger.info(f"LU_INDEX shape: {lu_index.shape}")
        logger.info(f"LU_INDEX (normalized) min: {np.min(lu_index)}, max: {np.max(lu_index)}")

        # Denormalize LU_INDEX (it's stored as normalized data)
        # LU_INDEX uses standard normalization: (x - mean) / std
        if self.norm_params and 'input' in self.norm_params:
            lu_norm_params = self.norm_params['input'].get('static_LU_INDEX')
            if lu_norm_params:
                lu_mean = lu_norm_params['mean']
                lu_std = lu_norm_params['std']
                lu_index = lu_index * lu_std + lu_mean  # Denormalize
                logger.info(f"Denormalized LU_INDEX: min={np.min(lu_index)}, max={np.max(lu_index)}")
            else:
                logger.warning("Could not find normalization params for static_LU_INDEX, using raw values")
        else:
            logger.warning("Normalization params not available, using raw LU_INDEX values")

        # Round to nearest integer since land use indices are discrete
        lu_index = np.round(lu_index).astype(int)
        logger.info(f"LU_INDEX unique values: {np.unique(lu_index)[:20]}")  # Show first 20 unique values

        # Apply spatial transformation to LU_INDEX if needed (to match target/prediction shape)
        # Check if predictions were spatially transformed
        sample_pred = list(predictions_dict.values())[0]  # Get first model's predictions
        pred_shape = sample_pred.shape[2:]  # (H, W)
        lu_shape = lu_index.shape  # (H, W)

        if pred_shape != lu_shape:
            logger.info(f"Spatial transform needed: LU_INDEX {lu_shape} -> predictions {pred_shape}")
            # Get spatial transform for this split (use base split name without level suffix)
            spatial_transform = self._get_spatial_transform(base_split_name)
            if spatial_transform is not None:
                # Apply the same transformation to LU_INDEX
                lu_index_tensor = torch.from_numpy(lu_index).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
                lu_index_transformed = spatial_transform.transform_target(lu_index_tensor)
                lu_index = lu_index_transformed[0, 0].cpu().numpy()
                # Round again after interpolation
                lu_index = np.round(lu_index).astype(int)
                logger.info(f"Transformed LU_INDEX to shape: {lu_index.shape}")

        # Land use labels mapping (using the provided color scheme to derive names)
        lu_labels = {
            1: 'Evergreen Needleleaf Forest',
            2: 'Evergreen Broadleaf Forest',
            3: 'Deciduous Needleleaf Forest',
            4: 'Deciduous Broadleaf Forest',
            5: 'Mixed Forests',
            6: 'Closed Shrublands',
            7: 'Open Shrublands',
            8: 'Woody Savannas',
            9: 'Savannas',
            10: 'Grasslands',
            11: 'Permanent Wetlands',
            12: 'Croplands',
            13: 'Urban and Built-up',
            14: 'Cropland/Natural Vegetation Mosaic',
            15: 'Snow and Ice',
            16: 'Barren or Sparsely Vegetated',
            17: 'Water (oceans)',
            18: 'Wooded Tundra',
            19: 'Mixed Tundra',
            20: 'Barren Tundra',
            21: 'Lake',
            31: 'Compact High-rise',
            32: 'Compact Midrise',
            33: 'Compact Low-rise',
            34: 'Open High-rise',
            35: 'Open Midrise',
            36: 'Open Low-rise',
            37: 'Lightweight Low-rise',
            38: 'Large Low-rise',
            39: 'Sparsely Built',
            40: 'Heavy Industry',
        }

        # Get unique land use indices present in the data
        unique_lu = np.unique(lu_index[~np.isnan(lu_index)]).astype(int)
        unique_lu = sorted([lu for lu in unique_lu if lu in lu_labels])

        if len(unique_lu) == 0:
            logger.warning("No valid land use indices found, skipping bias by land use plot")
            return

        # Calculate bias (prediction - target) for each variable
        n_vars = len(self.var_names)

        # Create subplots for each variable
        fig, axes = plt.subplots(n_vars, 1, figsize=(max(12, len(unique_lu) * 0.8), 5 * n_vars))
        if n_vars == 1:
            axes = [axes]

        fig.suptitle(f'Mean Error (Bias) by Land Use - {split_name} ({self._get_title_suffix()})',
                     fontsize=14, fontweight='bold')

        channel_idx = 0
        for var_idx, var in enumerate(self.output_vars):
            var_name = var['name']
            is_3d = var.get('is_3d', False)
            num_channels = self.levels if is_3d else 1

            ax = axes[var_idx]

            # Extract target for this variable
            if is_3d:
                target_field = targets[0, channel_idx + self.selected_level_idx, :, :]
            else:
                target_field = targets[0, channel_idx, :, :]

            target_field = self.denormalize(target_field, var_name)

            # Prepare data for boxplot
            boxplot_data = []
            positions = []
            labels = []

            for lu_idx in unique_lu:
                # Create mask for this land use type
                lu_mask = (lu_index == lu_idx)

                # Collect bias data for each model at this land use
                model_biases = []

                for model_name in self.model_names:
                    predictions = predictions_dict[model_name]

                    # Extract prediction for this variable
                    if is_3d:
                        pred_field = predictions[0, channel_idx + self.selected_level_idx, :, :]
                    else:
                        pred_field = predictions[0, channel_idx, :, :]

                    pred_field = self.denormalize(pred_field, var_name)

                    # Calculate bias (prediction - target)
                    bias = pred_field - target_field

                    # Extract bias values for this land use type
                    bias_values = bias[lu_mask]

                    if len(bias_values) > 0:
                        model_biases.append(bias_values)
                    else:
                        model_biases.append(np.array([]))

                # Only add if at least one model has data
                if any(len(b) > 0 for b in model_biases):
                    boxplot_data.append(model_biases)
                    labels.append(lu_labels[lu_idx])

            if len(boxplot_data) == 0:
                ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
                continue

            # Flatten the data structure for boxplot
            # boxplot_data is a list of [model1_data, model2_data, ...] for each LU type
            # We need to create grouped boxplots

            # Positions for boxplots
            n_lu_types = len(boxplot_data)
            n_models = len(self.model_names)
            width = 0.8 / n_models
            base_positions = np.arange(n_lu_types)

            # Create boxplots for each model
            bp_list = []
            for model_idx, model_name in enumerate(self.model_names):
                # Extract data for this model across all LU types
                model_data = [boxplot_data[lu_idx][model_idx] for lu_idx in range(n_lu_types)]

                # Filter out empty arrays
                model_data_filtered = []
                model_positions = []
                for i, data in enumerate(model_data):
                    if len(data) > 0:
                        model_data_filtered.append(data)
                        model_positions.append(base_positions[i] + (model_idx - n_models/2 + 0.5) * width)

                if len(model_data_filtered) > 0:
                    bp = ax.boxplot(model_data_filtered, positions=model_positions, widths=width,
                                   patch_artist=True, showfliers=False,
                                   boxprops=dict(facecolor=self.model_colors[model_name], alpha=0.7),
                                   medianprops=dict(color='black', linewidth=1.5),
                                   whiskerprops=dict(color=self.model_colors[model_name]),
                                   capprops=dict(color=self.model_colors[model_name]))
                    bp_list.append(bp)

            # Add horizontal line at y=0
            ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

            # Set labels and title
            ax.set_xticks(base_positions)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
            ax.set_ylabel(f'Mean Error ({var_name})', fontsize=11, fontweight='bold')
            ax.set_title(f'{var_name}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

            # Add legend
            if var_idx == 0:
                legend_handles = [plt.Rectangle((0, 0), 1, 1, fc=self.model_colors[name], alpha=0.7)
                                 for name in self.model_names]
                ax.legend(legend_handles, self.model_names, loc='upper right', fontsize=9, framealpha=0.9)

            channel_idx += num_channels

        plt.tight_layout()
        output_path = self.output_dir / f'bias_by_landuse_{split_name}.png'
        plt.savefig(output_path, dpi=self._save_dpi(plt.gcf()), bbox_inches='tight')
        plt.close()
        logger.info(f"Saved bias by land use plot to {output_path}")

    def compute_comprehensive_metrics(self, results, split_name):
        """Compute comprehensive metrics from all analyses for JSON output"""
        logger.info("Computing comprehensive metrics for JSON...")

        predictions_dict = results['predictions']
        targets = results['targets']

        comprehensive_metrics = {
            'split': split_name,
            'selected_level': int(self.selected_level_idx),
            'selected_sample': int(self.selected_sample_idx) if self.selected_sample_idx is not None else None,
            'sample_mode': self.sample_selection_mode,
            'models': {}
        }

        # For each model
        for model_name in self.model_names:
            model_metrics = {'variables': {}}

            channel_idx = 0
            for var in self.output_vars:
                var_name = var['name']
                is_3d = var.get('is_3d', False)
                num_channels = self.levels if is_3d else 1

                # Extract data
                if is_3d:
                    target_data = targets[:, channel_idx + self.selected_level_idx, :, :]
                    pred_data = predictions_dict[model_name][:, channel_idx + self.selected_level_idx, :, :]
                else:
                    target_data = targets[:, channel_idx, :, :]
                    pred_data = predictions_dict[model_name][:, channel_idx, :, :]

                # Denormalize
                target_data = self.denormalize(target_data, var_name)
                pred_data = self.denormalize(pred_data, var_name)

                var_metrics = {}

                # Basic metrics (already computed)
                if var_name in results['metrics'][model_name]:
                    var_metrics['basic'] = results['metrics'][model_name][var_name]

                # Distribution metrics
                target_flat = target_data.flatten()
                pred_flat = pred_data.flatten()

                # Calculate thresholds for extremes (5th and 95th percentiles)
                p5 = float(np.percentile(target_flat, 5))
                p95 = float(np.percentile(target_flat, 95))

                # Define extreme conditions based on ground truth thresholds
                true_extremes = (target_flat <= p5) | (target_flat >= p95)
                # Use min/max of thresholds to classify model predictions
                pred_extremes = (pred_flat <= p5) | (pred_flat >= p95)

                # Calculate CSI components
                hits = np.sum(true_extremes & pred_extremes)  # True positives
                misses = np.sum(true_extremes & ~pred_extremes)  # False negatives
                false_alarms = np.sum(~true_extremes & pred_extremes)  # False positives

                # Critical Success Index (CSI) = hits / (hits + misses + false_alarms)
                csi = float(hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0)

                # Also calculate recall and precision for reference
                total_extremes = np.sum(true_extremes)
                recall = float(hits / total_extremes if total_extremes > 0 else 0)
                precision = float(hits / (hits + false_alarms) if (hits + false_alarms) > 0 else 0)

                var_metrics['distribution'] = {
                    'p5': p5,
                    'p95': p95,
                    'csi_extremes': csi,
                    'recall_extremes': recall,
                    'precision_extremes': precision,
                    'mean_target': float(np.mean(target_flat)),
                    'std_target': float(np.std(target_flat)),
                    'mean_pred': float(np.mean(pred_flat)),
                    'std_pred': float(np.std(pred_flat)),
                }

                # Calibration metrics
                # Spread vs Error
                h, w = pred_data.shape[1], pred_data.shape[2]
                patch_size = 30
                rmse_points = []
                std_points = []

                for i in range(0, h - patch_size, patch_size):
                    for j in range(0, w - patch_size, patch_size):
                        pred_patch = pred_data[:, i:i+patch_size, j:j+patch_size]
                        target_patch = target_data[:, i:i+patch_size, j:j+patch_size]

                        rmse = np.sqrt(np.mean((pred_patch - target_patch)**2))
                        std = np.std(pred_patch)

                        rmse_points.append(float(rmse))
                        std_points.append(float(std))

                var_metrics['calibration'] = {
                    'rmse_std_correlation': float(np.corrcoef(rmse_points, std_points)[0, 1]),
                    'mean_spatial_rmse': float(np.mean(rmse_points)),
                    'mean_spatial_std': float(np.mean(std_points)),
                }

                # Spatial autocorrelation metrics
                field_centered = target_data[0] - np.mean(target_data[0])
                fft = np.fft.fft2(field_centered)
                power = np.abs(fft)**2
                autocorr_target = np.fft.ifft2(power).real
                autocorr_target = np.fft.fftshift(autocorr_target)
                autocorr_target = autocorr_target / (autocorr_target.max() + 1e-10)

                field_centered_pred = pred_data[0] - np.mean(pred_data[0])
                fft_pred = np.fft.fft2(field_centered_pred)
                power_pred = np.abs(fft_pred)**2
                autocorr_pred = np.fft.ifft2(power_pred).real
                autocorr_pred = np.fft.fftshift(autocorr_pred)
                autocorr_pred = autocorr_pred / (autocorr_pred.max() + 1e-10)

                # Get center slice
                center_y = autocorr_target.shape[0] // 2
                autocorr_target_slice = autocorr_target[center_y, :]
                autocorr_pred_slice = autocorr_pred[center_y, :]

                # Correlation of autocorrelation functions
                autocorr_correlation = float(np.corrcoef(autocorr_target_slice, autocorr_pred_slice)[0, 1])

                var_metrics['spatial_structure'] = {
                    'autocorrelation_correlation': autocorr_correlation
                }

                model_metrics['variables'][var_name] = var_metrics
                channel_idx += num_channels

            comprehensive_metrics['models'][model_name] = model_metrics

        return comprehensive_metrics

    def export_metrics_to_csv(self, all_results):
        """
        Export per-level and overall metrics to CSV files

        Args:
            all_results: Dict mapping split_name -> results dict
        """
        import pandas as pd

        logger.info("Exporting metrics to CSV files...")

        # Prepare data structures
        # We'll create one sheet per level + one for overall
        level_data = {i: [] for i in range(self.levels)}
        overall_data = []

        for split_name, results in all_results.items():
            metrics = results['metrics']

            # Process each model
            for model_name in self.model_names:
                model_metrics = metrics[model_name]

                # Process each variable
                channel_idx = 0
                for var in self.output_vars:
                    var_name = var['name']
                    is_3d = var.get('is_3d', False)
                    num_channels = self.levels if is_3d else 1

                    if var_name not in model_metrics:
                        channel_idx += num_channels
                        continue

                    var_metrics = model_metrics[var_name]

                    if is_3d:
                        # Per-level metrics
                        for level_idx in range(self.levels):
                            # Compute per-level metrics
                            targets = results['targets'][:, channel_idx + level_idx, :, :]
                            preds = results['predictions'][model_name][:, channel_idx + level_idx, :, :]

                            # Denormalize
                            targets_denorm = self.denormalize(targets, var_name)
                            preds_denorm = self.denormalize(preds, var_name)

                            # Calculate metrics
                            mae = np.mean(np.abs(preds_denorm - targets_denorm))
                            rmse = np.sqrt(np.mean((preds_denorm - targets_denorm)**2))

                            # R2
                            ss_res = np.sum((targets_denorm - preds_denorm)**2)
                            ss_tot = np.sum((targets_denorm - np.mean(targets_denorm))**2)
                            r2 = 1 - (ss_res / (ss_tot + 1e-10))

                            # CSI (Critical Success Index) for extremes
                            target_flat = targets_denorm.flatten()
                            pred_flat = preds_denorm.flatten()
                            p5 = np.percentile(target_flat, 5)
                            p95 = np.percentile(target_flat, 95)
                            true_extremes = (target_flat <= p5) | (target_flat >= p95)
                            pred_extremes = (pred_flat <= p5) | (pred_flat >= p95)
                            hits = np.sum(true_extremes & pred_extremes)
                            misses = np.sum(true_extremes & ~pred_extremes)
                            false_alarms = np.sum(~true_extremes & pred_extremes)
                            csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0

                            level_data[level_idx].append({
                                'Split': split_name,
                                'Model': model_name,
                                'Variable': var_name,
                                'MAE': mae,
                                'RMSE': rmse,
                                'R2': r2,
                                'CSI': csi
                            })

                        # Overall: Average metrics across all levels
                        mae_sum = 0
                        rmse_sum = 0
                        r2_sum = 0
                        csi_sum = 0

                        for level_idx in range(self.levels):
                            targets_level = results['targets'][:, channel_idx + level_idx, :, :]
                            preds_level = results['predictions'][model_name][:, channel_idx + level_idx, :, :]
                            targets_denorm = self.denormalize(targets_level, var_name)
                            preds_denorm = self.denormalize(preds_level, var_name)

                            mae_sum += np.mean(np.abs(preds_denorm - targets_denorm))
                            rmse_sum += np.sqrt(np.mean((preds_denorm - targets_denorm)**2))

                            ss_res = np.sum((targets_denorm - preds_denorm)**2)
                            ss_tot = np.sum((targets_denorm - np.mean(targets_denorm))**2)
                            r2_sum += 1 - (ss_res / (ss_tot + 1e-10))

                            # CSI
                            target_flat = targets_denorm.flatten()
                            pred_flat = preds_denorm.flatten()
                            p5 = np.percentile(target_flat, 5)
                            p95 = np.percentile(target_flat, 95)
                            true_extremes = (target_flat <= p5) | (target_flat >= p95)
                            pred_extremes = (pred_flat <= p5) | (pred_flat >= p95)
                            hits = np.sum(true_extremes & pred_extremes)
                            misses = np.sum(true_extremes & ~pred_extremes)
                            false_alarms = np.sum(~true_extremes & pred_extremes)
                            csi_sum += hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0

                        # Average across all levels
                        mae = mae_sum / self.levels
                        rmse = rmse_sum / self.levels
                        r2 = r2_sum / self.levels
                        csi = csi_sum / self.levels

                        overall_data.append({
                            'Split': split_name,
                            'Model': model_name,
                            'Variable': var_name,
                            'MAE': mae,
                            'RMSE': rmse,
                            'R2': r2,
                            'CSI': csi
                        })
                    else:
                        # 2D variable - only in level 0 and overall
                        targets = results['targets'][:, channel_idx, :, :]
                        preds = results['predictions'][model_name][:, channel_idx, :, :]

                        targets_denorm = self.denormalize(targets, var_name)
                        preds_denorm = self.denormalize(preds, var_name)

                        mae = np.mean(np.abs(preds_denorm - targets_denorm))
                        rmse = np.sqrt(np.mean((preds_denorm - targets_denorm)**2))
                        ss_res = np.sum((targets_denorm - preds_denorm)**2)
                        ss_tot = np.sum((targets_denorm - np.mean(targets_denorm))**2)
                        r2 = 1 - (ss_res / (ss_tot + 1e-10))

                        # CSI
                        target_flat = targets_denorm.flatten()
                        pred_flat = preds_denorm.flatten()
                        p5 = np.percentile(target_flat, 5)
                        p95 = np.percentile(target_flat, 95)
                        true_extremes = (target_flat <= p5) | (target_flat >= p95)
                        pred_extremes = (pred_flat <= p5) | (pred_flat >= p95)
                        hits = np.sum(true_extremes & pred_extremes)
                        misses = np.sum(true_extremes & ~pred_extremes)
                        false_alarms = np.sum(~true_extremes & pred_extremes)
                        csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0

                        # Add to level 0
                        level_data[0].append({
                            'Split': split_name,
                            'Model': model_name,
                            'Variable': var_name,
                            'MAE': mae,
                            'RMSE': rmse,
                            'R2': r2,
                            'CSI': csi
                        })

                        # Add to overall
                        overall_data.append({
                            'Split': split_name,
                            'Model': model_name,
                            'Variable': var_name,
                            'MAE': mae,
                            'RMSE': rmse,
                            'R2': r2,
                            'CSI': csi
                        })

                    channel_idx += num_channels

        # Export to Excel with multiple sheets
        output_path = self.output_dir / 'metrics_by_level.xlsx'

        def create_pivot_structure(data, sheet_title):
            """
            Create pivot structure with:
            - Rows: Model -> Metric (MAE, RMSE, R²)
            - Columns: Split -> Variable
            """
            if not data:
                return None

            df = pd.DataFrame(data)

            # Create multi-index for rows: (Model, Metric)
            # Create multi-index for columns: (Split, Variable)

            # We need to reshape the data
            # Current: Split, Model, Variable, MAE, RMSE, R2
            # Target: Index=(Model, Metric), Columns=(Split, Variable), Values=metric_value

            # Melt the metrics into long format
            df_long = df.melt(
                id_vars=['Split', 'Model', 'Variable'],
                value_vars=['MAE', 'RMSE', 'R2', 'CSI'],
                var_name='Metric',
                value_name='Value'
            )

            # Create the pivot table
            pivot = df_long.pivot_table(
                index=['Model', 'Metric'],
                columns=['Split', 'Variable'],
                values='Value',
                aggfunc='first'
            )

            # Sort splits and variables in desired order
            # Get unique splits and variables
            splits = df['Split'].unique()
            variables = df['Variable'].unique()

            # Reorder columns if they exist
            try:
                # Create new column order
                new_columns = []
                for split in sorted(splits):
                    for var in variables:
                        if (split, var) in pivot.columns:
                            new_columns.append((split, var))

                if new_columns:
                    pivot = pivot[new_columns]
            except:
                pass  # Keep original order if reordering fails

            # Sort metrics in order: MAE, RMSE, R2, CSI
            metric_order = ['MAE', 'RMSE', 'R2', 'CSI']
            pivot = pivot.reindex(metric_order, level=1)

            # Rename R2 to R² for display
            pivot = pivot.rename(index={'R2': 'R²'}, level=1)

            return pivot

        def apply_bold_to_best_values(workbook, sheet_name, pivot_df):
            """
            Apply bold formatting to best metric values for each variable
            Best = lowest MAE/RMSE, highest R²
            """
            from openpyxl.styles import Font

            sheet = workbook[sheet_name]

            # Find header rows (multi-level columns)
            # Row 1: Split names, Row 2: Variable names
            # Starting from row 3 are the data rows

            # Get the data area (skip the multi-index columns)
            # Multi-index has 2 columns (Model, Metric)
            index_cols = 2

            # Iterate through each metric type
            for metric_name in ['MAE', 'RMSE', 'R²', 'CSI']:
                # Find all rows for this metric
                metric_rows = []
                for idx, (model, metric) in enumerate(pivot_df.index):
                    if metric == metric_name:
                        # Excel row = pandas row index + 2 (header) + 1 (1-indexed)
                        metric_rows.append(idx + 3)

                # For each variable column, find and bold the best value
                for col_idx in range(len(pivot_df.columns)):
                    excel_col = col_idx + index_cols + 1  # Account for index columns

                    # Extract values for this column and metric
                    values = []
                    row_indices = []
                    for row_offset in metric_rows:
                        cell = sheet.cell(row=row_offset, column=excel_col)
                        if cell.value is not None and not isinstance(cell.value, str):
                            try:
                                values.append(float(cell.value))
                                row_indices.append(row_offset)
                            except (ValueError, TypeError):
                                pass

                    if not values:
                        continue

                    # Find best value (lowest for MAE/RMSE, highest for R²/CSI)
                    if metric_name in ['MAE', 'RMSE']:
                        best_idx = np.argmin(values)  # Lower is better
                    elif metric_name in ['R²', 'CSI']:
                        best_idx = np.argmax(values)  # Higher is better
                    else:
                        continue  # Skip unknown metrics

                    # Apply bold to best value
                    best_row = row_indices[best_idx]
                    best_cell = sheet.cell(row=best_row, column=excel_col)
                    best_cell.font = Font(bold=True)

        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Overall sheet with pivot structure
            if overall_data:
                pivot_overall = create_pivot_structure(overall_data, 'Overall')
                if pivot_overall is not None:
                    pivot_overall.to_excel(writer, sheet_name='Overall')
                    logger.info(f"  Exported Overall sheet with {len(pivot_overall)} rows")
                else:
                    # Fallback to raw data
                    df_overall = pd.DataFrame(overall_data)
                    df_overall.to_excel(writer, sheet_name='Overall', index=False)
                    logger.info(f"  Exported Overall sheet (raw) with {len(df_overall)} rows")

            # Per-level sheets with pivot structure
            for level_idx in range(self.levels):
                if level_data[level_idx]:
                    pivot_level = create_pivot_structure(level_data[level_idx], f'Level_{level_idx}')
                    if pivot_level is not None:
                        pivot_level.to_excel(writer, sheet_name=f'Level_{level_idx}')
                        logger.info(f"  Exported Level_{level_idx} sheet with {len(pivot_level)} rows")
                    else:
                        # Fallback to raw data
                        df_level = pd.DataFrame(level_data[level_idx])
                        df_level.to_excel(writer, sheet_name=f'Level_{level_idx}', index=False)
                        logger.info(f"  Exported Level_{level_idx} sheet (raw) with {len(df_level)} rows")

        # Re-open to apply bold formatting
        from openpyxl import load_workbook
        workbook = load_workbook(output_path)

        # Apply bold formatting to Overall sheet
        if overall_data:
            pivot_overall = create_pivot_structure(overall_data, 'Overall')
            if pivot_overall is not None:
                apply_bold_to_best_values(workbook, 'Overall', pivot_overall)

        # Apply bold formatting to per-level sheets
        for level_idx in range(self.levels):
            if level_data[level_idx]:
                pivot_level = create_pivot_structure(level_data[level_idx], f'Level_{level_idx}')
                if pivot_level is not None:
                    apply_bold_to_best_values(workbook, f'Level_{level_idx}', pivot_level)

        workbook.save(output_path)
        logger.info(f"Exported metrics to {output_path} with best values in bold")

    def run_evaluation(self, max_samples=10, splits=None):
        """
        Run complete evaluation pipeline for specified splits

        Args:
            max_samples: Number of samples for evaluation
            splits: List of split names to evaluate (default: ['test_typical', 'test_extreme'])
        """
        logger.info(f"\n{'='*80}")
        logger.info("MULTI-MODEL EVALUATION PIPELINE")
        logger.info(f"{'='*80}")
        logger.info(f"Number of models: {len(self.models)}")
        logger.info(f"Model names: {self.model_names}")
        logger.info(f"Max samples for selection: {max_samples}")

        # Default splits if not specified
        if splits is None:
            splits = ['test_typical', 'test_extreme']

        logger.info(f"Splits to evaluate: {splits}")

        # Determine which split to use for level/sample selection
        # Prefer test_typical if available, otherwise use first available split
        selection_split = 'test_typical' if 'test_typical' in splits else splits[0]

        # Check if selection split exists
        selection_split_path = self.data_path / f"{selection_split}_preprocessed"
        if not selection_split_path.exists():
            # Try to find any available split for selection
            for split in splits:
                split_path = self.data_path / f"{split}_preprocessed"
                if split_path.exists():
                    selection_split = split
                    logger.info(f"Using {selection_split} for level/sample selection")
                    break
            else:
                raise ValueError(f"No valid splits found for evaluation. Tried: {splits}")

        # Determine levels to evaluate
        if self.specified_level_indices is not None:
            levels_to_evaluate = self.specified_level_indices
            logger.info(f"\nUsing specified level(s): {levels_to_evaluate}")
        else:
            # Auto-select best level
            best_level, best_sample = self.select_best_level_and_sample(selection_split, max_samples)
            levels_to_evaluate = [best_level]
            self.selected_sample_idx = best_sample
            logger.info(f"\nAuto-selected level: {best_level}")
            logger.info(f"Auto-selected sample: {best_sample}")

        if not levels_to_evaluate:
            levels_to_evaluate = [0]

        base_output_dir = self.output_dir
        multi_level = len(levels_to_evaluate) > 1

        for selected_level in levels_to_evaluate:
            self.selected_level_idx = selected_level

            if multi_level:
                self.output_dir = base_output_dir / f"level_{selected_level}"
                self.output_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"\n{'='*80}")
                logger.info(f"EVALUATING LEVEL {selected_level}")
                logger.info(f"{'='*80}")

            # Select best sample for this level
            if self.sample_selection_mode == 'best_mae':
                _, self.selected_sample_idx = self.select_best_level_and_sample(selection_split, max_samples)
                logger.info(f"Auto-selected sample for level {selected_level}: {self.selected_sample_idx}")
            else:
                self.selected_sample_idx = None

            # Collect all results for CSV export
            all_results = {}

            # Evaluate on specified splits
            for split_name in splits:
                logger.info(f"\n{'='*80}")
                logger.info(f"PROCESSING SPLIT: {split_name.upper()}")
                logger.info(f"{'='*80}")

                # Check if split exists
                split_path = self.data_path / f"{split_name}_preprocessed"
                if not split_path.exists():
                    logger.warning(f"Split {split_name} not found at {split_path}, skipping...")
                    continue

                # Evaluate all models on this split
                results = self.evaluate_all_models(split_name, max_samples)

                # Store results for CSV export
                all_results[split_name] = results

                # Temporarily restrict model_names to models that produced valid
                # predictions so that plotting functions don't try to access missing keys.
                original_model_names = self.model_names
                self.model_names = [n for n in self.model_names if n in results['predictions']]

                # Create all visualizations
                logger.info(f"\n{'='*80}")
                logger.info(f"GENERATING VISUALIZATIONS FOR {split_name.upper()}")
                logger.info(f"{'='*80}")

                self.create_spatial_comparison(results, split_name)
                self.create_power_spectra(results, split_name)
                self.create_autocorrelation_plots(results, split_name)
                self.create_distribution_plots(results, split_name)
                self.create_kde_plots(results, split_name)
                self.create_calibration_plots(results, split_name)
                self.create_bias_by_landuse_boxplot(results, split_name)

                # Physical consistency validation plots
                self.create_temperature_humidity_relationships(results, split_name)
                self.create_vertical_profiles(results, split_name)
                self.create_cross_variable_gradients(results, split_name)
                self.create_multivariable_correlation_matrices(results, split_name)
                self.create_gradient_magnitude_distributions(results, split_name)

                # Enhanced figures with input, transposed layout, no error maps
                self.create_spatial_comparison_enhanced(results, split_name)
                self.create_power_spectra_with_input(results, split_name)
                self.create_distribution_plots_with_input(results, split_name)
                self.create_cross_variable_gradients_no_error(results, split_name)
                self.create_vertical_profiles_with_input(results, split_name)

                # Compute and save comprehensive metrics
                comprehensive_metrics = self.compute_comprehensive_metrics(results, split_name)
                comprehensive_path = self.output_dir / f'comprehensive_metrics_{split_name}.json'
                with open(comprehensive_path, 'w') as f:
                    json.dump(comprehensive_metrics, f, indent=2)
                logger.info(f"\nSaved comprehensive metrics to {comprehensive_path}")

                # Save basic metrics (backward compatibility)
                metrics_path = self.output_dir / f'metrics_{split_name}.json'
                with open(metrics_path, 'w') as f:
                    json.dump(results['metrics'], f, indent=2)
                logger.info(f"Saved basic metrics to {metrics_path}")

                # Save predictions for batched merging (optional)
                predictions_path = self.output_dir / f'predictions_{split_name}.npz'
                np_dict = {
                    'model_names': self.model_names,
                    'targets': results['targets']
                }
                for model_name in self.model_names:
                    np_dict[model_name] = results['predictions'][model_name]
                if 'lu_index' in results and results['lu_index'] is not None:
                    np_dict['lu_index'] = results['lu_index']
                np.savez(predictions_path, **np_dict)
                logger.info(f"Saved predictions to {predictions_path}")

                # Restore full model_names for the next split
                self.model_names = original_model_names

            # Export all metrics to CSV/Excel
            if all_results:
                self.export_metrics_to_csv(all_results)

            # Save configuration
            config_info = {
                'model_names': self.model_names,
                'checkpoint_paths': [str(p) for p in self.checkpoint_paths],
                'selected_level': int(self.selected_level_idx),
                'selected_sample': int(self.selected_sample_idx) if self.selected_sample_idx is not None else None,
                'sample_mode': self.sample_selection_mode,
                'output_variables': self.var_names,
                'splits': splits
            }

            config_path = self.output_dir / 'evaluation_config.json'
            with open(config_path, 'w') as f:
                json.dump(config_info, f, indent=2)

            logger.info(f"\n{'='*80}")
            logger.info(f"LEVEL {selected_level} COMPLETE")
            logger.info(f"{'='*80}")
            logger.info(f"Results saved to: {self.output_dir}")
            if self.selected_sample_idx is not None:
                logger.info(f"Selected sample: {self.selected_sample_idx}")
            else:
                logger.info(f"Sample mode: Mean across timesteps")

        self.output_dir = base_output_dir
        logger.info(f"\n{'='*80}")
        logger.info("EVALUATION COMPLETE")
        logger.info(f"{'='*80}")
        logger.info(f"Results saved to: {self.output_dir}")
        logger.info(f"Levels evaluated: {levels_to_evaluate}")

        return None


def main():
    parser = argparse.ArgumentParser(
        description='Multi-Model WRF Evaluation (U-Net and/or Random Forest)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate U-Net models on default splits (test_typical and test_extreme)
  python evaluate_multiple.py --unet_models unet1.pt unet2.pt --data_path data/ --output_dir results/

  # Evaluate on Calgary only (different grid dimensions - uses adaptive spatial transformation)
  python evaluate_multiple.py --unet_models unet1.pt --data_path data/ --output_dir calgary_results/ \
      --splits calgary

  # Evaluate on multiple custom splits
  python evaluate_multiple.py --unet_models unet1.pt --data_path data/ --output_dir results/ \
      --splits test_typical calgary

  # Evaluate U-Net + Random Forest models
  python evaluate_multiple.py --unet_models unet1.pt --rf_models rf1.pkl rf2.pkl \
      --data_path data/ --output_dir results/

  # Evaluate Random Forest models only
  python evaluate_multiple.py --rf_models rf1.pkl rf2.pkl --data_path data/ --output_dir results/
        """
    )

    # Model specifications
    parser.add_argument('--unet_models', nargs='*', default=[],
                       help='Paths to U-Net model checkpoints')
    parser.add_argument('--rf_models', nargs='*', default=[],
                       help='Paths to Random Forest model pickle files')
    parser.add_argument('--corrdiff_reg', default=None,
                       help='Path to CorrDiff regression checkpoint (reg_best.pt). '
                            'Enables CorrDiff as an additional model in all figures.')
    parser.add_argument('--corrdiff_diff', default=None,
                       help='Path to CorrDiff diffusion checkpoint (diff_best.pt). '
                            'If omitted, only the regression stage is used.')

    # Data and output
    parser.add_argument('--data_path', required=True,
                       help='Path to preprocessed data')
    parser.add_argument('--output_dir', default='multi_model_evaluation',
                       help='Output directory for results')

    # Evaluation parameters
    parser.add_argument('--max_samples', type=int, default=10,
                       help='Maximum samples for level/sample selection (default: 10)')
    parser.add_argument('--level', type=int, nargs='*', default=None,
                       help='Specific level(s) to evaluate (e.g., --level 0 1 2). Default: auto-select based on RMSE')
    parser.add_argument('--sample_mode', type=str, default='best_mae',
                       choices=['best_mae', 'mean'],
                       help='Sample selection mode: best_mae (best MAE across all variables) or mean (average across timesteps)')
    parser.add_argument('--splits', nargs='+', default=['test_typical', 'test_extreme'],
                       help='Splits to evaluate (default: test_typical test_extreme). Use to specify custom splits like "calgary"')
    parser.add_argument('--intr', action='store_true',
                       help='Include bilinear interpolation baseline model (uses met_em data)')

    args = parser.parse_args()

    # Validate inputs
    if not args.unet_models and not args.rf_models and not args.intr and not args.corrdiff_reg:
        raise ValueError("Must provide at least one model via --unet_models, --rf_models, --corrdiff_reg, or --intr")

    # Validate file existence
    for model_path in args.unet_models:
        if not Path(model_path).exists():
            raise ValueError(f"U-Net model checkpoint not found: {model_path}")

    for model_path in args.rf_models:
        if not Path(model_path).exists():
            raise ValueError(f"RF model checkpoint not found: {model_path}")

    if args.corrdiff_reg and not Path(args.corrdiff_reg).exists():
        raise ValueError(f"CorrDiff regression checkpoint not found: {args.corrdiff_reg}")

    if args.corrdiff_diff and not Path(args.corrdiff_diff).exists():
        raise ValueError(f"CorrDiff diffusion checkpoint not found: {args.corrdiff_diff}")

    # Run evaluation
    evaluator = MultiModelEvaluator(
        unet_paths=args.unet_models if args.unet_models else None,
        rf_paths=args.rf_models if args.rf_models else None,
        data_path=args.data_path,
        output_dir=args.output_dir,
        level_idx=args.level,
        sample_selection_mode=args.sample_mode,
        use_interpolation_baseline=args.intr,
        corrdiff_reg_path=args.corrdiff_reg,
        corrdiff_diff_path=args.corrdiff_diff,
    )

    evaluator.run_evaluation(max_samples=args.max_samples, splits=args.splits)


if __name__ == '__main__':
    main()
