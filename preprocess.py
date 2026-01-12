# preprocess_with_resume.py - WRF preprocessor with resumption capability

import argparse
import yaml
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import logging
import time
import gc
import json
from tqdm import tqdm
from scipy.interpolate import interp1d
from typing import Dict, List, Tuple, Optional
import psutil
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_completed_samples(split_dir):
    """
    Check which samples have already been processed in a split directory
    
    Returns:
        set: Set of completed timestamps (as datetime strings)
        dict: Existing metadata if available
    """
    split_dir = Path(split_dir)
    completed_timestamps = set()
    existing_metadata = None
    
    if not split_dir.exists():
        logger.info(f"Split directory {split_dir} doesn't exist - starting fresh")
        return completed_timestamps, existing_metadata
    
    # Load existing metadata if available
    metadata_file = split_dir / 'metadata.json'
    if metadata_file.exists():
        try:
            with open(metadata_file, 'r') as f:
                existing_metadata = json.load(f)
            logger.info(f"Found existing metadata: {existing_metadata.get('sample_count', 0)} samples reported")
        except Exception as e:
            logger.warning(f"Could not load existing metadata: {e}")
    
    # Check for completed sample files
    sample_files = list(split_dir.glob('sample_*.npz'))
    
    for sample_file in sample_files:
        try:
            # Extract timestamp from filename: sample_20190701_000000.npz -> 20190701_000000
            filename = sample_file.stem 
            if filename.startswith('sample_'):
                timestamp_str = filename.replace('sample_', '')
                
                # Verify the file is complete
                try:
                    with np.load(sample_file) as data:
                        if 'input' in data:  # 'output' is optional in inference mode
                            completed_timestamps.add(timestamp_str)
                        else:
                            logger.warning(f"Incomplete sample file {sample_file} - missing input key")
                            # Delete incomplete file
                            sample_file.unlink()
                except Exception as e:
                    logger.warning(f"Corrupted sample file {sample_file}: {e} - will reprocess")
                    # Delete corrupted file
                    try:
                        sample_file.unlink()
                    except:
                        pass
                        
        except Exception as e:
            logger.warning(f"Could not parse sample filename {sample_file}: {e}")
    
    logger.info(f"Found {len(completed_timestamps)} completed samples in {split_dir}")
    
    return completed_timestamps, existing_metadata


def filter_sequences_for_resumption(valid_sequences, completed_timestamps):
    """
    Filter out sequences that have already been completed
    
    Args:
        valid_sequences: List of sequence dictionaries (with 'output_time')
        completed_timestamps: Set of completed timestamp strings (YYYYMMDD_HHMMSS)
        
    Returns:
        List of sequences that still need processing
    """
    if not completed_timestamps:
        logger.info("No completed samples found - processing all sequences")
        return valid_sequences
    
    remaining_sequences = []
    for seq_info in valid_sequences:
        # Convert output_time to timestamp string
        timestamp_str = seq_info['output_time'].strftime('%Y%m%d_%H%M%S')
        if timestamp_str not in completed_timestamps:
            remaining_sequences.append(seq_info)
    
    skipped_count = len(valid_sequences) - len(remaining_sequences)
    logger.info(f"Resumption: Skipping {skipped_count} completed sequences")
    logger.info(f"Resumption: Processing {len(remaining_sequences)} remaining sequences")
    
    return remaining_sequences


def load_existing_normalization_params(split_dir):
    """
    Load existing normalization parameters if available
    
    Returns:
        dict: Existing normalization parameters or empty dict
    """
    split_dir = Path(split_dir)
    
    # Try to load from inference_info first (global params)
    inference_dir = split_dir.parent / 'inference_info'
    norm_file = inference_dir / 'normalization_params.json'
    
    if norm_file.exists():
        try:
            with open(norm_file, 'r') as f:
                data = json.load(f)
                if 'normalization_params' in data:
                    logger.info(f"Loaded existing global normalization parameters from {norm_file}")
                    return data['normalization_params']
        except Exception as e:
            logger.warning(f"Could not load existing normalization params: {e}")
    
    # Fallback: try to load from split metadata
    metadata_file = split_dir / 'metadata.json'
    if metadata_file.exists():
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                if 'normalization_params' in metadata:
                    logger.info(f"Loaded existing normalization parameters from split metadata")
                    return metadata['normalization_params']
        except Exception as e:
            logger.warning(f"Could not load normalization params from metadata: {e}")
    
    logger.info("No existing normalization parameters found - will compute fresh")
    return {'input': {}, 'output': {}}


def process_single_sequence(args):
    """
    Worker function to process a single sequence in parallel
    
    Supports two modes:
    - mode='collect_stats': Only collect statistics, don't normalize or save
    - mode='normalize': Normalize using provided params and save samples
    """
    if len(args) == 10:
        # Statistics collection mode
        (seq_idx, sequence_info, config, static_data, interpolation_mapping, 
         wrf_files, output_dir, spatial_shape, mode, norm_params) = args
    else:
        (seq_idx, sequence_info, config, static_data, interpolation_mapping, 
         wrf_files, output_dir, spatial_shape) = args
        mode = 'normalize'
        norm_params = None
    
    try:
        # Unpack sequence info
        sequence_times = sequence_info['sequence_times']
        output_time = sequence_info['output_time']
        
        # Reconstruct variable info from config
        input_vars = [(var['name'], var.get('is_3d', True)) 
                     for var in config['data']['variables']['input']]
        output_vars = [(var['name'], var.get('is_3d', True)) 
                      for var in config['data']['variables']['output']]
        
        # Setup levels 
        # Interpolation transforms FROM 30 levels TO output_levels
        input_levels = 30  # Native met_em vertical resolution
        output_levels = config['data'].get('levels', 10)  # User-specified target
        
        # Level coordinates for interpolation
        input_level_coords = np.linspace(0, 1, input_levels)
        output_level_coords = np.linspace(0, 1, output_levels)
        
        # Validation config
        validation_config = config['data'].get('validation', {})
        preprocessing_config = config['preprocessing']
        sequence_length = preprocessing_config.get('sequence_length', 1)
        inference_mode = preprocessing_config.get('inference_mode', False)
        
        # Process input data
        input_arrays = []
        input_is_3d = []
        local_stats = {'input': {}, 'output': {}}
        
        for var_name, is_3d in input_vars:
            if var_name.startswith('static_'):
                # Handle static variables
                static_var_name = var_name.replace('static_', '')
                
                if static_var_name in static_data:
                    var_data = static_data[static_var_name].copy()
                else:
                    logger.warning(f"Static variable {static_var_name} not found, using zeros")
                    var_data = np.zeros(spatial_shape, dtype=np.float32)
                
                # Ensure proper shape for 2D static variables
                if len(var_data.shape) == 2:
                    var_data = var_data[np.newaxis, :, :]  # Add level dimension
            else:
                # Load dynamic variable with temporal interpolation
                if sequence_length == 1:
                    time = sequence_times[0]
                    if time in interpolation_mapping:
                        var_data = load_and_interpolate_met_em_data(
                            time, interpolation_mapping[time], var_name, is_3d)
                    else:
                        logger.warning(f"No interpolation info for time {time}")
                        return None
                else:
                    # Multiple timesteps with interpolation
                    timestep_data = []
                    for time in sequence_times:
                        if time in interpolation_mapping:
                            step_data = load_and_interpolate_met_em_data(
                                time, interpolation_mapping[time], var_name, is_3d)
                            if step_data is not None:
                                timestep_data.append(step_data)
                            else:
                                logger.warning(f"Failed to load data for {var_name} at {time}")
                                return None
                        else:
                            logger.warning(f"No interpolation info for time {time}")
                            return None
                    
                    if len(timestep_data) == sequence_length:
                        var_data = np.stack(timestep_data, axis=0)
                    else:
                        logger.warning(f"Incomplete sequence data for {var_name}")
                        return None
            
            # Validate data before processing
            if var_data is None:
                logger.error(f"None data for variable {var_name}, skipping sequence")
                return None
            
            # Process variable
            var_data = handle_outliers(var_data, var_name, validation_config)
            var_data = interpolate_to_output_levels(var_data, var_name, is_3d, 
                                                   input_level_coords, output_level_coords, 
                                                   input_levels, output_levels)
            
            if mode == 'collect_stats':
                # Collect statistics only
                stats = compute_statistics_for_data(var_data, var_name)
                local_stats['input'][var_name] = stats
                # Store unnormalized data
                input_arrays.append(var_data)
            else:
                # Normalize using provided parameters
                if norm_params and var_name in norm_params.get('input', {}):
                    var_data = normalize_with_params(var_data, var_name, norm_params['input'][var_name])
                else:
                    logger.warning(f"No normalization params for {var_name}, using raw data")
                input_arrays.append(var_data)
            
            input_is_3d.append(is_3d)
        
        # Check if we have all input variables
        if len(input_arrays) != len(input_vars):
            logger.warning(f"Missing input variables, skipping sequence {seq_idx}")
            return None
        
        # Process output data
        output_arrays = []
        model_output = None
        
        if not inference_mode or output_time in wrf_files:
            if output_time not in wrf_files:
                if not inference_mode:
                    logger.error(f"Output file not found for {output_time}, skipping sequence")
                    return None
                # In inference mode, skip output processing
                logger.info(f"Inference mode: No output file for {output_time}, proceeding without ground truth")
            else:
                wrf_file = wrf_files[output_time]
                
                for var_name, is_3d in output_vars:
                    var_data = load_variable_from_file(wrf_file, var_name, is_3d, is_output=True)
                    
                    if var_data is None:
                        if not inference_mode:
                            logger.error(f"Failed to load output variable {var_name}, skipping sequence")
                            return None
                        else:
                            logger.warning(f"Inference mode: Failed to load output variable {var_name}, continuing without it")
                            break
                    
                    # Process variable
                    var_data = handle_outliers(var_data, var_name, validation_config)
                    
                    # Ensure correct shape
                    if is_3d:
                        if len(var_data.shape) == 4:
                            var_data = var_data[0]  # Remove time dimension
                    else:
                        if len(var_data.shape) == 2:
                            pass 
                    
                    # WRF output has 39 vertical levels, need to interpolate to output_levels
                    wrf_native_levels = 39  # WRF native vertical resolution
                    wrf_level_coords = np.linspace(0, 1, wrf_native_levels)
                    var_data = interpolate_to_output_levels(
                        var_data, var_name, is_3d, 
                        wrf_level_coords, output_level_coords, 
                        wrf_native_levels, output_levels
                    )
                    
                    if mode == 'collect_stats':
                        # Collect statistics only
                        stats = compute_statistics_for_data(var_data, var_name)
                        local_stats['output'][var_name] = stats
                        output_arrays.append(var_data)
                    else:
                        # Normalize using provided parameters
                        if norm_params and var_name in norm_params.get('output', {}):
                            var_data = normalize_with_params(var_data, var_name, norm_params['output'][var_name])
                        else:
                            logger.warning(f"No normalization params for {var_name}, using raw data")
                        output_arrays.append(var_data)
                
                # Check if we have all output variables
                if output_arrays and len(output_arrays) != len(output_vars):
                    if not inference_mode:
                        logger.warning(f"Missing output variables, skipping sequence {seq_idx}")
                        return None
                    else:
                        logger.warning(f"Inference mode: Missing some output variables, continuing anyway")
        
        # Prepare output data
        if output_arrays:
            model_output = prepare_output_data(output_arrays, output_vars, output_levels)
        
        if mode == 'collect_stats':
            return {
                'seq_idx': seq_idx,
                'success': True,
                'stats': local_stats
            }
        
        model_input = prepare_model_input(input_arrays, input_is_3d)
        
        if model_input is None:
            logger.warning(f"Failed to prepare model input, skipping sequence {seq_idx}")
            return None
        
        if not inference_mode and model_output is None:
            logger.warning(f"Failed to prepare model output, skipping sequence {seq_idx}")
            return None
        
        # Save sample with date-based filename
        timestamp = output_time.strftime('%Y%m%d_%H%M%S')
        output_file = output_dir / f"sample_{timestamp}.npz"  # Use timestamp
        
        # Save with or without output depending on mode
        if model_output is not None:
            np.savez_compressed(
                output_file,
                input=model_input,
                output=model_output,
                timestamp=timestamp
            )
        else:
            # Inference mode: save input only
            np.savez_compressed(
                output_file,
                input=model_input,
                timestamp=timestamp
            )
        
        return {
            'seq_idx': seq_idx,
            'timestamp': timestamp,
            'success': True,
            'output_file': str(output_file)
        }
        
    except Exception as e:
        logger.error(f"Error processing sequence {seq_idx}: {str(e)}")
        return {
            'seq_idx': seq_idx,
            'success': False,
            'error': str(e)
        }


def load_and_interpolate_met_em_data(wrf_time, interpolation_info, var_name, is_3d):
    """Load and temporally interpolate met_em data for a specific variable"""
    try:
        files = interpolation_info['files']
        weights = interpolation_info['weights']
        method = interpolation_info['method']
        
        if method == 'exact':
            # No interpolation needed
            data = load_variable_from_file(files[0], var_name, is_3d, is_output=False)
        else:
            # Linear interpolation between two timesteps
            data_before = load_variable_from_file(files[0], var_name, is_3d, is_output=False)
            data_after = load_variable_from_file(files[1], var_name, is_3d, is_output=False)
            
            # Ensure same shape
            if data_before.shape != data_after.shape:
                logger.warning(f"Shape mismatch for {var_name}: {data_before.shape} vs {data_after.shape}")
                # Use the smaller shape
                min_shape = tuple(min(s1, s2) for s1, s2 in zip(data_before.shape, data_after.shape))
                data_before = data_before[tuple(slice(0, s) for s in min_shape)]
                data_after = data_after[tuple(slice(0, s) for s in min_shape)]
            
            # Linear temporal interpolation
            data = weights[0] * data_before + weights[1] * data_after
        
        return data.astype(np.float32)
        
    except Exception as e:
        logger.error(f"Error interpolating met_em data for {var_name} at {wrf_time}: {str(e)}")
        return None


def load_variable_from_file(file_path, var_name, is_3d, is_output=False):
    """Load specific variable from file"""
    try:
        with xr.open_dataset(file_path) as ds:
            if is_output:
                # WRF output processing
                if var_name == 'T':
                    t_pert = ds['T'].values.astype(np.float32)
                    T00 = 300.0
                    T0 = ds['T0'].values.astype(np.float32) if 'T0' in ds else T00
                    data = t_pert + T0
                elif var_name == 'U':
                    u_raw = ds['U'].values.astype(np.float32)
                    data = 0.5 * (u_raw[..., :-1] + u_raw[..., 1:])  # Destagger
                elif var_name == 'V':
                    v_raw = ds['V'].values.astype(np.float32)
                    data = 0.5 * (v_raw[..., :-1, :] + v_raw[..., 1:, :])  # Destagger
                elif var_name == 'RH':
                    # Simplified RH calculation
                    temp_k = ds['T'].values + 300.0
                    qvapor = ds['QVAPOR'].values
                    pressure = ds['P'].values + ds['PB'].values
                    
                    epsilon = 0.622
                    es = 6.112 * np.exp(17.67 * (temp_k - 273.15) / (temp_k - 29.65))
                    es *= 100  # Convert to Pa
                    e = (qvapor * pressure) / (epsilon + qvapor)
                    data = 100 * (e / es)
                    data = np.clip(data, 0, 100)
                elif var_name in ['T2', 'TSK']:
                    data = ds[var_name].values
                else:
                    if var_name in ds:
                        data = ds[var_name].values
                    else:
                        raise ValueError(f"Variable {var_name} not found in output file")
            else:
                # Met_em input processing
                var_mapping = {
                    'U': 'UU', 'V': 'VV', 'T': 'TT', 
                    'RH': 'RH', 'P': 'PRES', 'PSFC': 'PSFC'
                }
                
                actual_var_name = var_mapping.get(var_name, var_name)
                if actual_var_name not in ds:
                    raise ValueError(f"Variable {actual_var_name} not found in input file")
                
                data = ds[actual_var_name].values
                
                # Handle staggered grids
                if var_name == 'U':
                    data = 0.5 * (data[..., :-1] + data[..., 1:])
                elif var_name == 'V':
                    data = 0.5 * (data[..., :-1, :] + data[..., 1:, :])
            
            # Squeeze time dimension
            data = data.squeeze().astype(np.float32)
            
            # Validate data
            if data is None or data.size == 0:
                raise ValueError(f"Empty data for variable {var_name}")
            
            # Ensure data has proper shape
            if len(data.shape) < 2:
                raise ValueError(f"Invalid data shape for {var_name}: {data.shape}")
            
            return data
            
    except Exception as e:
        logger.error(f"Error loading {var_name} from {file_path}: {str(e)}")
        return None


def handle_outliers(data, var_name, validation_config, window_size=3):
    """Simple outlier handling using bounds checking"""
    bounds = validation_config.get('bounds', {}).get(var_name)
    if bounds:
        # Clip to bounds
        data = np.clip(data, bounds[0], bounds[1])
    
    # Handle NaN values
    if np.any(np.isnan(data)):
        # Simple forward/backward fill for 2D data
        if len(data.shape) == 2:
            data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values
        else:
            # For higher dimensions, use simple mean fill
            data = np.nan_to_num(data, nan=np.nanmean(data))
    
    return data


def interpolate_to_output_levels(data, var_name, is_3d, input_level_coords, 
                                output_level_coords, input_levels, output_levels):
    """Interpolate data to output vertical levels"""
    if not is_3d:
        # For 2D variables, add level dimension
        if len(data.shape) == 2:  # (height, width)
            return data[np.newaxis, :, :]
        elif len(data.shape) == 3:  # (time, height, width)
            return data[:, np.newaxis, :, :]
    
    # For 3D variables, interpolate levels
    original_shape = data.shape
    
    if len(original_shape) == 3:  # (levels, height, width)
        reshaped_data = data.reshape(input_levels, -1)
        interpolated = np.zeros((output_levels, reshaped_data.shape[1]))
        
        for p in range(reshaped_data.shape[1]):
            profile = reshaped_data[:, p]
            
            # Check for valid data
            valid_mask = ~(np.isnan(profile) | np.isinf(profile))
            if not np.any(valid_mask):
                interpolated[:, p] = 0.0
                continue
            
            # Interpolate
            try:
                if np.sum(valid_mask) > 1:
                    f = interp1d(input_level_coords, profile,
                               kind='linear', bounds_error=False,
                               fill_value='extrapolate')
                    interpolated[:, p] = f(output_level_coords)
                else:
                    interpolated[:, p] = profile[valid_mask][0]
            except Exception:
                interpolated[:, p] = np.nanmean(profile) if np.any(valid_mask) else 0.0
        
        return interpolated.reshape(output_levels, original_shape[1], original_shape[2])
    
    elif len(original_shape) == 4:  # (time, levels, height, width)
        result_list = []
        for t in range(original_shape[0]):
            time_slice = data[t]
            interpolated_slice = interpolate_to_output_levels(
                time_slice, var_name, is_3d, input_level_coords, 
                output_level_coords, input_levels, output_levels)
            result_list.append(interpolated_slice)
        return np.stack(result_list, axis=0)
    
    return data


def compute_statistics_for_data(data, var_name):
    """Compute statistics for a single data array (for accumulation)"""
    # Handle NaN values
    if np.all(np.isnan(data)):
        logger.warning(f"All NaN data for {var_name}!")
        return None
    
    # Replace NaNs with mean for computation
    if np.any(np.isnan(data)):
        data = np.nan_to_num(data, nan=np.nanmean(data))
    
    # Calculate statistics
    data_mean = float(np.mean(data))
    data_std = float(np.std(data))
    data_min = float(np.min(data))
    data_max = float(np.max(data))
    count = int(data.size)
    sum_val = float(np.sum(data))
    sum_sq = float(np.sum(data ** 2))
    
    return {
        'mean': data_mean,
        'std': data_std,
        'min': data_min,
        'max': data_max,
        'count': count,
        'sum': sum_val,
        'sum_sq': sum_sq
    }


def normalize_with_params(data, var_name, norm_params):
    """Normalize data using pre-computed parameters"""
    # Handle NaN values
    if np.all(np.isnan(data)):
        logger.warning(f"All NaN data for {var_name}! Returning zeros.")
        return np.zeros_like(data)
    
    # Replace NaNs with mean
    if np.any(np.isnan(data)):
        data = np.nan_to_num(data, nan=norm_params['mean'])
    
    method = norm_params.get('method', 'standard')
    
    if method == 'constant':
        return np.zeros_like(data)
    elif method == 'minmax':
        data_range = norm_params['std']  # stored as range for minmax
        return (data - norm_params['mean']) / (data_range + 1e-12)
    else:  # standard normalization
        return (data - norm_params['mean']) / (norm_params['std'] + 1e-8)


def prepare_model_input(input_arrays, input_is_3d):
    """Prepare input arrays for model"""
    if not input_arrays:
        logger.error("No input arrays provided!")
        return None
    
    # Replace NaNs
    for i, array in enumerate(input_arrays):
        input_arrays[i] = np.nan_to_num(array, nan=0.0)
    
    # Concatenate channels
    all_channels = []
    
    for array, is_3d in zip(input_arrays, input_is_3d):
        if is_3d:
            if len(array.shape) == 3:  # (levels, height, width)
                all_channels.append(array)
            else:  # (time, levels, height, width)
                reshaped = array.reshape(-1, array.shape[-2], array.shape[-1])
                all_channels.append(reshaped)
        else:
            if len(array.shape) == 3:  # (1, height, width)
                all_channels.append(array)
            elif len(array.shape) == 4:  # (time, 1, height, width)
                reshaped = array.squeeze(1)
                if len(reshaped.shape) == 2:
                    reshaped = reshaped[np.newaxis, :, :]
                all_channels.append(reshaped)
            else:  # (height, width)
                array_with_channel = array[np.newaxis, :, :]
                all_channels.append(array_with_channel)
    
    # Concatenate all channels
    if len(all_channels) > 1:
        result = np.concatenate(all_channels, axis=0)
    else:
        result = all_channels[0]
    
    return result


def prepare_output_data(output_arrays, output_vars, output_levels):
    """Prepare output arrays by concatenating channels"""
    if not output_arrays:
        logger.error("No output arrays provided!")
        return None
        
    # Replace NaNs
    for i, array in enumerate(output_arrays):
        output_arrays[i] = np.nan_to_num(array, nan=0.0)
    
    # Determine target spatial shape
    target_spatial_shape = None
    for array in output_arrays:
        if len(array.shape) >= 2:
            spatial_shape = array.shape[-2:]
            if target_spatial_shape is None:
                target_spatial_shape = spatial_shape
            else:
                # Use the larger dimensions
                target_spatial_shape = tuple(max(s1, s2) for s1, s2 in zip(target_spatial_shape, spatial_shape))
    
    if target_spatial_shape is None:
        logger.error("Could not determine target spatial shape!")
        return None
    
    # Process and collect all channels for concatenation
    all_channels = []
    
    for i, (array, (var_name, is_3d)) in enumerate(zip(output_arrays, output_vars)):
        try:
            # Handle spatial shape mismatch
            if array.shape[-2:] != target_spatial_shape:
                if is_3d and len(array.shape) == 3:  # (levels, height, width)
                    new_array = np.zeros((array.shape[0], *target_spatial_shape), dtype=array.dtype)
                    min_h = min(array.shape[1], target_spatial_shape[0])
                    min_w = min(array.shape[2], target_spatial_shape[1])
                    new_array[:, :min_h, :min_w] = array[:, :min_h, :min_w]
                    array = new_array
                elif not is_3d and len(array.shape) == 2:  # (height, width)
                    new_array = np.zeros(target_spatial_shape, dtype=array.dtype)
                    min_h = min(array.shape[0], target_spatial_shape[0])
                    min_w = min(array.shape[1], target_spatial_shape[1])
                    new_array[:min_h, :min_w] = array[:min_h, :min_w]
                    array = new_array
            
            # Add channels to concatenation list
            if is_3d:
                if len(array.shape) == 3:  # (levels, height, width)
                    all_channels.append(array)
                elif len(array.shape) == 4:  # (time, levels, height, width) - remove time
                    all_channels.append(array[0])
                else:
                    # Create fallback
                    fallback = np.zeros((output_levels, *target_spatial_shape), dtype=np.float32)
                    all_channels.append(fallback)
            else:
                if len(array.shape) == 2:  # (height, width)
                    # Add level dimension and append
                    array_with_level = array[np.newaxis, :, :]
                    all_channels.append(array_with_level)
                elif len(array.shape) == 3: 
                    all_channels.append(array)
                else:
                    # Create fallback
                    fallback = np.zeros((1, *target_spatial_shape), dtype=np.float32)
                    all_channels.append(fallback)
                    
        except Exception as e:
            logger.error(f"Error processing output variable {var_name}: {str(e)}")
            # Create fallback array
            if is_3d:
                fallback = np.zeros((output_levels, *target_spatial_shape), dtype=np.float32)
            else:
                fallback = np.zeros((1, *target_spatial_shape), dtype=np.float32)
            all_channels.append(fallback)
    
    # Concatenate all channels along the first dimension
    try:
        if len(all_channels) > 1:
            result = np.concatenate(all_channels, axis=0)
        else:
            result = all_channels[0]
        
        return result
        
    except Exception as e:
        logger.error(f"Error concatenating output arrays: {str(e)}")
        return None


def accumulate_statistics(all_stats_list):
    """
    Accumulate statistics from multiple samples using Welford's online algorithm
    
    Args:
        all_stats_list: List of dicts with structure {'input': {var: stats}, 'output': {var: stats}}
    
    Returns:
        Combined statistics with proper global mean/std
    """
    if not all_stats_list:
        return {'input': {}, 'output': {}}
    
    accumulated = {'input': {}, 'output': {}}
    
    for data_type in ['input', 'output']:
        # Collect all variable names
        all_vars = set()
        for stats in all_stats_list:
            if stats and data_type in stats:
                all_vars.update(stats[data_type].keys())
        
        for var_name in all_vars:
            # Accumulate statistics for this variable across all samples
            total_count = 0
            total_sum = 0.0
            total_sum_sq = 0.0
            global_min = float('inf')
            global_max = float('-inf')
            
            for stats in all_stats_list:
                if (stats and data_type in stats and 
                    var_name in stats[data_type]):
                    var_stats = stats[data_type][var_name]
                    
                    if var_stats is None:
                        continue
                    
                    total_count += var_stats['count']
                    total_sum += var_stats['sum']
                    total_sum_sq += var_stats['sum_sq']
                    global_min = min(global_min, var_stats['min'])
                    global_max = max(global_max, var_stats['max'])
            
            if total_count > 0:
                # Compute global statistics
                global_mean = total_sum / total_count
                # Variance = E[X²] - E[X]²
                global_var = (total_sum_sq / total_count) - (global_mean ** 2)
                global_std = np.sqrt(max(global_var, 0.0))  # Ensure non-negative
                
                if 'T' in var_name or var_name == 'T':
                    logger.info(f"DEBUG {data_type}.{var_name}: mean={global_mean:.2f}, std={global_std:.4f}, min={global_min:.2f}, max={global_max:.2f}, count={total_count}")
                
                # Determine normalization method
                is_static = var_name.startswith('static_')
                std_threshold = 1e-8 if not is_static else 1e-12
                
                if global_std < std_threshold:
                    if is_static:
                        # For static variables, use min-max if there's range
                        data_range = global_max - global_min
                        if data_range > 1e-12:
                            accumulated[data_type][var_name] = {
                                'mean': float(global_min),
                                'std': float(data_range),
                                'min': float(global_min),
                                'max': float(global_max),
                                'method': 'minmax'
                            }
                        else:
                            # Constant data
                            accumulated[data_type][var_name] = {
                                'mean': float(global_mean),
                                'std': 1.0,
                                'min': float(global_min),
                                'max': float(global_max),
                                'method': 'constant'
                            }
                    else:
                        logger.warning(f"Near-zero std for {var_name}: {global_std}")
                        accumulated[data_type][var_name] = {
                            'mean': float(global_mean),
                            'std': 1.0,
                            'min': float(global_min),
                            'max': float(global_max),
                            'method': 'constant'
                        }
                else:
                    # Standard normalization
                    accumulated[data_type][var_name] = {
                        'mean': float(global_mean),
                        'std': float(global_std),
                        'min': float(global_min),
                        'max': float(global_max),
                        'method': 'standard'
                    }
    
    return accumulated

class ResumableWRFPreprocessor:
    """WRF preprocessor with resumption capability"""
    
    def __init__(self, config_path):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.paths = self.config['data']['paths']
        self.processed_path = Path(self.paths['processed'])
        
        self.input_vars = [(var['name'], var.get('is_3d', True)) 
                         for var in self.config['data']['variables']['input']]
        self.output_vars = [(var['name'], var.get('is_3d', True)) 
                          for var in self.config['data']['variables']['output']]
        

        self.input_levels = 30  # Native met_em vertical resolution
        self.output_levels = self.config['data'].get('levels', 10)  # User-specified target
        
        # Spatial shape will be determined from first file
        self.spatial_shape = None
        
        # Preprocessing settings
        self.validation_config = self.config['data'].get('validation', {})
        self.preprocessing_config = self.config['preprocessing']
        
        # Memory management
        self.memory_threshold = 128 * 1024 * 1024 * 1024  # 128GB
        self.chunk_memory = self.memory_threshold * 0.7    # 70% for chunks
        
        # Sequence settings
        self.sequence_length = self.preprocessing_config.get('sequence_length', 1)
        self.time_config = self.preprocessing_config.get('time_handling', {
            'max_time_gap': '3H',
            'check_continuity': True,
            'skip_gaps': True
        })
        
        # Temporal frequency settings
        self.met_em_frequency = timedelta(hours=3)  # met_em files are 3-hourly
        self.wrf_frequency = timedelta(hours=1)     # WRF output is hourly
        
        # Level coordinates for interpolation
        self.input_level_coords = np.linspace(0, 1, self.input_levels)
        self.output_level_coords = np.linspace(0, 1, self.output_levels)
        
        # Initialize normalization parameters storage
        self.normalization_params = {'input': {}, 'output': {}}
        
        # Initialize static processor for geo_em data
        self.static_data = None
        self.static_processor_initialized = False
        
        # Parallel processing settings
        self.num_workers = self.preprocessing_config.get('parallel_workers', 12)
        self.max_workers_memory_gb = 8  # Memory limit per worker
        
        logger.info(f"Resumable preprocessor initialized with {len(self.input_vars)} input and {len(self.output_vars)} output variables")
    
    def process_data_split_with_resume(self, split_name, met_em_path, wrf_output_path, force_restart=False, split_geo_em=None):
        """
        Process a single data split
        Uses two-pass approach:
        1. Collect statistics (training only, or reuse existing)
        2. Normalize and save all samples
        
        Args:
            split_name: Name of the split
            met_em_path: Path to met_em files (required)
            wrf_output_path: Path to WRF output files (optional for inference)
            force_restart: Force reprocessing all samples
            split_geo_em: Optional path to geo_em file for this split (overrides global)
        """
        logger.info(f"\nProcessing {split_name} split with resumption capability...")
        logger.info(f"  Met_em path: {met_em_path}")
        logger.info(f"  WRF output path: {wrf_output_path if wrf_output_path else 'None (inference mode)'}")
        if split_geo_em:
            logger.info(f"  Using split-specific geo_em: {split_geo_em}")
        
        # Create output directory
        split_dir = self.processed_path / f"{split_name}_preprocessed"
        split_dir.mkdir(parents=True, exist_ok=True)
        
        # Check for existing work unless forced restart
        completed_timestamps = set()
        existing_metadata = None
        
        if not force_restart:
            completed_timestamps, existing_metadata = get_completed_samples(split_dir)
            
            # Load existing normalization parameters
            existing_norm_params = load_existing_normalization_params(split_dir)
            if existing_norm_params and (existing_norm_params.get('input') or existing_norm_params.get('output')):
                self.normalization_params = existing_norm_params
                logger.info("Using existing normalization parameters")
        else:
            logger.info("Force restart requested - ignoring existing samples")
        
        # Get time coordinates and create interpolation mapping
        met_em_times, met_em_files = self.get_time_coordinates(met_em_path, 'met_em.d0*')
        
        # WRF output is optional for inference mode
        wrf_times = []
        wrf_files = {}
        if wrf_output_path:
            wrf_times, wrf_files = self.get_time_coordinates(wrf_output_path, 'wrfout_d0*')
        else:
            logger.info("No WRF output path provided - using met_em times for inference")
            wrf_times = met_em_times
            wrf_files = {t: None for t in met_em_times} 
        
        if not met_em_times:
            logger.warning(f"No met_em files found for {split_name}")
            return len(completed_timestamps)
        
        logger.info(f"Found {len(met_em_times)} met_em timesteps (3-hourly)")
        if wrf_output_path:
            logger.info(f"Found {len(wrf_times)} WRF timesteps (hourly)")
        else:
            logger.info(f"Inference mode: Using {len(wrf_times)} met_em timesteps")
        
        # Determine spatial shape from first file
        if self.spatial_shape is None:
            if wrf_files and list(wrf_files.values())[0] is not None:
                sample_file = list(wrf_files.values())[0]
            else:
                sample_file = list(met_em_files.values())[0]
            self.determine_spatial_shape(sample_file)
        
        # Load static features
        static_data = self.load_static_features(geo_em_path=split_geo_em)
        
        # Create temporal interpolation mapping
        interpolation_mapping = self.interpolate_met_em_to_hourly(met_em_times, wrf_times, met_em_files)
        
        if not interpolation_mapping:
            logger.warning(f"No valid interpolation mapping created for {split_name}")
            return len(completed_timestamps)
        
        valid_wrf_times = sorted(interpolation_mapping.keys())
        logger.info(f"Total timesteps available: {len(valid_wrf_times)}")
        
        if len(valid_wrf_times) < self.sequence_length:
            logger.warning(f"Not enough timesteps for {split_name}")
            return len(completed_timestamps)
        
        all_valid_sequences = []
        for i in range(len(valid_wrf_times) - self.sequence_length + 1):
            sequence_times = [valid_wrf_times[i + j] for j in range(self.sequence_length)]
            output_time = valid_wrf_times[i + self.sequence_length - 1]
            
            if output_time not in wrf_files:
                continue
            
            all_valid_sequences.append({
                'seq_idx': i,
                'sequence_times': sequence_times,
                'output_time': output_time
            })
        
        logger.info(f"Total valid sequences: {len(all_valid_sequences)}")
        
        # === PHASE 1: Collect statistics (training split only) ===
        if split_name == 'training' and not self.normalization_params.get('input'):
            logger.info("=" * 60)
            logger.info("PHASE 1: Collecting global statistics from training data")
            logger.info("=" * 60)
            
            stats_sample_size = min(len(all_valid_sequences), 3000)
            stats_sequences = np.random.choice(len(all_valid_sequences), 
                                             size=stats_sample_size, 
                                             replace=False)
            stats_sequences = [all_valid_sequences[i] for i in stats_sequences]
            
            logger.info(f"Using {len(stats_sequences)} samples for statistics computation")
            
            all_stats = []
            actual_workers = min(self.num_workers, len(stats_sequences))
            
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                process_args = [
                    (seq['seq_idx'], seq, self.config, static_data, 
                     interpolation_mapping, wrf_files, split_dir, self.spatial_shape,
                     'collect_stats', None)  # mode='collect_stats', no norm_params yet
                    for seq in stats_sequences
                ]
                
                future_to_seq = {
                    executor.submit(process_single_sequence, args): args[0]
                    for args in process_args
                }
                
                with tqdm(total=len(future_to_seq), desc="Collecting statistics") as pbar:
                    for future in as_completed(future_to_seq):
                        try:
                            result = future.result()
                            if result and result.get('success') and 'stats' in result:
                                all_stats.append(result['stats'])
                        except Exception as e:
                            logger.error(f"Exception collecting statistics: {str(e)}")
                        pbar.update(1)
            
            # Accumulate global statistics
            logger.info("Computing global normalization parameters...")
            self.normalization_params = accumulate_statistics(all_stats)
            
            # Log statistics
            logger.info("Global normalization parameters computed:")
            for data_type in ['input', 'output']:
                if data_type in self.normalization_params:
                    logger.info(f"  {data_type.upper()} variables: {len(self.normalization_params[data_type])}")
                    for var_name in list(self.normalization_params[data_type].keys())[:5]:
                        params = self.normalization_params[data_type][var_name]
                        logger.info(f"    {var_name}: mean={params['mean']:.4f}, std={params['std']:.4f}, method={params['method']}")
        
        # Ensure we have normalization parameters before proceeding
        if not self.normalization_params.get('input'):
            logger.error("No normalization parameters available! Cannot normalize data.")
            return len(completed_timestamps)
        
        # === PHASE 2: Normalize and save samples ===
        logger.info("=" * 60)
        logger.info(f"PHASE 2: Normalizing and saving {split_name} samples")
        logger.info("=" * 60)
        
        # Filter out completed sequences
        sequences_to_process = []
        if not force_restart and completed_timestamps:
            sequences_to_process = filter_sequences_for_resumption(all_valid_sequences, completed_timestamps)
        else:
            sequences_to_process = all_valid_sequences
        
        if not sequences_to_process:
            logger.info(f"All {len(all_valid_sequences)} sequences already processed!")
            return len(completed_timestamps)
        
        logger.info(f"Processing {len(sequences_to_process)} sequences...")
        
        processed_count = 0
        actual_workers = min(self.num_workers, len(sequences_to_process))
        
        # Parallel processing with normalization
        try:
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                process_args = [
                    (seq['seq_idx'], seq, self.config, static_data, 
                     interpolation_mapping, wrf_files, split_dir, self.spatial_shape,
                     'normalize', self.normalization_params)  # mode='normalize' with params
                    for seq in sequences_to_process
                ]
                
                future_to_seq = {
                    executor.submit(process_single_sequence, args): args[0]
                    for args in process_args
                }
                
                # Process completed futures
                with tqdm(total=len(future_to_seq), desc=f"Processing {split_name}") as pbar:
                    for future in as_completed(future_to_seq):
                        seq_idx = future_to_seq[future]
                        try:
                            result = future.result()
                            if result and result['success']:
                                processed_count += 1
                            else:
                                if result:
                                    logger.warning(f"Failed to process sequence {seq_idx}: {result.get('error', 'Unknown error')}")
                                else:
                                    logger.warning(f"No result returned for sequence {seq_idx}")
                        except Exception as e:
                            logger.error(f"Exception processing sequence {seq_idx}: {str(e)}")
                        
                        pbar.update(1)
                        
                        # Periodic memory check
                        if processed_count % 100 == 0:
                            self.check_memory()
        
        except Exception as e:
            logger.error(f"Error in parallel processing: {str(e)}")
            return len(completed_timestamps) + processed_count
        
        # Calculate total samples
        total_sample_count = len(completed_timestamps) + processed_count
        
        # Update metadata
        metadata = {
            'split': split_name,
            'sample_count': total_sample_count,
            'samples_from_previous_run': len(completed_timestamps),
            'samples_from_current_run': processed_count,
            'sequence_length': self.sequence_length,
            'spatial_shape': self.spatial_shape,
            'temporal_interpolation': {
                'met_em_frequency_hours': self.met_em_frequency.total_seconds() / 3600,
                'wrf_frequency_hours': self.wrf_frequency.total_seconds() / 3600,
                'interpolation_method': 'linear'
            },
            'parallel_processing': {
                'num_workers': actual_workers,
                'max_workers_requested': self.num_workers
            },
            'resumption_info': {
                'resumed_from_existing': len(completed_timestamps) > 0,
                'existing_samples': len(completed_timestamps),
                'new_samples': processed_count,
                'resume_timestamp': pd.Timestamp.now().isoformat()
            },
            'normalization': {
                'method': 'global_statistics_from_training',
                'computed_from_split': 'training' if split_name == 'training' else 'inherited_from_training'
            },
            'created_at': existing_metadata.get('created_at') if existing_metadata else pd.Timestamp.now().isoformat(),
            'last_updated': pd.Timestamp.now().isoformat(),
            'paths': {
                'met_em': str(met_em_path),
                'wrf_output': str(wrf_output_path)
            }
        }
        
        with open(split_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save variable info
        var_info = {
            'input': [{'name': name, 'is_3d': is_3d} for name, is_3d in self.input_vars],
            'output': [{'name': name, 'is_3d': is_3d} for name, is_3d in self.output_vars],
            'input_levels': self.input_levels,
            'output_levels': self.output_levels,
            'spatial_shape': self.spatial_shape
        }
        
        with open(split_dir / 'var_info.json', 'w') as f:
            json.dump(var_info, f, indent=2)
        
        # Save time info
        time_info = {
            'sample_count': total_sample_count,
            'sequence_length': self.sequence_length,
            'temporal_interpolation': metadata['temporal_interpolation'],
            'parallel_processing': metadata['parallel_processing'],
            'resumption_info': metadata['resumption_info'],
            'created_at': metadata['created_at'],
            'last_updated': metadata['last_updated']
        }
        
        with open(split_dir / 'time_info.json', 'w') as f:
            json.dump(time_info, f, indent=2)
        
        logger.info(f"Completed {split_name}: {total_sample_count} total samples ({len(completed_timestamps)} existing + {processed_count} new)")
        return total_sample_count
    
    def check_memory(self):
        """Monitor memory usage"""
        current_memory = psutil.Process().memory_info().rss
        memory_gb = current_memory / (1024**3)
        
        if current_memory > self.memory_threshold * 0.9:
            logger.warning(f"High memory usage: {memory_gb:.2f}GB. Running cleanup...")
            gc.collect()
            new_memory = psutil.Process().memory_info().rss / (1024**3)
            logger.info(f"Memory after cleanup: {new_memory:.2f}GB")
    
    def parse_wrf_time(self, time_str):
        """Parse WRF time format"""
        try:
            if isinstance(time_str, bytes):
                time_str = time_str.decode('utf-8')
            time_str = time_str.replace('_', ' ')
            return pd.to_datetime(time_str)
        except Exception as e:
            logger.error(f"Error parsing time {time_str}: {str(e)}")
            return None
    
    def get_file_time_mapping(self, folder_path, file_pattern):
        """Create mapping from timestamps to file paths"""
        time_to_files = {}

        folder_path = Path(folder_path)
        if not folder_path.exists():
            logger.warning(f"Folder not found: {folder_path}")
            return time_to_files

        files = sorted(folder_path.glob(file_pattern))

        for file in files:
            try:
                with xr.open_dataset(file) as ds:
                    if 'Times' in ds:
                        time = self.parse_wrf_time(ds.Times.values[0])
                        if time:
                            time_to_files[time] = file
            except Exception as e:
                logger.warning(f"Error reading {file}: {str(e)}")

        return time_to_files
    
    def get_time_coordinates(self, folder_path, file_pattern):
        """Get sorted time coordinates from files"""
        time_to_files = self.get_file_time_mapping(folder_path, file_pattern)
        return sorted(time_to_files.keys()), time_to_files
    
    def interpolate_met_em_to_hourly(self, met_em_times, wrf_times, met_em_files):
        """
        Interpolate 3-hourly met_em data to hourly timesteps to match WRF output
        """
        logger.info(f"Interpolating {len(met_em_times)} met_em timesteps to {len(wrf_times)} hourly timesteps")
        
        # Convert to pandas index for easier handling
        met_em_index = pd.DatetimeIndex(met_em_times)
        wrf_index = pd.DatetimeIndex(wrf_times)
        
        # Find WRF times that fall within met_em time range
        valid_wrf_times = wrf_index[(wrf_index >= met_em_index[0]) & 
                                   (wrf_index <= met_em_index[-1])]
        
        logger.info(f"Found {len(valid_wrf_times)} valid WRF times within met_em range")
        
        interpolated_mapping = {}
        
        # For each valid WRF time, find the interpolation weights
        for wrf_time in valid_wrf_times:
            # Find surrounding met_em times
            before_times = met_em_index[met_em_index <= wrf_time]
            after_times = met_em_index[met_em_index >= wrf_time]
            
            if len(before_times) == 0 or len(after_times) == 0:
                continue
            
            time_before = before_times[-1]  
            time_after = after_times[0]  
            
            if time_before == time_after:
                interpolated_mapping[wrf_time] = {
                    'files': [met_em_files[time_before]],
                    'weights': [1.0],
                    'method': 'exact'
                }
            else:
                total_dt = (time_after - time_before).total_seconds()
                weight_after = (wrf_time - time_before).total_seconds() / total_dt
                weight_before = 1.0 - weight_after
                
                interpolated_mapping[wrf_time] = {
                    'files': [met_em_files[time_before], met_em_files[time_after]],
                    'weights': [weight_before, weight_after],
                    'method': 'linear'
                }
        
        logger.info(f"Created interpolation mapping for {len(interpolated_mapping)} timestamps")
        return interpolated_mapping
    
    def determine_spatial_shape(self, sample_file):
        """Determine spatial shape from a sample file"""
        if self.spatial_shape is not None:
            return self.spatial_shape
            
        try:
            with xr.open_dataset(sample_file) as ds:
                for var_name in ['T', 'TT', 'PRES']:
                    if var_name in ds:
                        data = ds[var_name].values
                        if len(data.shape) >= 2:
                            self.spatial_shape = data.shape[-2:]  
                            logger.info(f"Determined spatial shape: {self.spatial_shape}")
                            return self.spatial_shape
                            
                if 'south_north' in ds.dims and 'west_east' in ds.dims:
                    self.spatial_shape = (ds.dims['south_north'], ds.dims['west_east'])
                    logger.info(f"Using grid dimensions for spatial shape: {self.spatial_shape}")
                    return self.spatial_shape
                    
        except Exception as e:
            logger.error(f"Error determining spatial shape from {sample_file}: {str(e)}")
            
        self.spatial_shape = (100, 100)
        logger.warning(f"Using default spatial shape: {self.spatial_shape}")
        return self.spatial_shape
    
    def load_static_features(self, geo_em_path=None):
        """
        Load static features from geo_em files
        
        Args:
            geo_em_path: Optional path to geo_em file for this split. 
                        If None, uses global geo_em path from config.
        """
        if geo_em_path is None and self.static_processor_initialized:
            return self.static_data
        
        if geo_em_path is None:
            geo_em_path = self.paths['geo_em']
        
        logger.info(f"Loading static features from {geo_em_path}")
        
        try:
            geo_em_path = Path(geo_em_path)
            if not geo_em_path.exists():
                logger.warning(f"Geo_em path not found: {geo_em_path}")
                return self._create_dummy_static_data()
            
            if geo_em_path.is_file():
                geo_file = geo_em_path
            else:
                geo_files = list(geo_em_path.glob('geo_em.d0*'))
                if not geo_files:
                    logger.warning(f"No geo_em files found in {geo_em_path}")
                    return self._create_dummy_static_data()
                geo_file = geo_files[0] 
            
            logger.info(f"Loading static data from {geo_file}")
            
            # Determine spatial shape from geo_em file
            if self.spatial_shape is None:
                self.determine_spatial_shape(geo_file)
            
            with xr.open_dataset(geo_file) as ds:
                static_data = {}
                
                # Load basic static variables
                static_vars = {
                    'LU_INDEX': 'LU_INDEX',
                    'HGT_M': 'HGT_M', 
                }
                
                for var_name, nc_name in static_vars.items():
                    if nc_name in ds:
                        data = ds[nc_name].values.squeeze().astype(np.float32)
                        
                        if len(data.shape) > 2:
                            if 'month' in str(ds[nc_name].dims):
                                data = data[0]  
                            else:
                                data = np.mean(data, axis=0) 
                        
                        static_data[var_name] = data
                    else:
                        logger.warning(f"Variable {nc_name} not found in geo_em file")
                        static_data[var_name] = np.zeros(self.spatial_shape, dtype=np.float32)
                
                self.static_data = static_data
                self.static_processor_initialized = True
                
                logger.info(f"Successfully loaded {len(static_data)} static variables")
                return static_data
                
        except Exception as e:
            logger.error(f"Error loading static features: {str(e)}")
            return self._create_dummy_static_data()
    
    def save_inference_info(self):
        """Save all information needed for inference"""
        logger.info("Saving inference information...")
        
        # Create inference info directory
        inference_dir = self.processed_path / 'inference_info'
        inference_dir.mkdir(parents=True, exist_ok=True)
        
        # Save normalization parameters
        normalization_file = inference_dir / 'normalization_params.json'
        normalization_data = {
            'normalization_params': self.normalization_params,
            'method': 'standard',
            'spatial_shape': self.spatial_shape,
            'temporal_interpolation': {
                'met_em_frequency_hours': self.met_em_frequency.total_seconds() / 3600,
                'wrf_frequency_hours': self.wrf_frequency.total_seconds() / 3600,
                'interpolation_method': 'linear'
            },
            'parallel_processing': {
                'num_workers': self.num_workers
            },
            'created_at': pd.Timestamp.now().isoformat(),
            'note': 'Use these parameters to normalize input data and denormalize predictions during inference'
        }
        
        with open(normalization_file, 'w') as f:
            json.dump(normalization_data, f, indent=2)
        logger.info(f"Saved normalization parameters to {normalization_file}")
        
        # Save variable configuration
        variable_config = {
            'input_variables': [{'name': name, 'is_3d': is_3d} for name, is_3d in self.input_vars],
            'output_variables': [{'name': name, 'is_3d': is_3d} for name, is_3d in self.output_vars],
            'variable_bounds': self.validation_config.get('bounds', {}),
            'input_levels': self.input_levels,
            'output_levels': self.output_levels,
            'spatial_shape': self.spatial_shape,
            'level_coordinates': {
                'input': self.input_level_coords.tolist(),
                'output': self.output_level_coords.tolist()
            }
        }
        
        variable_file = inference_dir / 'variable_config.json'
        with open(variable_file, 'w') as f:
            json.dump(variable_config, f, indent=2)
        logger.info(f"Saved variable configuration to {variable_file}")
        
        logger.info("Inference information saved successfully")
    
    def process_all_data_with_resume(self, force_restart=False, target_split=None):
        """Process all data splits"""
        try:
            total_samples = {}
            
            # Define splits to process
            splits_to_process = [
                ('training', self.paths['training']['met_em'], self.paths['training']['wrf_output']),
                ('test_typical', self.paths['test_typical']['met_em'], self.paths['test_typical']['wrf_output']),
                ('test_extreme', self.paths['test_extreme']['met_em'], self.paths['test_extreme']['wrf_output'])
            ]
            
            if target_split:
                splits_to_process = [(name, met_em, wrf_out) for name, met_em, wrf_out in splits_to_process 
                                   if name == target_split]
            
            for split_name, met_em_path, wrf_output_path in splits_to_process:
                logger.info(f"\n{'='*60}")
                logger.info(f"Processing {split_name.upper()} split (resumable)")
                logger.info(f"{'='*60}")
                
                try:
                    processed = self.process_data_split_with_resume(
                        split_name, met_em_path, wrf_output_path, 
                        force_restart=force_restart)
                    total_samples[split_name] = processed
                    
                    if processed == 0:
                        logger.warning(f"No samples processed for {split_name}")
                    else:
                        logger.info(f"Successfully processed {processed} total samples for {split_name}")
                        
                except Exception as e:
                    logger.error(f"Error processing {split_name}: {str(e)}")
                    total_samples[split_name] = 0
                    continue
            
            # Summary
            logger.info(f"\n{'='*60}")
            logger.info("RESUMABLE PREPROCESSING SUMMARY")
            logger.info(f"{'='*60}")
            
            for split_name, count in total_samples.items():
                logger.info(f"{split_name:15}: {count:6d} samples")
            
            total = sum(total_samples.values())
            logger.info(f"{'TOTAL':15}: {total:6d} samples")
            
            if total > 0:
                logger.info("âœ… Resumable preprocessing completed successfully!")
                logger.info(f"âœ… Workers used: {self.num_workers}")
                logger.info(f"âœ… Temporal interpolation: {self.met_em_frequency.total_seconds()/3600:.0f}H â†’ {self.wrf_frequency.total_seconds()/3600:.0f}H")
                logger.info(f"âœ… Spatial shape: {self.spatial_shape} (original, no standardization)")
                logger.info(f"âœ… Static features loaded from: {self.paths['geo_em']}")
                
                # Save all inference information
                self.save_inference_info()
            else:
                logger.error("âŒ No samples were processed!")
                
        except Exception as e:
            logger.error(f"Error during resumable preprocessing: {str(e)}")
            raise
    

def main():
    parser = argparse.ArgumentParser(description='Resumable WRF preprocessor with global normalization')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (overrides config)')
    parser.add_argument('--workers', type=int, default=12,
                       help='Number of parallel workers (default: 12)')
    parser.add_argument('--force_restart', action='store_true',
                       help='Force restart from beginning (ignore existing samples)')
    parser.add_argument('--split', type=str, default=None,
                       help='Process only specific split: training, test_typical... etc.')
    args = parser.parse_args()
    
    start_time = time.time()
    logger.info("Starting resumable WRF data preprocessing with GLOBAL NORMALIZATION")
    
    try:
        # Load config
        with open(args.config) as f:
            config = yaml.safe_load(f)
        
        # Override output directory if specified
        if args.output_dir:
            config['data']['paths']['processed'] = args.output_dir
            logger.info(f"Using output directory: {args.output_dir}")
        
        # Override number of workers
        if 'preprocessing' not in config:
            config['preprocessing'] = {}
        config['preprocessing']['parallel_workers'] = args.workers
        logger.info(f"Using {args.workers} parallel workers")
        
        if args.force_restart:
            logger.info("âš ï¸  FORCE RESTART mode - will ignore existing samples")
        
        # Set start method for multiprocessing
        mp.set_start_method('spawn', force=True)
        
        # Initialize resumable preprocessor
        preprocessor = ResumableWRFPreprocessor(args.config)
        
        all_splits = []
        
        if 'training' in config['data']['paths']:
            training_config = config['data']['paths']['training']
            all_splits.append((
                'training',
                training_config['met_em'],
                training_config.get('wrf_output', None),  # Optional for inference
                training_config.get('geo_em', None)  # Optional per-split geo_em
            ))
        
        for split_name, split_config in config['data']['paths'].items():
            if split_name not in ['training', 'processed', 'geo_em']: 
                if isinstance(split_config, dict) and 'met_em' in split_config:
                    all_splits.append((
                        split_name,
                        split_config['met_em'],
                        split_config.get('wrf_output', None),  # Optional for inference
                        split_config.get('geo_em', None)  # Optional per-split geo_em
                    ))
        
        if args.split:
            requested_splits = [(name, met_em, wrf_out, geo_em) 
                               for name, met_em, wrf_out, geo_em in all_splits 
                               if name == args.split]
            if not requested_splits:
                logger.error(f"Invalid split name: {args.split}")
                return 1
            
            if args.split != 'training':
                # Check if training normalization params exist
                training_norm_file = Path(config['data']['paths']['processed']) / 'inference_info' / 'normalization_params.json'
                if not training_norm_file.exists():
                    logger.warning(f"Training normalization parameters not found at {training_norm_file}")
                    logger.warning("Processing training split first to compute global statistics...")
                    # Add training split to be processed first
                    training_split = [s for s in all_splits if s[0] == 'training']
                    all_splits = training_split + requested_splits
                else:
                    all_splits = requested_splits
            else:
                all_splits = requested_splits
        
        # Process splits in order
        total_samples = {}
        for split_name, met_em_path, wrf_output_path, split_geo_em in all_splits:
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing {split_name.upper()} split")
            logger.info(f"{'='*60}")
            
            try:
                processed = preprocessor.process_data_split_with_resume(
                    split_name, met_em_path, wrf_output_path, 
                    force_restart=args.force_restart,
                    split_geo_em=split_geo_em)  # Pass split-specific geo_em
                total_samples[split_name] = processed
                
                if processed == 0:
                    logger.warning(f"No samples processed for {split_name}")
                else:
                    logger.info(f"Successfully processed {processed} total samples for {split_name}")
                    
            except Exception as e:
                logger.error(f"Error processing {split_name}: {str(e)}")
                total_samples[split_name] = 0
                continue
        
        # Summary
        logger.info(f"\n{'='*60}")
        logger.info("RESUMABLE PREPROCESSING SUMMARY")
        logger.info(f"{'='*60}")
        
        for split_name, count in total_samples.items():
            logger.info(f"{split_name:15}: {count:6d} samples")
        
        total = sum(total_samples.values())
        logger.info(f"{'TOTAL':15}: {total:6d} samples")
        
        if total > 0:
            logger.info("âœ… Resumable preprocessing completed successfully!")
            
            # Save all inference information
            preprocessor.save_inference_info()
        else:
            logger.error("âŒ No samples were processed!")
            
        # Calculate total time
        total_time = time.time() - start_time
        hours, remainder = divmod(total_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        logger.info(f"Preprocessing complete! Total time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
        
    except Exception as e:
        logger.error(f"Resumable preprocessing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())