#!/usr/bin/env python
"""WRF U-Net Model Architecture with Adaptive Input Channels and Numerical Stability"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import logging
import numpy as np
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.channels = channels
    
    def forward(self, x):
        batch_size, _, h, w = x.size()
        device = x.device
        
        y_pos = torch.linspace(-1, 1, h, device=device).view(-1, 1).expand(h, w)
        x_pos = torch.linspace(-1, 1, w, device=device).view(1, -1).expand(h, w)
        
        pos_channels = []
        for i in range(self.channels // 2):
            freq = 2 ** i
            pos_channels.append(torch.sin(freq * math.pi * y_pos))
            pos_channels.append(torch.cos(freq * math.pi * x_pos))
        
        pos_encoding = torch.stack(pos_channels[:self.channels], dim=0)
        pos_encoding = pos_encoding.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        return torch.cat([x, pos_encoding], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout2d(dropout_rate)
        self.residual = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
        self.activation = nn.SiLU(inplace=True)
    
    def forward(self, x):
        residual = self.residual(x)
        x = self.activation(self.norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.norm2(self.conv2(x))
        return self.activation(x + residual)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
    
    def forward(self, x):
        if x.size(2) > 32:  # Skip attention for large feature maps
            return x
        
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm).reshape(b, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv.unbind(1)
        
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1)
        out = out.reshape(b, c, h, w)
        
        return x + self.proj(out)


class WRFUNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Calculate expected channels from config
        self._calculate_channels()
        
        # Architecture configuration
        arch_config = config['model']['architecture']
        base_channels = arch_config['base_channels']
        multipliers = arch_config['channel_multipliers']
        features = [base_channels * m for m in multipliers]
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(channels=8)
        
        # Try to detect actual input channels from data if available
        actual_input_channels = self._detect_actual_input_channels()
        if actual_input_channels is not None:
            logger.info(f"Detected actual input channels from data: {actual_input_channels}")
            logger.info(f"Expected input channels from config: {self.input_channels}")
            if actual_input_channels != self.input_channels:
                logger.warning(f"Channel mismatch! Using actual: {actual_input_channels} instead of expected: {self.input_channels}")
                self.input_channels = actual_input_channels
        
        # Input projection - adapt to actual number of channels
        self.input_proj = nn.Conv2d(self.input_channels + 8, base_channels, 3, padding=1)
        
        logger.info(f"Model initialized with {self.input_channels} base input channels (+8 positional = {self.input_channels + 8} total)")
        logger.info(f"Output channels: {self.output_channels}")
        
        # Encoder
        self.encoder = nn.ModuleList()
        self.downsample = nn.ModuleList()
        self.attention = nn.ModuleList()
        
        in_ch = base_channels
        for i, out_ch in enumerate(features):
            self.encoder.append(ResidualBlock(in_ch, out_ch, arch_config['dropout_rate']))
            self.downsample.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            
            if i in arch_config['attention_layers']:
                self.attention.append(AttentionBlock(out_ch, arch_config['attention_heads']))
            else:
                self.attention.append(nn.Identity())
            in_ch = out_ch
        
        # Bottleneck
        bottleneck_ch = features[-1] * 2
        self.bottleneck = nn.Sequential(
            ResidualBlock(features[-1], bottleneck_ch, arch_config['dropout_rate']),
            AttentionBlock(bottleneck_ch, 16)
        )
        
        # Decoder
        self.decoder = nn.ModuleList()
        self.upsample = nn.ModuleList()
        
        for i in range(len(features)):
            in_ch = bottleneck_ch if i == 0 else features[-(i)]
            out_ch = features[-(i+1)]
            
            self.upsample.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(in_ch, out_ch, 3, padding=1)
                )
            )
            self.decoder.append(ResidualBlock(out_ch * 2, out_ch, arch_config['dropout_rate']))
        
        # Output projection
        self.output_proj = nn.Conv2d(features[0], self.output_channels, 1)
        
        # Initialize loss components based on configuration
        loss_config = config['model']['loss']
        
        # MBC loss
        if loss_config.get('mbc_enabled', False):
            self.mbc_loss = MBCLoss(config)
        else:
            self.mbc_loss = None
        
        # Spatial Gradient loss (for preserving weather fronts and boundaries)
        if loss_config.get('gradient_enabled', False):
            self.gradient_loss = SpatialGradientLoss(config)
        else:
            self.gradient_loss = None
        
        # Multi-scale Structural loss (for pattern matching at different scales)
        if loss_config.get('multiscale_enabled', False):
            self.multiscale_loss = MultiScaleStructuralLoss(config)
        else:
            self.multiscale_loss = None
        
        # Local Patch loss (for fine-scale feature alignment)
        if loss_config.get('patch_enabled', False):
            self.patch_loss = LocalPatchLoss(config)
        else:
            self.patch_loss = None
        
        logger.info("Loss function configuration:")
        logger.info(f"  MSE: Enabled (weight={loss_config.get('mse_weight', 1.0)})")
        logger.info(f"  MBC: {loss_config.get('mbc_enabled', False)} (weight={loss_config.get('mbc_weight', 0.0)})")
        logger.info(f"  Gradient: {loss_config.get('gradient_enabled', False)} (weight={loss_config.get('gradient_weight', 0.0)})")
        logger.info(f"  Multi-scale: {loss_config.get('multiscale_enabled', False)} (weight={loss_config.get('multiscale_weight', 0.0)})")
        logger.info(f"  Patch: {loss_config.get('patch_enabled', False)} (weight={loss_config.get('patch_weight', 0.0)})")
    
    def _calculate_channels(self):
        """Calculate expected channels from configuration"""
        input_vars = self.config['data']['variables']['input']
        output_vars = self.config['data']['variables']['output']
        
        # Get the number of levels from config (10 for new preprocessing, 39 for old)
        num_levels = self.config['data'].get('levels', 39)  # Default to 39 for backward compatibility
        
        # Handle static features flag
        use_static = self.config['model'].get('use_static_features', True)
        
        # Separate dynamic and static variables
        dynamic_input_vars = [v for v in input_vars if not v['name'].startswith('static_')]
        static_input_vars = [v for v in input_vars if v['name'].startswith('static_')]
        
        # Calculate dynamic channels (always included)
        dynamic_channels = sum(num_levels if v.get('is_3d', True) else 1 for v in dynamic_input_vars)
        
        # Calculate static channels (conditionally included)
        static_channels = sum(num_levels if v.get('is_3d', True) else 1 for v in static_input_vars)
        
        # Total input channels depends on use_static_features flag
        if use_static:
            self.input_channels = dynamic_channels + static_channels
            logger.info(f"Including static features: {static_channels} static channels")
        else:
            self.input_channels = dynamic_channels
            logger.info(f"Excluding static features: {static_channels} static channels excluded")
        
        # Output channels - MUST use the same num_levels from config
        self.output_channels = sum(num_levels if v.get('is_3d', True) else 1 for v in output_vars)
        
        logger.info(f"Model channel calculation:")
        logger.info(f"  Number of vertical levels: {num_levels}")
        logger.info(f"  Dynamic input channels: {dynamic_channels}")
        logger.info(f"  Static input channels: {static_channels}")
        logger.info(f"  Use static features: {use_static}")
        logger.info(f"  Total input channels: {self.input_channels}")
        logger.info(f"  Output channels: {self.output_channels}")
    
    def _detect_actual_input_channels(self):
        """Try to detect actual input channels from preprocessed data"""
        try:
            # Check if we should exclude static features
            use_static = self.config['model'].get('use_static_features', True)
            num_levels = self.config['data'].get('levels', 10)
            
            # Look for processed data path
            processed_path = Path(self.config['data']['paths']['processed'])
            
            # Try to find a sample file to check dimensions
            for split in ['training_preprocessed', 'test_typical_preprocessed', 'test_extreme_preprocessed']:
                split_path = processed_path / split
                if split_path.exists():
                    sample_files = list(split_path.glob('sample_*.npz'))
                    if sample_files:
                        # Load first sample to check shape
                        with np.load(sample_files[0]) as data:
                            input_shape = data['input'].shape
                            file_channels = input_shape[0]  # First dimension is channels
                            logger.info(f"Detected input shape from {sample_files[0].name}: {input_shape}")
                            
                            # CRITICAL FIX: Adjust for static feature exclusion
                            if not use_static:
                                # Files have 53 channels (51 dynamic + 2 static)
                                # When use_static=False, we only use 51
                                if file_channels == 53:
                                    actual_channels = 51  # Exclude 2 static channels
                                    logger.info(f"Excluding static features: using {actual_channels} channels instead of {file_channels}")
                                else:
                                    # Try to determine dynamic channels
                                    # Assume last 2 channels are static for 10-level data
                                    actual_channels = file_channels - 2
                                    logger.info(f"Excluding 2 static channels: using {actual_channels} of {file_channels}")
                            else:
                                actual_channels = file_channels
                                logger.info(f"Using all {actual_channels} channels from file")
                            
                            return actual_channels
                
            # Also check for var_info.json
            for split in ['training_preprocessed', 'test_typical_preprocessed', 'test_extreme_preprocessed']:
                var_info_path = processed_path / split / 'var_info.json'
                if var_info_path.exists():
                    with open(var_info_path, 'r') as f:
                        var_info = json.load(f)
                        if 'input' in var_info:
                            # Calculate channels from actual variable list
                            dynamic_channels = 0
                            static_channels = 0
                            
                            for var in var_info['input']:
                                num_channels = num_levels if var.get('is_3d', False) else 1
                                if var['name'].startswith('static_'):
                                    static_channels += num_channels
                                else:
                                    dynamic_channels += num_channels
                            
                            # Return based on use_static_features
                            if use_static:
                                actual_channels = dynamic_channels + static_channels
                            else:
                                actual_channels = dynamic_channels
                            
                            logger.info(f"Detected {actual_channels} input channels from var_info.json (use_static={use_static})")
                            return actual_channels
                
        except Exception as e:
            logger.debug(f"Could not detect actual input channels: {e}")
        
        return None
    
    def forward(self, x):
        # Check for NaN in input
        if torch.isnan(x).any():
            logger.error("NaN detected in input!")
            # Replace NaN with zeros as emergency fallback
            x = torch.nan_to_num(x, nan=0.0)
        
        # Check input channels on first forward pass
        if x.shape[1] != self.input_channels:
            logger.warning(f"Input has {x.shape[1]} channels but model expects {self.input_channels}")
            # DON'T update the expected channels - this was causing the issue
            # self.input_channels = x.shape[1]  # REMOVE THIS LINE
        
        # Add positional encoding
        x = self.pos_encoder(x)
        x = self.input_proj(x)
        
        # Encoder
        skip_connections = []
        for encoder, downsample, attention in zip(self.encoder, self.downsample, self.attention):
            x = encoder(x)
            x = attention(x)
            skip_connections.append(x)
            x = downsample(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        for i, (upsample, decoder) in enumerate(zip(self.upsample, self.decoder)):
            x = upsample(x)
            skip = skip_connections[-(i+1)]
            
            # Handle size mismatch
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)
        
        output = self.output_proj(x)
        
        # Check for NaN in output
        if torch.isnan(output).any():
            logger.error("NaN detected in model output!")
            # Replace with zeros to prevent propagation
            output = torch.nan_to_num(output, nan=0.0)
        
        return output
    
    def compute_loss(self, pred, target):
        """
        Compute combined loss with multiple components for better spatial agreement.
        With enhanced numerical stability.
        """
        loss_dict = {}
        loss_config = self.config['model']['loss']
        
        # Check for NaN in inputs
        if torch.isnan(pred).any() or torch.isnan(target).any():
            logger.error("NaN detected in loss computation inputs!")
            # Return safe loss values
            loss_dict['mse'] = torch.tensor(1.0, device=pred.device)
            loss_dict['gradient'] = torch.tensor(0.0, device=pred.device)
            loss_dict['multiscale'] = torch.tensor(0.0, device=pred.device)
            loss_dict['patch'] = torch.tensor(0.0, device=pred.device)
            loss_dict['mbc'] = torch.tensor(0.0, device=pred.device)
            loss_dict['total'] = torch.tensor(1.0, device=pred.device)
            return loss_dict
        
        # MSE loss (base loss)
        mse_weight = loss_config.get('mse_weight', 1.0)
        
        # Option to use L1 instead of L2 for MSE (L1 preserves edges better)
        mse_type = loss_config.get('mse_type', 'l2')
        if mse_type == 'l1':
            mse_loss = F.l1_loss(pred, target)
        else:
            mse_loss = F.mse_loss(pred, target)
        
        # Check for NaN in MSE loss
        if torch.isnan(mse_loss):
            logger.warning("NaN in MSE loss, using fallback value")
            mse_loss = torch.tensor(1.0, device=pred.device)
        
        loss_dict['mse'] = mse_loss
        total_loss = mse_weight * mse_loss
        
        # Gradient loss (preserve spatial gradients) with NaN protection
        if self.gradient_loss is not None:
            try:
                gradient_loss = self.gradient_loss(pred, target)
                if torch.isnan(gradient_loss):
                    logger.warning("NaN in gradient loss, skipping")
                    gradient_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in gradient loss: {e}")
                gradient_loss = torch.tensor(0.0, device=pred.device)
            
            gradient_weight = loss_config.get('gradient_weight', 0.1)
            loss_dict['gradient'] = gradient_loss
            total_loss += gradient_weight * gradient_loss
        else:
            loss_dict['gradient'] = torch.tensor(0.0, device=pred.device)
        
        # Multi-scale structural loss with NaN protection
        if self.multiscale_loss is not None:
            try:
                multiscale_loss = self.multiscale_loss(pred, target)
                if torch.isnan(multiscale_loss):
                    logger.warning("NaN in multiscale loss, skipping")
                    multiscale_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in multiscale loss: {e}")
                multiscale_loss = torch.tensor(0.0, device=pred.device)
            
            multiscale_weight = loss_config.get('multiscale_weight', 0.1)
            loss_dict['multiscale'] = multiscale_loss
            total_loss += multiscale_weight * multiscale_loss
        else:
            loss_dict['multiscale'] = torch.tensor(0.0, device=pred.device)
        
        # Local patch loss with NaN protection
        if self.patch_loss is not None:
            try:
                patch_loss = self.patch_loss(pred, target)
                if torch.isnan(patch_loss):
                    logger.warning("NaN in patch loss, skipping")
                    patch_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in patch loss: {e}")
                patch_loss = torch.tensor(0.0, device=pred.device)
            
            patch_weight = loss_config.get('patch_weight', 0.05)
            loss_dict['patch'] = patch_loss
            total_loss += patch_weight * patch_loss
        else:
            loss_dict['patch'] = torch.tensor(0.0, device=pred.device)
        
        # MBC loss (correlation structure) with NaN protection
        if self.mbc_loss is not None:
            try:
                mbc_loss = self.mbc_loss(pred, target)
                if torch.isnan(mbc_loss):
                    logger.warning("NaN in MBC loss, skipping")
                    mbc_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in MBC loss: {e}")
                mbc_loss = torch.tensor(0.0, device=pred.device)
            
            mbc_weight = loss_config.get('mbc_weight', 0.0)
            loss_dict['mbc'] = mbc_loss
            total_loss += mbc_weight * mbc_loss
        else:
            loss_dict['mbc'] = torch.tensor(0.0, device=pred.device)
        
        # Final NaN check
        if torch.isnan(total_loss):
            logger.error("NaN in total loss! Using MSE only")
            total_loss = mse_loss
        
        loss_dict['total'] = total_loss
        
        return loss_dict

class MBCLoss(nn.Module):
    """
    MBC Loss with Energy Distance + KL Divergence + Quantile Mapping
    
    Based on: Cannon, A.J. (2018). Multivariate quantile mapping bias correction
    
    For each atmospheric pressure level:
      1. Energy Distance: Measures multivariate distributional discrepancy (Eq. 4 in paper)
      2. KL Divergence: Measures marginal distribution matching per variable
      3. Quantile Mapping Distance: Measures how well predictions map to target quantiles
    """
    def __init__(self, config):
        super().__init__()
        self.spatial_samples = config['model']['loss']['mbc_spatial_samples']
        self.eps = 1e-8
        
        # Weights for three metrics
        self.weight_energy = config['model']['loss'].get('mbc_weight_energy', 0.33)
        self.weight_kl = config['model']['loss'].get('mbc_weight_kl', 0.33)
        self.weight_qmap = config['model']['loss'].get('mbc_weight_qmap', 0.34)
        
        # For KL divergence histogram estimation
        self.num_bins = 50
        
        # For quantile mapping
        self.n_quantiles = config['model']['loss'].get('mbc_n_quantiles', 99)
        self.quantile_levels = torch.linspace(0.01, 0.99, self.n_quantiles)
        
        # Get data configuration
        self.num_levels = config['data'].get('levels', 10)
        output_vars = config['data']['variables']['output']
        output_vars_3d = [v for v in output_vars if v.get('is_3d', True)]
        output_vars_2d = [v for v in output_vars if not v.get('is_3d', True)]
        
        self.num_3d_variables = len(output_vars_3d)
        self.num_2d_variables = len(output_vars_2d)
        self.total_output_channels = self.num_3d_variables * self.num_levels + self.num_2d_variables
        
        logger.info("="*60)
        logger.info("MBC Loss with Quantile Mapping initialized")
        logger.info(f"  Metrics: Energy Distance ({self.weight_energy:.2f}) + KL Divergence ({self.weight_kl:.2f}) + Quantile Mapping ({self.weight_qmap:.2f})")
        logger.info(f"  Levels: {self.num_levels}")
        logger.info(f"  3D variables: {self.num_3d_variables}, 2D variables: {self.num_2d_variables}")
        logger.info(f"  Spatial samples: {self.spatial_samples}, KL bins: {self.num_bins}, Quantiles: {self.n_quantiles}")
        logger.info("="*60)
    
    def forward(self, pred, target):
        """
        Compute MBC loss for each level separately
        
        Args:
            pred: [batch, channels, height, width]
            target: [batch, channels, height, width]
        
        Returns:
            total_loss: scalar tensor
        """
        try:
            batch_size, total_channels, height, width = pred.shape
            
            # Validate channel count
            if total_channels != self.total_output_channels:
                logger.warning(f"Channel mismatch: expected {self.total_output_channels}, got {total_channels}")
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
            # Split 3D and 2D variables
            channels_3d = self.num_3d_variables * self.num_levels
            pred_3d = pred[:, :channels_3d, :, :]
            target_3d = target[:, :channels_3d, :, :]
            pred_2d = pred[:, channels_3d:, :, :]
            target_2d = target[:, channels_3d:, :, :]
            
            # Reshape to [batch, level, variable, height, width]
            pred_3d_reshaped = pred_3d.reshape(batch_size, self.num_3d_variables, self.num_levels, height, width)
            pred_3d_reshaped = pred_3d_reshaped.transpose(1, 2)  # -> [batch, level, variable, h, w]
            target_3d_reshaped = target_3d.reshape(batch_size, self.num_3d_variables, self.num_levels, height, width)
            target_3d_reshaped = target_3d_reshaped.transpose(1, 2)
            
            # Compute loss for each level
            total_loss = 0.0
            valid_levels = 0
            
            for level_idx in range(self.num_levels):
                pred_level = pred_3d_reshaped[:, level_idx, :, :, :]  # [batch, vars, h, w]
                target_level = target_3d_reshaped[:, level_idx, :, :, :]
                
                # Energy Distance for this level (multivariate)
                energy_loss = self._energy_distance(pred_level, target_level)
                
                # KL Divergence for this level (per variable)
                kl_loss = self._kl_divergence(pred_level, target_level)
                
                # Quantile Mapping Distance for this level
                qmap_loss = self._quantile_mapping_loss(pred_level, target_level)
                
                # Combine valid components
                level_loss = 0.0
                total_weight = 0.0
                
                if energy_loss is not None:
                    level_loss += self.weight_energy * energy_loss
                    total_weight += self.weight_energy
                
                if kl_loss is not None:
                    level_loss += self.weight_kl * kl_loss
                    total_weight += self.weight_kl
                
                if qmap_loss is not None:
                    level_loss += self.weight_qmap * qmap_loss
                    total_weight += self.weight_qmap
                
                if total_weight > 0:
                    total_loss = total_loss + level_loss
                    valid_levels += 1
            
            # Normalize by number of valid levels
            if valid_levels > 0:
                total_loss = total_loss / valid_levels
            else:
                logger.warning("No valid levels computed - returning zero loss")
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
            # Clamp to reasonable range
            total_loss = torch.clamp(total_loss, min=0.0, max=1000.0)
            
            return total_loss
            
        except Exception as e:
            logger.error(f"Error in MBCLoss: {str(e)}")
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
    
    def _energy_distance(self, pred, target):
        """
        Compute Energy Distance (Eq. 4 from Cannon 2018)
        
        D²(F,G) = 2E‖x−y‖ − E‖x−x'‖ − E‖y−y'‖
        
        Args:
            pred: [batch, num_variables, height, width]
            target: [batch, num_variables, height, width]
        
        Returns:
            energy_dist: scalar tensor or None if failed
        """
        try:
            batch_size, num_vars, height, width = pred.shape
            
            # Handle single variable case
            if num_vars == 1:
                return F.l1_loss(pred, target)
            
            # Flatten spatial dimensions and subsample
            # Shape: [batch * h * w, num_vars]
            pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, num_vars)
            target_flat = target.permute(0, 2, 3, 1).reshape(-1, num_vars)
            
            num_samples = pred_flat.shape[0]
            
            # Subsample to prevent OOM
            max_samples = min(self.spatial_samples, num_samples)
            if num_samples > max_samples:
                indices = torch.randperm(num_samples, device=pred.device)[:max_samples]
                pred_flat = pred_flat[indices]
                target_flat = target_flat[indices]
                num_samples = max_samples
            
            # Term 1: Cross distances E‖x−y‖
            # Compute pairwise distances between pred and target
            diff_cross = pred_flat.unsqueeze(1) - target_flat.unsqueeze(0)  # [n, n, vars]
            dist_cross = torch.sqrt((diff_cross ** 2).sum(dim=2) + self.eps)  # [n, n]
            cross_term = 2.0 * dist_cross.mean()
            
            # Term 2: Pred self-distances E‖x−x'‖
            diff_pred = pred_flat.unsqueeze(1) - pred_flat.unsqueeze(0)
            dist_pred = torch.sqrt((diff_pred ** 2).sum(dim=2) + self.eps)
            pred_term = dist_pred.mean()
            
            # Term 3: Target self-distances E‖y−y'‖
            diff_target = target_flat.unsqueeze(1) - target_flat.unsqueeze(0)
            dist_target = torch.sqrt((diff_target ** 2).sum(dim=2) + self.eps)
            target_term = dist_target.mean()
            
            # Energy distance
            energy_dist = cross_term - pred_term - target_term
            energy_dist = torch.abs(energy_dist)  # Take absolute value for stability
            
            # Validate
            if torch.isnan(energy_dist) or torch.isinf(energy_dist):
                logger.warning("Energy distance produced NaN/Inf")
                return None
            
            return energy_dist
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                logger.warning("OOM in energy distance")
                torch.cuda.empty_cache()
            return None
        except Exception as e:
            logger.warning(f"Energy distance error: {str(e)}")
            return None
    
    def _kl_divergence(self, pred, target):
        """
        Compute KL Divergence per variable using histogram estimation
        
        KL(P||Q) = Σ P(i)·log(P(i)/Q(i))
        
        For continuous distributions, we estimate P and Q using histograms
        Average across all variables at this level
        
        Args:
            pred: [batch, num_variables, height, width]
            target: [batch, num_variables, height, width]
        
        Returns:
            kl_div: scalar tensor or None if failed
        """
        try:
            batch_size, num_vars, height, width = pred.shape
            
            total_kl = 0.0
            valid_vars = 0
            
            for var_idx in range(num_vars):
                # Get this variable's data
                pred_var = pred[:, var_idx, :, :].reshape(-1)  # Flatten
                target_var = target[:, var_idx, :, :].reshape(-1)
                
                # Skip if insufficient variation
                if pred_var.std() < self.eps or target_var.std() < self.eps:
                    continue
                
                # Compute histogram bounds (shared range)
                min_val = torch.min(pred_var.min(), target_var.min())
                max_val = torch.max(pred_var.max(), target_var.max())
                
                # Small buffer to ensure all values are within range
                range_buffer = (max_val - min_val) * 0.01
                min_val = min_val - range_buffer
                max_val = max_val + range_buffer
                
                # Compute histograms
                pred_hist = torch.histc(pred_var, bins=self.num_bins, min=min_val.item(), max=max_val.item())
                target_hist = torch.histc(target_var, bins=self.num_bins, min=min_val.item(), max=max_val.item())
                
                # Normalize to probability distributions
                pred_prob = pred_hist / (pred_hist.sum() + self.eps)
                target_prob = target_hist / (target_hist.sum() + self.eps)
                
                # Add small epsilon to avoid log(0)
                pred_prob = pred_prob + self.eps
                target_prob = target_prob + self.eps
                
                # Renormalize after adding epsilon
                pred_prob = pred_prob / pred_prob.sum()
                target_prob = target_prob / target_prob.sum()
                
                # Compute KL divergence: KL(target||pred)
                # We want pred to match target, so we compute KL(target||pred)
                kl = (target_prob * torch.log(target_prob / pred_prob)).sum()
                
                # Validate
                if not torch.isnan(kl) and not torch.isinf(kl) and kl >= 0:
                    total_kl = total_kl + kl
                    valid_vars += 1
            
            if valid_vars > 0:
                return total_kl / valid_vars
            else:
                return None
                
        except Exception as e:
            logger.warning(f"KL divergence error: {str(e)}")
            return None
    
    def _quantile_mapping_loss(self, pred, target):
        """
        Compute Quantile Mapping Distance
        
        Measures L1 distance between prediction quantiles and target quantiles
        This encourages the model to produce distributions that match the target
        
        Args:
            pred: [batch, num_variables, height, width]
            target: [batch, num_variables, height, width]
        
        Returns:
            qmap_loss: scalar tensor or None if failed
        """
        try:
            batch_size, num_vars, height, width = pred.shape
            
            total_qmap_loss = 0.0
            valid_vars = 0
            
            for var_idx in range(num_vars):
                # Get this variable's data: [batch, height, width]
                pred_var = pred[:, var_idx, :, :]
                target_var = target[:, var_idx, :, :]
                
                # Flatten spatial dimensions: [batch, height*width]
                pred_flat = pred_var.reshape(batch_size, -1)
                target_flat = target_var.reshape(batch_size, -1)
                
                # Skip if insufficient variation
                if pred_flat.std() < self.eps or target_flat.std() < self.eps:
                    continue
                
                # Compute quantiles for prediction and target
                # Shape: [n_quantiles, batch]
                pred_quantiles = torch.quantile(
                    pred_flat,
                    self.quantile_levels.to(pred.device),
                    dim=1,
                    keepdim=False
                )
                
                target_quantiles = torch.quantile(
                    target_flat,
                    self.quantile_levels.to(pred.device),
                    dim=1,
                    keepdim=False
                )
                
                # Compute L1 distance between quantiles
                qmap_var_loss = F.l1_loss(pred_quantiles, target_quantiles)
                
                # Validate
                if not torch.isnan(qmap_var_loss) and not torch.isinf(qmap_var_loss):
                    total_qmap_loss = total_qmap_loss + qmap_var_loss
                    valid_vars += 1
            
            if valid_vars > 0:
                return total_qmap_loss / valid_vars
            else:
                return None
                
        except Exception as e:
            logger.warning(f"Quantile mapping loss error: {str(e)}")
            return None


class SpatialGradientLoss(nn.Module):
    """
    Compute loss on spatial gradients to preserve sharp features and boundaries.
    Memory-efficient version that processes channels in chunks.
    """
    def __init__(self, config):
        super().__init__()
        self.weight = config['model']['loss'].get('gradient_weight', 0.1)
        self.eps = 1e-8  # For numerical stability
        self.chunk_size = 32  # Process channels in chunks to save memory
        
        # Sobel filters for computing gradients
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        # Normalize Sobel filters
        sobel_x = sobel_x / 8.0  # Sum of absolute values
        sobel_y = sobel_y / 8.0
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def compute_gradients_chunked(self, x):
        """Compute spatial gradients in chunks to save memory"""
        b, c, h, w = x.shape
        
        # Clamp input to reasonable range to prevent overflow
        x = torch.clamp(x, -100, 100)
        
        # Process channels in chunks
        grad_x_list = []
        grad_y_list = []
        grad_mag_list = []
        
        for start_idx in range(0, c, self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, c)
            x_chunk = x[:, start_idx:end_idx]
            
            # Reshape chunk for convolution
            chunk_b, chunk_c, chunk_h, chunk_w = x_chunk.shape
            x_reshaped = x_chunk.reshape(chunk_b * chunk_c, 1, chunk_h, chunk_w)
            
            # Compute gradients with padding to maintain size
            grad_x = F.conv2d(x_reshaped, self.sobel_x, padding=1)
            grad_y = F.conv2d(x_reshaped, self.sobel_y, padding=1)
            
            # Reshape back
            grad_x = grad_x.view(chunk_b, chunk_c, chunk_h, chunk_w)
            grad_y = grad_y.view(chunk_b, chunk_c, chunk_h, chunk_w)
            
            # Compute gradient magnitude with numerical stability
            grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + self.eps)
            
            # Clamp gradient magnitude to prevent extreme values
            grad_mag = torch.clamp(grad_mag, 0, 10)
            
            grad_x_list.append(grad_x)
            grad_y_list.append(grad_y)
            grad_mag_list.append(grad_mag)
            
            # Clear intermediate results to save memory
            del x_reshaped
        
        # Concatenate all chunks
        grad_x = torch.cat(grad_x_list, dim=1)
        grad_y = torch.cat(grad_y_list, dim=1)
        grad_mag = torch.cat(grad_mag_list, dim=1)
        
        return grad_x, grad_y, grad_mag
    
    def forward(self, pred, target):
        try:
            # Clear cache before computation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Compute gradients for predictions and targets in chunks
            pred_gx, pred_gy, pred_mag = self.compute_gradients_chunked(pred)
            target_gx, target_gy, target_mag = self.compute_gradients_chunked(target)
            
            # Check for NaN
            if (torch.isnan(pred_gx).any() or torch.isnan(target_gx).any() or
                torch.isnan(pred_gy).any() or torch.isnan(target_gy).any()):
                logger.warning("NaN detected in gradient computation")
                return torch.tensor(0.0, device=pred.device)
            
            # Loss on gradient components (preserves directional information)
            # Use Huber loss for robustness against outliers
            loss_gx = F.smooth_l1_loss(pred_gx, target_gx)
            loss_gy = F.smooth_l1_loss(pred_gy, target_gy)
            
            # Loss on gradient magnitude (preserves edge strength)
            loss_mag = F.smooth_l1_loss(pred_mag, target_mag)
            
            total_loss = (loss_gx + loss_gy + loss_mag) / 3.0
            
            # Clean up intermediate tensors
            del pred_gx, pred_gy, pred_mag
            del target_gx, target_gy, target_mag
            
            # Final NaN check
            if torch.isnan(total_loss):
                return torch.tensor(0.0, device=pred.device)
            
            return total_loss
            
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM in gradient loss - returning zero gradient")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        except Exception as e:
            logger.error(f"Error in gradient loss: {e}")
            return torch.tensor(0.0, device=pred.device)


class MultiScaleStructuralLoss(nn.Module):
    """
    Compare structures at multiple scales using SSIM with numerical stability.
    """
    def __init__(self, config):
        super().__init__()
        self.weight = config['model']['loss'].get('multiscale_weight', 0.1)
        self.scales = [1, 2, 4, 8]  # Compare at original, 1/2, 1/4, 1/8 resolution
        self.scale_weights = [0.4, 0.3, 0.2, 0.1]  # Weight each scale's contribution

        # SSIM parameters
        self.window_size = 11
        self.C1 = 0.01 ** 2  # Constant for stability (k1=0.01, L=1 for normalized data)
        self.C2 = 0.03 ** 2  # Constant for stability (k2=0.03, L=1 for normalized data)

        # Create Gaussian window
        self.register_buffer('window', self._create_window(self.window_size))

    def _create_window(self, window_size, sigma=1.5):
        """Create a 2D Gaussian window for SSIM computation"""
        gauss = torch.tensor([
            math.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
            for x in range(window_size)
        ])
        gauss = gauss / gauss.sum()
        window_2d = gauss.unsqueeze(1) @ gauss.unsqueeze(0)
        return window_2d.unsqueeze(0).unsqueeze(0)

    def _ssim(self, pred, target):
        """
        Compute SSIM between pred and target

        SSIM(x, y) = (2*mu_x*mu_y + C1) * (2*sigma_xy + C2) /
                     ((mu_x^2 + mu_y^2 + C1) * (sigma_x^2 + sigma_y^2 + C2))

        Returns 1 - SSIM as loss (since SSIM=1 means perfect similarity)
        """
        b, c, h, w = pred.shape

        # Expand window to match number of channels
        window = self.window.expand(c, 1, self.window_size, self.window_size)

        # Compute local means
        mu_pred = F.conv2d(pred, window, padding=self.window_size // 2, groups=c)
        mu_target = F.conv2d(target, window, padding=self.window_size // 2, groups=c)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target

        # Compute local variances and covariance
        sigma_pred_sq = F.conv2d(pred ** 2, window, padding=self.window_size // 2, groups=c) - mu_pred_sq
        sigma_target_sq = F.conv2d(target ** 2, window, padding=self.window_size // 2, groups=c) - mu_target_sq
        sigma_pred_target = F.conv2d(pred * target, window, padding=self.window_size // 2, groups=c) - mu_pred_target

        # SSIM formula
        numerator = (2 * mu_pred_target + self.C1) * (2 * sigma_pred_target + self.C2)
        denominator = (mu_pred_sq + mu_target_sq + self.C1) * (sigma_pred_sq + sigma_target_sq + self.C2)

        ssim_map = numerator / (denominator + 1e-8)

        # Return 1 - mean(SSIM) as loss
        return 1 - ssim_map.mean()

    def forward(self, pred, target):
        total_loss = 0

        # Clamp inputs to prevent extreme values
        pred = torch.clamp(pred, -100, 100)
        target = torch.clamp(target, -100, 100)

        for scale, weight in zip(self.scales, self.scale_weights):
            try:
                if scale == 1:
                    # Original resolution
                    scale_loss = self._ssim(pred, target)
                else:
                    # Downsample both pred and target
                    pred_scaled = F.avg_pool2d(pred, kernel_size=scale, stride=scale)
                    target_scaled = F.avg_pool2d(target, kernel_size=scale, stride=scale)
                    scale_loss = self._ssim(pred_scaled, target_scaled)

                # Check for NaN
                if torch.isnan(scale_loss):
                    logger.warning(f"NaN in multiscale SSIM loss at scale {scale}")
                    scale_loss = torch.tensor(0.0, device=pred.device)

                total_loss += weight * scale_loss

            except Exception as e:
                logger.error(f"Error in multiscale SSIM loss at scale {scale}: {e}")
                continue

        # Final NaN check
        if torch.isnan(total_loss):
            return torch.tensor(0.0, device=pred.device)

        return total_loss


class LocalPatchLoss(nn.Module):
    """
    Compare local patches with enhanced numerical stability.
    """
    def __init__(self, config):
        super().__init__()
        self.weight = config['model']['loss'].get('patch_weight', 0.05)
        self.patch_size = 16  # Size of patches to compare
        self.num_patches = 32  # Number of random patches per batch
        self.eps = 1e-8  # For numerical stability
    
    def extract_patches(self, x, num_patches):
        """Extract random patches from the input"""
        b, c, h, w = x.shape
        patches = []
        
        for _ in range(num_patches):
            # Random position (ensure we stay within bounds)
            max_h = max(0, h - self.patch_size)
            max_w = max(0, w - self.patch_size)
            
            if max_h > 0 and max_w > 0:
                h_start = torch.randint(0, max_h + 1, (1,)).item()
                w_start = torch.randint(0, max_w + 1, (1,)).item()
            else:
                h_start = 0
                w_start = 0
            
            # Extract patch
            patch = x[:, :, h_start:h_start+self.patch_size, w_start:w_start+self.patch_size]
            
            # Ensure patch has the right size (padding if necessary)
            if patch.shape[2] < self.patch_size or patch.shape[3] < self.patch_size:
                pad_h = max(0, self.patch_size - patch.shape[2])
                pad_w = max(0, self.patch_size - patch.shape[3])
                patch = F.pad(patch, (0, pad_w, 0, pad_h), mode='constant', value=0)
            
            patches.append(patch)
        
        return torch.stack(patches, dim=1)  # (batch, num_patches, channels, patch_h, patch_w)
    
    def forward(self, pred, target):
        # Clamp inputs to prevent extreme values
        pred = torch.clamp(pred, -100, 100)
        target = torch.clamp(target, -100, 100)
        
        # Check if input is large enough for patches
        b, c, h, w = pred.shape
        if h < self.patch_size or w < self.patch_size:
            # If too small for patches, just use global correlation
            pred_flat = pred.reshape(b, -1)
            target_flat = target.reshape(b, -1)
            
            # Normalize with numerical stability
            pred_norm = pred_flat / (torch.norm(pred_flat, dim=1, keepdim=True) + self.eps)
            target_norm = target_flat / (torch.norm(target_flat, dim=1, keepdim=True) + self.eps)
            
            correlation = (pred_norm * target_norm).sum(dim=1)
            correlation = torch.clamp(correlation, -1.0, 1.0)  # Ensure valid range
            
            loss = (1 - correlation).mean()
            
            # NaN check
            if torch.isnan(loss):
                return torch.tensor(0.0, device=pred.device)
            
            return loss
        
        try:
            # Extract patches
            pred_patches = self.extract_patches(pred, self.num_patches)
            target_patches = self.extract_patches(target, self.num_patches)
            
            # Flatten patches for correlation computation
            b, n, c, ph, pw = pred_patches.shape
            pred_flat = pred_patches.reshape(b, n, -1)
            target_flat = target_patches.reshape(b, n, -1)
            
            # Normalize patches with numerical stability
            pred_norm = pred_flat / (torch.norm(pred_flat, dim=2, keepdim=True) + self.eps)
            target_norm = target_flat / (torch.norm(target_flat, dim=2, keepdim=True) + self.eps)
            
            # Compute correlation for each patch
            correlation = (pred_norm * target_norm).sum(dim=2)  # (batch, num_patches)
            correlation = torch.clamp(correlation, -1.0, 1.0)  # Ensure valid range
            
            # Loss is 1 - correlation (we want high correlation)
            loss = (1 - correlation).mean()
            
            # NaN check
            if torch.isnan(loss):
                return torch.tensor(0.0, device=pred.device)
            
            return loss
            
        except Exception as e:
            logger.error(f"Error in patch loss computation: {e}")
            return torch.tensor(0.0, device=pred.device)


# Utility function to create model with automatic channel detection
def create_adaptive_model(config, sample_data_path=None):
    """
    Create model that adapts to actual data channels
    """
    use_static = config['model'].get('use_static_features', True)
    num_levels = config['data'].get('levels', 10)
    
    if sample_data_path is not None and Path(sample_data_path).exists():
        try:
            # Load sample to detect actual channels
            with np.load(sample_data_path) as data:
                actual_total_input_channels = data['input'].shape[0]
                actual_output_channels = data['output'].shape[0]
                
                logger.info(f"Detected from sample data:")
                logger.info(f"  Total input channels in file: {actual_total_input_channels}")
                logger.info(f"  Output channels: {actual_output_channels}")
                
                # Calculate expected channels based on config
                # For 10 levels: 5 3D vars * 10 + 1 PSFC = 51 dynamic, 2 static
                dynamic_channels = 51  
                static_channels = 2
                
                # Determine what channels the model should actually use
                if use_static:
                    # Use all channels from the file
                    model_input_channels = actual_total_input_channels
                    logger.info(f"Using ALL channels (dynamic + static): {model_input_channels}")
                else:
                    # Use only dynamic channels - THIS IS THE KEY FIX
                    model_input_channels = dynamic_channels  # Should be 51, not 53
                    logger.info(f"Using ONLY dynamic channels: {model_input_channels}")
                    logger.info(f"Excluding {static_channels} static channels")
                
                # Create config that matches what we'll actually feed to the model
                temp_config = config.copy()
                
                # Override the input variable list to match the actual channel count
                fake_input_vars = []
                remaining = model_input_channels  # Use model_input_channels, not actual_total_input_channels
                
                # Add 3D variables (10 channels each for 10-level data)
                var_idx = 0
                while remaining >= num_levels:
                    fake_input_vars.append({
                        'name': f'auto_var3d_{var_idx}',
                        'is_3d': True
                    })
                    remaining -= num_levels
                    var_idx += 1
                
                # Add 2D variables (1 channel each)
                while remaining > 0:
                    fake_input_vars.append({
                        'name': f'auto_var2d_{var_idx}',
                        'is_3d': False
                    })
                    remaining -= 1
                    var_idx += 1
                
                temp_config['data']['variables']['input'] = fake_input_vars
                temp_config['model']['use_static_features'] = use_static
                
                logger.info(f"Creating model with:")
                logger.info(f"  Input: {model_input_channels} channels")
                logger.info(f"  Output: {actual_output_channels} channels")
                logger.info(f"  Static features: {'included' if use_static else 'excluded'}")
                
                return WRFUNet(temp_config)
                
        except Exception as e:
            logger.warning(f"Could not load sample data to detect channels: {e}")
            logger.warning("Falling back to config-based channel detection")
    
    # Fall back to standard creation
    return WRFUNet(config)