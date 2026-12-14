"""CASPER Model Architecture"""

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
        if x.size(2) > 32:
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
        
        actual_input_channels = self._detect_actual_input_channels()
        if actual_input_channels is not None:
            logger.info(f"Detected actual input channels from data: {actual_input_channels}")
            logger.info(f"Expected input channels from config: {self.input_channels}")
            if actual_input_channels != self.input_channels:
                logger.warning(f"Channel mismatch! Using actual: {actual_input_channels} instead of expected: {self.input_channels}")
                self.input_channels = actual_input_channels
        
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
        self.decoder_attention = nn.ModuleList()
        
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
            
            encoder_idx = len(features) - 1 - i
            if encoder_idx in arch_config['attention_layers']:
                self.decoder_attention.append(AttentionBlock(out_ch, arch_config['attention_heads']))
            else:
                self.decoder_attention.append(nn.Identity())
        
        # Output projection
        self.output_proj = nn.Conv2d(features[0], self.output_channels, 1)
        
        # Initialize loss components based on configuration
        loss_config = config['model']['loss']
        
        # MBC loss
        if loss_config.get('mbc_enabled', False):
            self.mbc_loss = MBCLoss(config)
        else:
            self.mbc_loss = None
        
        # Spatial Gradient loss
        if loss_config.get('gradient_enabled', False):
            self.gradient_loss = SpatialGradientLoss(config)
        else:
            self.gradient_loss = None
        
        # Multi-scale Structural loss
        if loss_config.get('multiscale_enabled', False):
            self.multiscale_loss = MultiScaleStructuralLoss(config)
        else:
            self.multiscale_loss = None
        
        # Local Patch loss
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

        # Structural prior: the network predicts a correction to the interpolated coarse input,
        # output = prior(input) + network(input)
        self.residual_skip = bool(config['model'].get('residual_skip', False))
        if self.residual_skip:
            self._init_residual_skip(config)

    def _init_residual_skip(self, config):
        """Fixed prior computed from the interpolated coarse input, one field per output channel.

        Channel layout of the paper's configuration:
          input  53: U 0:10, V 10:20, T 20:30 (K), RH 30:40, P 40:50 (Pa), PSFC 50, land use 51, terrain 52
          output 42: potential temperature 0:10 (K), U 10:20, V 20:30, RH 30:40, T2 40, TSK 41
        The lowest input level is the surface level of the interpolated reanalysis (its pressure is the surface
        pressure), so its temperature is the 2 m temperature of the reanalysis.
        Prior, in physical units: potential temperature T (1e5 / P)^0.2857 at each level, the input wind components,
        the input temperature of the surface level for T2 and TSK, and the input relative humidity when the target is
        the relative humidity at air temperature (data.rh_at_air_temperature); otherwise the humidity channels have
        no prior. The statistics are those of the data the model is trained on: model.residual_norm_json if it is
        set (a script that loads a checkpoint sets it), otherwise <processed>/inference_info/normalization_params.json.
        """
        norm_path = config['model'].get('residual_norm_json')
        if not norm_path:
            norm_path = Path(config.get('data', {}).get('paths', {}).get('processed', '')) / 'inference_info' / 'normalization_params.json'
        norm_path = Path(norm_path)
        if not norm_path.is_file():
            raise FileNotFoundError(
                f"The structural prior needs the normalization statistics of the training data, not found at {norm_path}. "
                "Set model.residual_norm_json to the normalization_params.json of the dataset the model was trained on.")
        with open(norm_path) as fh:
            norm = json.load(fh)['normalization_params']
        stats_in, stats_out = norm['input'], norm['output']
        override = config['data'].get('norm_override')   # data standardized with the configuration's own statistics
        if override:
            with open(override) as fh:
                own = json.load(fh)['stats']
            stats_in, stats_out = own['input'], own['output']
        pair = lambda stats, key: (float(stats[key]['mean']), float(stats[key]['std']))
        self._prior_in = {key: pair(stats_in, key) for key in ('U', 'V', 'T', 'P')}
        self._prior_out = {key: pair(stats_out, key) for key in ('T', 'U', 'V', 'T2', 'TSK')}
        self._prior_rh = None
        if config['data'].get('rh_at_air_temperature', False):
            if override:
                rh_out = pair(stats_out, 'RH')
            else:
                with open(norm_path.parent / 'rh_statistics.json') as fh:
                    rh = json.load(fh)
                rh_out = (float(rh['mean']), float(rh['std']))
            self._prior_rh = (pair(stats_in, 'RH'), rh_out)
        nn.init.zeros_(self.output_proj.weight)      # training starts from the prior (zero correction)
        nn.init.zeros_(self.output_proj.bias)
        logger.info(f"Structural prior enabled (statistics: {norm_path}); output projection initialized at zero")

    def _residual_prior(self, x):
        physical = lambda key, channels: x[:, channels] * self._prior_in[key][1] + self._prior_in[key][0]
        standardized = lambda key, values: (values - self._prior_out[key][0]) / self._prior_out[key][1]
        u = physical('U', slice(0, 10)); v = physical('V', slice(10, 20))
        t = physical('T', slice(20, 30)); p = physical('P', slice(40, 50)).clamp(min=1000.0)
        theta = t * (100000.0 / p) ** 0.2857
        prior = torch.zeros(x.shape[0], self.output_channels, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        prior[:, 0:10] = standardized('T', theta)
        prior[:, 10:20] = standardized('U', u)
        prior[:, 20:30] = standardized('V', v)
        prior[:, 40:41] = standardized('T2', t[:, 0:1])
        prior[:, 41:42] = standardized('TSK', t[:, 0:1])
        if self._prior_rh is not None:
            (mean_in, std_in), (mean_out, std_out) = self._prior_rh
            prior[:, 30:40] = ((x[:, 30:40] * std_in + mean_in).clamp(0.0, 100.0) - mean_out) / std_out
        return prior

    def _calculate_channels(self):
        """Calculate expected channels from configuration"""
        input_vars = self.config['data']['variables']['input']
        output_vars = self.config['data']['variables']['output']
        
        num_levels = self.config['data'].get('levels', 10) 
        
        # Handle static features flag
        use_static = self.config['model'].get('use_static_features', True)
        
        # Separate dynamic and static variables
        dynamic_input_vars = [v for v in input_vars if not v['name'].startswith('static_')]
        static_input_vars = [v for v in input_vars if v['name'].startswith('static_')]
        
        # Calculate dynamic channels
        dynamic_channels = sum(num_levels if v.get('is_3d', True) else 1 for v in dynamic_input_vars)
        
        # Calculate static channels
        static_channels = sum(num_levels if v.get('is_3d', True) else 1 for v in static_input_vars)
        
        # Total input channels depends on use_static_features flag
        if use_static:
            self.input_channels = dynamic_channels + static_channels
            logger.info(f"Including static features: {static_channels} static channels")
        else:
            self.input_channels = dynamic_channels
            logger.info(f"Excluding static features: {static_channels} static channels excluded")
        
        # Output channels
        self.output_channels = sum(num_levels if v.get('is_3d', True) else 1 for v in output_vars)
        
        logger.info(f"Model channel calculation:")
        logger.info(f"  Number of vertical levels: {num_levels}")
        logger.info(f"  Dynamic input channels: {dynamic_channels}")
        logger.info(f"  Static input channels: {static_channels}")
        logger.info(f"  Use static features: {use_static}")
        logger.info(f"  Total input channels: {self.input_channels}")
        logger.info(f"  Output channels: {self.output_channels}")
    
    def _detect_actual_input_channels(self):
        try:
            use_static = self.config['model'].get('use_static_features', True)
            num_levels = self.config['data'].get('levels', 10)
            
            processed_path = Path(self.config['data']['paths']['processed'])
            
            for split in ['training_preprocessed', 'test_typical_preprocessed', 'test_extreme_preprocessed']:
                split_path = processed_path / split
                if split_path.exists():
                    sample_files = list(split_path.glob('sample_*.npz'))
                    if sample_files:
                        with np.load(sample_files[0]) as data:
                            input_shape = data['input'].shape
                            file_channels = input_shape[0]  # First dimension is channels
                            logger.info(f"Detected input shape from {sample_files[0].name}: {input_shape}")
                            
                            if not use_static:

                                if file_channels == 53:
                                    actual_channels = 51  
                                    logger.info(f"Excluding static features: using {actual_channels} channels instead of {file_channels}")
                                else:
                                    actual_channels = file_channels - 2
                                    logger.info(f"Excluding 2 static channels: using {actual_channels} of {file_channels}")
                            else:
                                actual_channels = file_channels
                                logger.info(f"Using all {actual_channels} channels from file")
                            
                            return actual_channels
                
            for split in ['training_preprocessed', 'test_typical_preprocessed', 'test_extreme_preprocessed']:
                var_info_path = processed_path / split / 'var_info.json'
                if var_info_path.exists():
                    with open(var_info_path, 'r') as f:
                        var_info = json.load(f)
                        if 'input' in var_info:
                            dynamic_channels = 0
                            static_channels = 0
                            
                            for var in var_info['input']:
                                num_channels = num_levels if var.get('is_3d', False) else 1
                                if var['name'].startswith('static_'):
                                    static_channels += num_channels
                                else:
                                    dynamic_channels += num_channels
                            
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
        x_in = x
        if torch.isnan(x).any():
            logger.error("NaN detected in input!")
            x = torch.nan_to_num(x, nan=0.0)
        
        # Check input channels on first forward pass
        if x.shape[1] != self.input_channels:
            logger.warning(f"Input has {x.shape[1]} channels but model expects {self.input_channels}")
        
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
        for i, (upsample, decoder, attention) in enumerate(zip(self.upsample, self.decoder, self.decoder_attention)):
            x = upsample(x)
            skip = skip_connections[-(i+1)]
            
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)
            x = attention(x) 
        
        output = self.output_proj(x)
        if self.residual_skip:
            output = output + self._residual_prior(x_in)
        
        if torch.isnan(output).any():
            logger.error("NaN detected in model output!")
            output = torch.nan_to_num(output, nan=0.0)
        
        return output
    
    def compute_loss(self, pred, target):
        loss_dict = {}
        loss_config = self.config['model']['loss']
        
        if torch.isnan(pred).any() or torch.isnan(target).any():
            logger.error("NaN detected in loss computation inputs!")
            loss_dict['mse'] = torch.tensor(1.0, device=pred.device)
            loss_dict['gradient'] = torch.tensor(0.0, device=pred.device)
            loss_dict['multiscale'] = torch.tensor(0.0, device=pred.device)
            loss_dict['patch'] = torch.tensor(0.0, device=pred.device)
            loss_dict['mbc'] = torch.tensor(0.0, device=pred.device)
            loss_dict['total'] = torch.tensor(1.0, device=pred.device)
            return loss_dict
        
        # MSE loss
        mse_weight = loss_config.get('mse_weight', 1.0)
        
        mse_type = loss_config.get('mse_type', 'l2')
        if mse_type == 'l1':
            mse_loss = F.l1_loss(pred, target)
        else:
            mse_loss = F.mse_loss(pred, target)
        
        if torch.isnan(mse_loss):
            logger.warning("NaN in MSE loss, using fallback value")
            mse_loss = torch.tensor(1.0, device=pred.device)
        
        loss_dict['mse'] = mse_loss
        total_loss = mse_weight * mse_loss
        
        # Gradient loss
        if self.gradient_loss is not None:
            try:
                gradient_loss = self.gradient_loss(pred, target)
                if torch.isnan(gradient_loss):
                    logger.warning("NaN in gradient loss, skipping")
                    gradient_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in gradient loss: {e}")
                raise
            
            gradient_weight = loss_config.get('gradient_weight', 0.1)
            loss_dict['gradient'] = gradient_loss
            total_loss += gradient_weight * gradient_loss
        else:
            loss_dict['gradient'] = torch.tensor(0.0, device=pred.device)
        
        # Multi-scale structural loss
        if self.multiscale_loss is not None:
            try:
                multiscale_loss = self.multiscale_loss(pred, target)
                if torch.isnan(multiscale_loss):
                    logger.warning("NaN in multiscale loss, skipping")
                    multiscale_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in multiscale loss: {e}")
                raise
            
            multiscale_weight = loss_config.get('multiscale_weight', 0.1)
            loss_dict['multiscale'] = multiscale_loss
            total_loss += multiscale_weight * multiscale_loss
        else:
            loss_dict['multiscale'] = torch.tensor(0.0, device=pred.device)
        
        # Local patch loss
        if self.patch_loss is not None:
            try:
                patch_loss = self.patch_loss(pred, target)
                if torch.isnan(patch_loss):
                    logger.warning("NaN in patch loss, skipping")
                    patch_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in patch loss: {e}")
                raise
            
            patch_weight = loss_config.get('patch_weight', 0.05)
            loss_dict['patch'] = patch_loss
            total_loss += patch_weight * patch_loss
        else:
            loss_dict['patch'] = torch.tensor(0.0, device=pred.device)
        
        # MBC loss
        if self.mbc_loss is not None:
            try:
                mbc_loss = self.mbc_loss(pred, target)
                if torch.isnan(mbc_loss):
                    logger.warning("NaN in MBC loss, skipping")
                    mbc_loss = torch.tensor(0.0, device=pred.device)
            except Exception as e:
                logger.error(f"Error in MBC loss: {e}")
                raise
            
            mbc_weight = loss_config.get('mbc_weight', 0.0)
            loss_dict['mbc'] = mbc_loss
            total_loss += mbc_weight * mbc_loss
        else:
            loss_dict['mbc'] = torch.tensor(0.0, device=pred.device)
        
        if torch.isnan(total_loss):
            logger.error("NaN in total loss! Using MSE only")
            total_loss = mse_loss
        
        loss_dict['total'] = total_loss
        
        return loss_dict

class MBCLoss(nn.Module):
    """
    MBC Loss with Energy Distance+ Quantile Mapping
    
    """
    def __init__(self, config):
        super().__init__()
        self.spatial_samples = config['model']['loss']['mbc_spatial_samples']
        self.eps = 1e-8
        
        # Weights
        self.weight_energy = config['model']['loss'].get('mbc_weight_energy', 0.5)
        self.weight_qmap = config['model']['loss'].get('mbc_weight_qmap', 0.5)
        
        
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
        logger.info(f"  Metrics: Energy Distance ({self.weight_energy:.2f}) + Quantile Mapping ({self.weight_qmap:.2f})")
        logger.info(f"  Levels: {self.num_levels}")
        logger.info(f"  3D variables: {self.num_3d_variables}, 2D variables: {self.num_2d_variables}")
        logger.info(f"  Spatial samples: {self.spatial_samples}, Quantiles: {self.n_quantiles}")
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
            pred_3d_reshaped = pred_3d_reshaped.transpose(1, 2) 
            target_3d_reshaped = target_3d.reshape(batch_size, self.num_3d_variables, self.num_levels, height, width)
            target_3d_reshaped = target_3d_reshaped.transpose(1, 2)
            
            # Compute loss for each level
            total_loss = 0.0
            valid_levels = 0
            
            for level_idx in range(self.num_levels):
                pred_level = pred_3d_reshaped[:, level_idx, :, :, :] 
                target_level = target_3d_reshaped[:, level_idx, :, :, :]
                
                # Energy Distance for this level (multivariate)
                energy_loss = self._energy_distance(pred_level, target_level)
                
                # Quantile Mapping Distance for this level
                qmap_loss = self._quantile_mapping_loss(pred_level, target_level)
                
                # Combine valid components
                level_loss = 0.0
                total_weight = 0.0
                
                if energy_loss is not None:
                    level_loss += self.weight_energy * energy_loss
                    total_weight += self.weight_energy
                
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

            total_loss = torch.clamp(total_loss, min=0.0, max=1000.0)
            
            return total_loss
            
        except Exception as e:
            logger.error(f"Error in MBCLoss: {str(e)}")
            raise
    
    def _energy_distance(self, pred, target):
        """
        Compute Energy Distance
        
        Args:
            pred: [batch, num_variables, height, width]
            target: [batch, num_variables, height, width]
        
        Returns:
            energy_dist: scalar tensor or None if failed
        """
        try:
            batch_size, num_vars, height, width = pred.shape

            if num_vars == 1:
                return F.l1_loss(pred, target)
            
            pred_flat = pred.permute(0, 2, 3, 1).reshape(-1, num_vars)
            target_flat = target.permute(0, 2, 3, 1).reshape(-1, num_vars)
            
            num_samples = pred_flat.shape[0]
            
            max_samples = min(self.spatial_samples, num_samples)
            if num_samples > max_samples:
                indices = torch.randperm(num_samples, device=pred.device)[:max_samples]
                pred_flat = pred_flat[indices]
                target_flat = target_flat[indices]
                num_samples = max_samples
            
            diff_cross = pred_flat.unsqueeze(1) - target_flat.unsqueeze(0)  
            dist_cross = torch.sqrt((diff_cross ** 2).sum(dim=2) + self.eps) 
            cross_term = 2.0 * dist_cross.mean()
            
            diff_pred = pred_flat.unsqueeze(1) - pred_flat.unsqueeze(0)
            dist_pred = torch.sqrt((diff_pred ** 2).sum(dim=2) + self.eps)
            pred_term = dist_pred.mean()
            
            diff_target = target_flat.unsqueeze(1) - target_flat.unsqueeze(0)
            dist_target = torch.sqrt((diff_target ** 2).sum(dim=2) + self.eps)
            target_term = dist_target.mean()
            
            # Energy distance
            energy_dist = cross_term - pred_term - target_term
            energy_dist = torch.abs(energy_dist) 
            
            # Validate
            if torch.isnan(energy_dist) or torch.isinf(energy_dist):
                logger.warning("Energy distance produced NaN/Inf")
                return None
            
            return energy_dist
            
        except Exception as e:
            logger.error(f"Energy distance error: {str(e)}")
            raise
    
    def _quantile_mapping_loss(self, pred, target):
        """
        Compute Quantile Mapping Distance
        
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
                pred_var = pred[:, var_idx, :, :]
                target_var = target[:, var_idx, :, :]
                
                pred_flat = pred_var.reshape(batch_size, -1)
                target_flat = target_var.reshape(batch_size, -1)
                
                if pred_flat.std() < self.eps or target_flat.std() < self.eps:
                    continue
                
                # Compute quantiles for prediction and target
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
            logger.error(f"Quantile mapping loss error: {str(e)}")
            raise


class SpatialGradientLoss(nn.Module):
    """
    Compute loss on spatial gradients 
    """
    def __init__(self, config):
        super().__init__()
        self.weight = config['model']['loss'].get('gradient_weight', 0.1)
        self.eps = 1e-8  # For numerical stability
        self.chunk_size = 32
        
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        sobel_x = sobel_x / 8.0 
        sobel_y = sobel_y / 8.0
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
    
    def compute_gradients_chunked(self, x):
        """Compute spatial gradients in chunks to save memory"""
        b, c, h, w = x.shape
        
        x = torch.clamp(x, -100, 100)
        
        grad_x_list = []
        grad_y_list = []
        grad_mag_list = []
        
        for start_idx in range(0, c, self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, c)
            x_chunk = x[:, start_idx:end_idx]
            
            chunk_b, chunk_c, chunk_h, chunk_w = x_chunk.shape
            x_reshaped = x_chunk.reshape(chunk_b * chunk_c, 1, chunk_h, chunk_w)
            
            grad_x = F.conv2d(x_reshaped, self.sobel_x, padding=1)
            grad_y = F.conv2d(x_reshaped, self.sobel_y, padding=1)
            
            grad_x = grad_x.view(chunk_b, chunk_c, chunk_h, chunk_w)
            grad_y = grad_y.view(chunk_b, chunk_c, chunk_h, chunk_w)
            
            grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + self.eps)
            
            grad_mag = torch.clamp(grad_mag, 0, 10)
            
            grad_x_list.append(grad_x)
            grad_y_list.append(grad_y)
            grad_mag_list.append(grad_mag)
            
            del x_reshaped
        
        # Concatenate all chunks
        grad_x = torch.cat(grad_x_list, dim=1)
        grad_y = torch.cat(grad_y_list, dim=1)
        grad_mag = torch.cat(grad_mag_list, dim=1)
        
        return grad_x, grad_y, grad_mag
    
    def forward(self, pred, target):
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            pred_gx, pred_gy, pred_mag = self.compute_gradients_chunked(pred)
            target_gx, target_gy, target_mag = self.compute_gradients_chunked(target)
            
            if (torch.isnan(pred_gx).any() or torch.isnan(target_gx).any() or
                torch.isnan(pred_gy).any() or torch.isnan(target_gy).any()):
                logger.warning("NaN detected in gradient computation")
                return torch.tensor(0.0, device=pred.device)
            

            loss_gx = F.smooth_l1_loss(pred_gx, target_gx)
            loss_gy = F.smooth_l1_loss(pred_gy, target_gy)
            
            loss_mag = F.smooth_l1_loss(pred_mag, target_mag)
            
            total_loss = (loss_gx + loss_gy + loss_mag) / 3.0
            
            del pred_gx, pred_gy, pred_mag
            del target_gx, target_gy, target_mag
            
            if torch.isnan(total_loss):
                return torch.tensor(0.0, device=pred.device)
            
            return total_loss
            
        except Exception as e:
            logger.error(f"Error in gradient loss: {e}")
            raise


class MultiScaleStructuralLoss(nn.Module):
    """
    Compare structures at multiple scales using SSIM.
    """
    def __init__(self, config):
        super().__init__()
        self.weight = config['model']['loss'].get('multiscale_weight', 0.1)
        self.scales = [1, 2, 4, 8]  
        self.scale_weights = [0.4, 0.3, 0.2, 0.1] 

        # SSIM parameters
        self.window_size = 11
        self.C1 = 0.01 ** 2  
        self.C2 = 0.03 ** 2  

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
        """
        b, c, h, w = pred.shape

        window = self.window.expand(c, 1, self.window_size, self.window_size)

        mu_pred = F.conv2d(pred, window, padding=self.window_size // 2, groups=c)
        mu_target = F.conv2d(target, window, padding=self.window_size // 2, groups=c)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = F.conv2d(pred ** 2, window, padding=self.window_size // 2, groups=c) - mu_pred_sq
        sigma_target_sq = F.conv2d(target ** 2, window, padding=self.window_size // 2, groups=c) - mu_target_sq
        sigma_pred_target = F.conv2d(pred * target, window, padding=self.window_size // 2, groups=c) - mu_pred_target

        numerator = (2 * mu_pred_target + self.C1) * (2 * sigma_pred_target + self.C2)
        denominator = (mu_pred_sq + mu_target_sq + self.C1) * (sigma_pred_sq + sigma_target_sq + self.C2)

        ssim_map = numerator / (denominator + 1e-8)

        return 1 - ssim_map.mean()

    def forward(self, pred, target):
        total_loss = 0

        pred = torch.clamp(pred, -100, 100)
        target = torch.clamp(target, -100, 100)

        for scale, weight in zip(self.scales, self.scale_weights):
            try:
                if scale == 1:
                    scale_loss = self._ssim(pred, target)
                else:
                    pred_scaled = F.avg_pool2d(pred, kernel_size=scale, stride=scale)
                    target_scaled = F.avg_pool2d(target, kernel_size=scale, stride=scale)
                    scale_loss = self._ssim(pred_scaled, target_scaled)

                if torch.isnan(scale_loss):
                    logger.warning(f"NaN in multiscale SSIM loss at scale {scale}")
                    scale_loss = torch.tensor(0.0, device=pred.device)

                total_loss += weight * scale_loss

            except Exception as e:
                logger.error(f"Error in multiscale SSIM loss at scale {scale}: {e}")
                raise

        if torch.isnan(total_loss):
            return torch.tensor(0.0, device=pred.device)

        return total_loss


class LocalPatchLoss(nn.Module):
    """
    Compare local patches.
    """
    def __init__(self, config):
        super().__init__()
        self.weight = config['model']['loss'].get('patch_weight', 0.05)
        self.patch_size = 16 
        self.num_patches = 32 
        self.eps = 1e-8 
    
    def sample_locations(self, h, w, num_patches):
        """Draw the top-left corner of each patch"""
        locations = []
        for _ in range(num_patches):
            max_h = max(0, h - self.patch_size)
            max_w = max(0, w - self.patch_size)
            
            if max_h > 0 and max_w > 0:
                h_start = torch.randint(0, max_h + 1, (1,)).item()
                w_start = torch.randint(0, max_w + 1, (1,)).item()
            else:
                h_start = 0
                w_start = 0
            locations.append((h_start, w_start))
        return locations
    
    def extract_patches(self, x, locations):
        """Extract the patches at the given locations"""
        patches = []
        
        for h_start, w_start in locations:
            patch = x[:, :, h_start:h_start+self.patch_size, w_start:w_start+self.patch_size]
            
            if patch.shape[2] < self.patch_size or patch.shape[3] < self.patch_size:
                pad_h = max(0, self.patch_size - patch.shape[2])
                pad_w = max(0, self.patch_size - patch.shape[3])
                patch = F.pad(patch, (0, pad_w, 0, pad_h), mode='constant', value=0)
            
            patches.append(patch)
        
        return torch.stack(patches, dim=1)
    
    def forward(self, pred, target):
        pred = torch.clamp(pred, -100, 100)
        target = torch.clamp(target, -100, 100)
        
        b, c, h, w = pred.shape
        if h < self.patch_size or w < self.patch_size:
            pred_flat = pred.reshape(b, -1)
            target_flat = target.reshape(b, -1)
            
            pred_norm = pred_flat / (torch.norm(pred_flat, dim=1, keepdim=True) + self.eps)
            target_norm = target_flat / (torch.norm(target_flat, dim=1, keepdim=True) + self.eps)
            
            correlation = (pred_norm * target_norm).sum(dim=1)
            correlation = torch.clamp(correlation, -1.0, 1.0) 
            
            loss = (1 - correlation).mean()
            
            if torch.isnan(loss):
                return torch.tensor(0.0, device=pred.device)
            
            return loss
        
        try:
            locations = self.sample_locations(h, w, self.num_patches)
            pred_patches = self.extract_patches(pred, locations)
            target_patches = self.extract_patches(target, locations)
            
            b, n, c, ph, pw = pred_patches.shape
            pred_flat = pred_patches.reshape(b, n, -1)
            target_flat = target_patches.reshape(b, n, -1)
            
            pred_norm = pred_flat / (torch.norm(pred_flat, dim=2, keepdim=True) + self.eps)
            target_norm = target_flat / (torch.norm(target_flat, dim=2, keepdim=True) + self.eps)
            
            correlation = (pred_norm * target_norm).sum(dim=2)  
            correlation = torch.clamp(correlation, -1.0, 1.0)  
            
            loss = (1 - correlation).mean()
            
            if torch.isnan(loss):
                return torch.tensor(0.0, device=pred.device)
            
            return loss
            
        except Exception as e:
            logger.error(f"Error in patch loss computation: {e}")
            raise


# Utility function to create model with automatic channel detection
def create_adaptive_model(config, sample_data_path=None):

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
                
                dynamic_channels = 51  
                static_channels = 2
                
                if use_static:
                    model_input_channels = actual_total_input_channels
                    logger.info(f"Using ALL channels (dynamic + static): {model_input_channels}")
                else:
                    model_input_channels = dynamic_channels
                    logger.info(f"Using ONLY dynamic channels: {model_input_channels}")
                    logger.info(f"Excluding {static_channels} static channels")
                
                temp_config = config.copy()
                
                fake_input_vars = []
                remaining = model_input_channels 
                
                var_idx = 0
                while remaining >= num_levels:
                    fake_input_vars.append({
                        'name': f'auto_var3d_{var_idx}',
                        'is_3d': True
                    })
                    remaining -= num_levels
                    var_idx += 1
                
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
    
    return WRFUNet(config)