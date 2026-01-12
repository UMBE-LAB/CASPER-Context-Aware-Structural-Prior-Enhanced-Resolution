# CASPER: Context-Aware Structural Prior Enhanced Resolution

A deep learning framework for high-resolution weather downscaling through WRF model downscaling using U-Net architecture with Multivariate Bias Correction (MBC).

## Overview

CASPER provides state-of-the-art spatial downscaling of Weather Research and Forecasting (WRF) model outputs using a specialized U-Net architecture enhanced with:
- **Context-aware attention mechanisms** for capturing atmospheric patterns
- **Structural priors** through static geographical features
- **Multivariate Bias Correction (MBC)** loss for preserving statistical distributions
- **Multi-scale structural loss** for maintaining meteorological continuity

## Features

- **Adaptive Spatial Resolution**: Handles variable grid sizes through intelligent padding and tiling
- **Multi-Variable Support**: Simultaneous downscaling of temperature, wind, humidity, and pressure fields
- **Efficient Data Loading**: Smart RAM buffering with prefetching for large datasets
- **Flexible Training**: Mixed precision support, gradient accumulation, and resumable preprocessing
- **Comprehensive Evaluation**: Built-in metrics and visualization tools

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- 64GB+ RAM (for data preprocessing)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/UMBE-LAB/CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution
cd CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Preparation

### Directory Structure

Organize your WRF data as follows:
```
data/
├── raw/
│   ├── geo_em/
│   │   └── geo_em.d03.nc           # Static geographical data
│   ├── met_em_training/            # Input meteorological data (training)
│   │   └── met_em.d03.*            # 3-hourly met_em files
│   ├── wrf_output_training/        # WRF output data (training)
│   │   └── wrfout_d03_*            # Hourly WRF output files
│   ├── met_em_test_typical/        # Test set for typical conditions
│   ├── wrf_output_test_typical/
│   ├── met_em_test_extreme/        # Test set for extreme events
│   └── wrf_output_test_extreme/
└── processed_data/                 # Preprocessed data will be saved here
```

### Input Data Format

- **met_em files**: 3-hourly meteorological input fields
- **WRF output files**: Hourly high-resolution output from WRF model
- **geo_em file**: Static geographical features (terrain, land use, etc.)

### Preprocessing

Run the preprocessing script to prepare training data:

```bash
python preprocess.py --config config.yaml --workers 12
```

**Key options:**
- `--config`: Path to configuration file (default: `config.yaml`)
- `--workers`: Number of parallel workers (default: 12)
- `--force_restart`: Ignore existing processed samples and restart
- `--split SPLIT_NAME`: Process only a specific data split

**What preprocessing does:**
1. Loads met_em files (3-hourly coarse resolution input)
2. Temporally interpolates to match WRF output frequency (hourly)
3. Vertically interpolates from 30 levels (met_em) to configurable levels (default: 10)
4. Normalizes all variables using global statistics from training data
5. Saves preprocessed samples as compressed .npz files

**Resume capability:** The preprocessor automatically detects and skips already-processed samples, making it safe to interrupt and resume.

## Training

### Basic Training

Train the model with default settings:

```bash
python train.py --config config.yaml
```

### Advanced Options

```bash
python train.py \
    --config config.yaml \
    --device cuda \
    --checkpoint checkpoints/latest_checkpoint.pt  # Resume from checkpoint
```

**Key training parameters** (modify in `config.yaml`):
- `num_epochs`: Total training epochs (default: 100)
- `batch_size`: Batch size (default: 4)
- `learning_rate`: Initial learning rate (default: 0.0001)
- `use_static_features`: Include geographical static features (default: true)
- `gradient_accumulation_steps`: Steps for gradient accumulation (default: 2)

### Training Output

Training produces:
- **Checkpoints**: Saved every N epochs in `checkpoints/` directory
- **Best model**: Automatically saved as `best_model.pt`
- **Logs**: Training progress and performance metrics
- **W&B Integration**: Real-time monitoring via Weights & Biases

## Evaluation

Evaluate trained models on test datasets:

```bash
python evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data_path processed_data \
    --split test_typical \
    --output_dir results/
```

**Options:**
- `--checkpoint`: Path to model checkpoint (or multiple for comparison)
- `--split`: Test split name (e.g., `test_typical`, `test_extreme`)
- `--data_path`: Path to preprocessed data
- `--output_dir`: Directory for results and visualizations
- `--level_idx`: Evaluate specific vertical level

**Evaluation outputs:**
- Comprehensive metrics (MSE, MAE, R², bias, etc.)
- Visualizations comparing predictions vs. ground truth
- Statistical distribution analysis
- Spatial error maps

## Configuration

The `config.yaml` file controls all aspects of the pipeline:

### Key Configuration Sections

**Model Architecture:**
```yaml
model:
  architecture:
    base_channels: 256
    channel_multipliers: [1, 2, 3, 4, 5, 6]
    attention_heads: 8
    attention_layers: [2, 3, 4, 5]
```

**Loss Functions:**
```yaml
model:
  loss:
    mse_weight: 1.0
    mbc_enabled: true      # Multivariate Bias Correction
    mbc_weight: 1.0
    gradient_enabled: true  # Spatial gradient preservation
    gradient_weight: 0.15
```

**Data Paths:**
```yaml
data:
  paths:
    processed: 'processed_data/'
    geo_em: 'data/raw/geo_em/geo_em.d03.nc'
    training:
      met_em: 'data/raw/met_em_training'
      wrf_output: 'data/raw/wrf_output_training'
```

## Sample Results

### Example Visualization

![Prediction and ground truth comparisons](figures/results.png)

## Advanced Features

### Adaptive Spatial Resolution

CASPER automatically adapts to different grid sizes:
- **Padding strategy**: For grids smaller than training size
- **Tiling strategy**: For grids larger than training size
- **Mixed strategy**: Combination for grids with mixed dimensions

### Multi-Variable Downscaling

Simultaneously downscales multiple atmospheric variables:
- **3D variables**: Temperature (T), Wind components (U, V), Relative Humidity (RH), Pressure (P)
- **2D variables**: 2-meter temperature (T2), Skin temperature (TSK)

### Multivariate Bias Correction

The MBC loss ensures:
1. **Energy Distance**: Preserves multivariate statistical structure
2. **Quantile Mapping**: Aligns prediction quantiles with ground truth

## Contact

For questions:
- **Email**: leon.wang@concordia.cau
