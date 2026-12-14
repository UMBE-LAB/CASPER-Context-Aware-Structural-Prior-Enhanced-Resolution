# Theory, methods and conventions

The full description is in the paper (Marey et al., 2026, [arXiv:2609.40140](https://arxiv.org/abs/2609.40140)).
This page summarizes it and records the conventions the code actually uses.

## Problem

CASPER maps coarse reanalysis to a 1 km regional simulation, hour by hour. The input is NARR (32 km)
interpolated to the 1 km grid by WPS. The target is a WRF 4.3 simulation of the Montréal–Ottawa domain.
The mapping is deterministic and has no time dependence: each hour is treated on its own.

## Network

A U-Net (`model.py`, `WRFUNet`). Six encoder stages, a bottleneck and six decoder stages, with
`base_channels × [1, 2, 3, 4, 5, 6]` channels and 625,717,802 parameters in the published configuration.

- An 8-channel sinusoidal positional encoding is added to the input.
- Residual blocks use two 3×3 convolutions, GroupNorm with 32 groups, SiLU and dropout of 0.1.
- Self-attention is only active where the feature map has 32 pixels or fewer per side.
- Because of the 32 groups, every level's channel count must be a multiple of 32.

## Structural prior

With `model.residual_skip: true` (the published configuration) the network predicts a correction to the
interpolated coarse input: `output = prior(input) + network(input)`. The prior is fixed and is computed from the
input channels (`WRFUNet._residual_prior`):

| Output | Prior |
|---|---|
| Potential temperature, 10 levels | `T (10⁵ / P)^0.2857` from the input temperature and pressure of the level of the same rank |
| U, V, 10 levels | The input wind components |
| Relative humidity, 10 levels | The input relative humidity, when the target is the relative humidity at air temperature |
| T2, TSK | The input temperature of the surface level, which is the 2 m temperature of the reanalysis |

The output projection is initialized at zero, so training starts from the prior. With `residual_skip: false`
the network predicts the field itself; the paper uses five such models as a contrast.

## Loss

`L = 0.5 L_MAE + 2.0 L_grad + 0.5 L_MS + 0.1 L_patch + 0.1 L_MBC`, evaluated in normalized units.

| Term | Class in `model.py` | Definition |
|---|---|---|
| `L_MAE` | `compute_loss` | Mean absolute error over all channels |
| `L_grad` | `SpatialGradientLoss` | Huber loss on Sobel `∂x`, `∂y` and gradient magnitude, averaged |
| `L_MS` | `MultiScaleStructuralLoss` | `1 − SSIM` at scales 1, 2, 4, 8 with weights 0.4, 0.3, 0.2, 0.1 |
| `L_patch` | `LocalPatchLoss` | `1 −` normalized correlation over 32 patches of 16×16 pixels, at the same locations in prediction and target |
| `L_MBC` | `MBCLoss` | Energy distance over 1,200 random pixels, plus quantile matching at 99 levels |

## Training

AdamW, learning rate 10⁻⁴, weight decay 10⁻⁴, cosine schedule down to 10⁻⁶, 100 epochs, gradient
clipping at 1.0. The validation set is a random 10% of the training hours with a fixed seed of 42 and
is used only for early stopping (patience 15, minimum improvement 10⁻⁴).

## Error–distance relation

The central result of the paper. For a model trained on a set of months and evaluated on a month it
never saw:

`T2 RMSE = 2.36 + 0.36 d`, with `d = ‖(mean_target − mean_train) / std_train‖`

Each point is one hour's domain-mean (T2, RH), and `std_train` is the per-axis standard deviation of
the training cloud. Fitted on 112 (model, held-out month) pairs: R² = 0.60, leave-one-month-out R² = 0.49,
slope 95% confidence interval 0.19–0.42 from a month-block bootstrap. The growth is not uniform: the error
stays near 2.61 K up to `d = 0.90` and rises by 0.38 K per unit beyond (R² = 0.61, leave-one-month-out
R² = 0.49, with the threshold chosen again in every fold). Among the 64 pairs with `d < 2` the distance does
not rank the cases. Without the structural prior the slope is 3.2 K per unit on the same pairs.
See `experiments/data_budget/`.

## Regional adaptation

To apply a trained model to a new region, the encoder is frozen and the decoder is fine-tuned on a small
sample of that region's own simulation (`experiments/transfer/finetune_transfer.py`). Samples can be
chosen at random or to cover the region's climate by farthest-point selection (`guided_select.py`); in the
paper the two give the same error. Relative humidity is left out of the fine-tuning loss, because the
pressure map of `humidity.py` belongs to the Montréal–Ottawa domain.

## Units and conventions

| Quantity | Name in the data | Units | Notes |
|---|---|---|---|
| Input air temperature | `T` (WPS `TT`) | K | Level 0 is the 2 m value |
| Input winds | `U`, `V` (WPS `UU`, `VV`) | m s⁻¹ | Destaggered to mass points, grid-relative |
| Input relative humidity | `RH` | % | From WPS |
| Input pressure | `P` (WPS `PRES`), `PSFC` | Pa | |
| Terrain height | `static_HGT_M` | m | |
| Land use | `static_LU_INDEX` | category | Normalized like a continuous field |
| Target 3-D "T" | `T` | K | **Potential temperature θ**, not air temperature. WRF `T` perturbation + 300 K |
| Target winds | `U`, `V` | m s⁻¹ | Destaggered, grid-relative |
| Target relative humidity | `RH` | %, 0–100 | With respect to saturation over water at air temperature. Derived when a sample is loaded (`humidity.py`, `data.rh_at_air_temperature`) from the humidity variable of the processed files, which is referred to saturation at potential temperature |
| Target 2 m temperature, skin temperature | `T2`, `TSK` | K | |

- **Winds** are relative to the model grid. Positive `U` points toward increasing `x`, positive `V` toward
  increasing `y`. To obtain earth-relative winds, rotate with WRF's `COSALPHA` and `SINALPHA`.
- **Grid.** Lambert conformal projection, 1 km spacing, 363 × 390 cells for Montréal. Arrays are ordered
  `(channel, y, x)`, and `y` increases northward as in WRF.
- **Vertical levels.** Level 0 is nearest the surface. Fields are interpolated linearly in normalized
  level *index* to 10 levels: from 30 input levels (WPS) and from 39 output levels (WRF eta). The pressures
  970 … 105 hPa are representative values for these levels.
- **Time.** UTC. Forcing is 3-hourly and is interpolated linearly in time to the hourly targets.
- **Nondimensionalization.** Each variable is standardized as `(x − μ) / σ`, with one μ and one σ per
  variable shared by all of its levels, computed on the training set and stored in
  `inference_info/normalization_params.json`. All 23 data-budget models use the same statistics from the
  eight-month set. Denormalize a model's output with the statistics it was **trained** with.
