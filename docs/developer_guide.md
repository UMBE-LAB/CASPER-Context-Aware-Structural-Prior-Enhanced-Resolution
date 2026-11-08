# Developer guide

## Workflow

```
NARR (32 km) ──WPS──▶ met_em (1 km) ──┐
                                      ├─ preprocess.py ─▶ sample_*.npz + normalization_params.json
WRF (1 km) ─────────▶ wrfout ─────────┘                          │
                                                                 ▼
                                    train.py + data_loader.py + model.py ─▶ checkpoints/best_model.pt
                                                                 │
                ┌───────────────────────────┬────────────────────┼────────────────────────┐
                ▼                           ▼                    ▼                        ▼
       evaluate_multiple.py      experiments/data_budget/  experiments/transfer/  experiments/validation/
       metrics, maps, spectra    error-distance relation   decoder fine-tuning    new regions, stations
```

## Important files

| File or folder | Purpose |
|---|---|
| `model.py` | `WRFUNet`, the five loss classes, `create_adaptive_model` |
| `train.py` | `Trainer`, the training loop and checkpointing |
| `data_loader.py` | `OptimizedWRFDataset` with an in-RAM cache; `create_data_loaders` |
| `preprocess.py` | WRF and WPS files to normalized samples |
| `adaptive_spatial.py` | Padding and tiling for grids of other sizes |
| `config.yaml` | The configuration of every model in the paper |
| `evaluate_multiple.py` | Metrics and figures for several models at once |
| `experiments/data_budget/` | How much data and which data: the error-distance relation |
| `experiments/transfer/` | Regional adaptation and the normalization bridge |
| `experiments/validation/` | Inference on new domains and station validation |
| `experiments/paper_results/` | Baselines and the drivers for Table 2 and Figures 4–7 |
| `examples/quickstart/` | A small example that runs on a CPU |
| `tests/` | Automatic tests |

## Design decisions

- **Full domain, no patching.** The network sees all 363 × 390 cells, keeping long-range structure at the cost of memory.
- **One normalization for all data-budget models.** Statistics come from the eight-month set, so differences in skill
  come from the training data alone. Checkpoints trained under other statistics need `norm_bridge.py`.
- **Deterministic model.** It is treated as a fixed instrument for studying data requirements. The paper makes no claim
  that it outperforms generative models.
- **Decoder-only fine-tuning.** Fewer free parameters suit the small samples available in a new region.
- **Pure L1 pixel term with structure terms.** Weights came from an ablation over 15 loss configurations.
- **No mixed precision.** Numerical stability of the gradient-based loss terms at small batch size.
- **Centre distance in T2–RH space.** Computable before any simulation is run, from any reanalysis.

## Constraints that are easy to break

- `GroupNorm(32, channels)` requires every level's channel count to be a multiple of 32.
- Channels are hard-coded in several places: 53 inputs, 42 outputs, 51 dynamic and 2 static.
- Output channel order matters everywhere: T2 is 40, TSK is 41.
- Two datasets preprocessed separately have different statistics. Never mix them without `norm_bridge.py`.

## Fragile parts

- `create_adaptive_model` overwrites the variable list in the configuration it receives.
- `data_loader.py` uses a background prefetch thread and a large RAM cache, which can exhaust memory if several
  trainings share a machine. Set `CASPER_MAX_CACHE_GB`.
- `evaluate_multiple.py` is 5,600 lines long and is the riskiest file to edit.
- Scripts in `experiments/paper_results/` are records of what was run and depend on a project layout.

## Performance-critical code

- `data_loader.py`: disk reads dominate. In the multi-month runs the GPU can wait for data up to about 70% of the time. Keep
  preprocessed data on an NVMe disk.
- `model.py`, `MBCLoss`: the energy distance is quadratic in `mbc_spatial_samples`.
- `SpatialGradientLoss` computes gradients in chunks of 32 channels to limit memory use.

## Adding a new region

Follow "Applying CASPER to a new region or event" in the README, and see [troubleshooting.md](troubleshooting.md).

## Starter tasks for new students

These are self-contained and do not change published results.

1. Add a test for `guided_select.py` using a small synthetic set of (T2, RH) points.
2. Add unit tests for the metrics in `evaluate_multiple.py`.
3. Move the channel numbers (53, 42, 51, 40, 41) into one module of named constants.
4. Add a `--dry-run` option to `preprocess.py` that reports missing files.
5. Split `evaluate_multiple.py` into metrics, plotting and command-line modules.
