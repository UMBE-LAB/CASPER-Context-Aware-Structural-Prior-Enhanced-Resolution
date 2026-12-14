# Inputs and outputs

## Raw inputs (only needed to create new data)

```
data/raw/
├── geo_em/geo_em.d03.nc               static fields (terrain, land use) from WPS geogrid
├── met_em_training/met_em.d03.*       3-hourly NARR forcing on the 1 km grid, from WPS metgrid
├── wrf_output_training/wrfout_d03_*   hourly WRF output (the target; not needed for inference)
└── met_em_test_*/, wrf_output_test_*/ the test splits
```

Paths are set in `config.yaml` under `data.paths`.

## Preprocessed samples

`preprocess.py` writes one compressed file per hour. Training and evaluation read only these files.

```
<processed_root>/
├── inference_info/
│   ├── normalization_params.json      statistics of the training split
│   ├── variable_config.json           variables, levels and bounds
│   ├── level_pressure.npz             pressure of the output levels (humidity.py)
│   └── rh_statistics.json             mean and standard deviation of the derived relative humidity
├── training_preprocessed/sample_YYYYMMDD_HHMMSS.npz
├── test_typical_preprocessed/...
└── test_extreme_preprocessed/...
```

Each `sample_*.npz` holds normalized fields, stored as `float64` in the full data and `float16` in the example:

| Key | Shape | Content |
|---|---|---|
| `input` | `(53, y, x)` | See the input layout |
| `output` | `(42, y, x)` | See the output layout; absent in inference mode |
| `timestamp` | scalar string | `YYYYMMDD_HHMMSS`, UTC |

**Input layout:** U 0–9, V 10–19, T 20–29, RH 30–39, P 40–49, PSFC 50, LU_INDEX 51, HGT_M 52.

**Output layout:** T (θ) 0–9, U 10–19, V 20–29, RH 30–39, T2 40, TSK 41.

Physical value: `x_raw = x * std + mean`, with `normalization_params[section][variable]`, where `section`
is `input` or `output`.

**Relative humidity.** The humidity variable written by `preprocess.py` is referred to the saturation vapour
pressure at potential temperature. With `data.rh_at_air_temperature: true` (the published configuration) the
target seen by training and evaluation is the relative humidity with respect to saturation at air temperature,
derived when a sample is loaded (`humidity.py`) and standardized with `rh_statistics.json`. The derivation needs
the pressure of the ten output levels, which `level_pressure.npz` gives from the hybrid coordinate of WRF
(`c3h`, `c4h`, `p_top`) and a map of the ratio between the simulated and the input surface pressure (`ratio`).
The two files of the Montréal–Ottawa domain are in the data archive. The humidity predicted by a model trained
on the processed variable is converted with `humidity.relative_humidity`.

## Output files

| File | Written by | Content |
|---|---|---|
| `checkpoints/best_model.pt`, `latest_checkpoint.pt` | `train.py` | Dictionary with `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `best_val_loss`, `global_step`, `metrics`, `config` |
| `checkpoints/history.csv` | `train.py` | `epoch, train_loss, val_loss, train_mse, val_mse, val_rmse, lr, minutes` |
| Figures and metrics | `evaluate_multiple.py` | Maps, spectra, distributions, RMSE, MAE, bias, R², KS |
| `run.nc` | `experiments/validation/infer_casper.py` | NetCDF with `T2`, `TSK` (K), `U970`, `V970` (m s⁻¹), `lat`, `lon`, `time` |
| `features.csv` | `experiments/data_budget/similarity_features.py` | Per-sample domain-mean (T2, RH) |
| `heldout_validation.csv` | `experiments/data_budget/validate_heldout.py` | See `DISTANCE_COLUMNS_README.md` |

## Data sources and archive

| Data | Location | Conditions |
|---|---|---|
| NARR | [NCAR RDA ds608.0](https://rda.ucar.edu/datasets/ds608.0/) | Public; see the archive's terms |
| Station observations | Environment and Climate Change Canada, MSC GeoMet API | Public; fetched by `experiments/validation/eccc_obs.py` |
| WRF targets, model inputs, trained 8-month model, transfer windows and fine-tuned models | Zenodo, DOI [10.5281/zenodo.23392025](https://doi.org/10.5281/zenodo.23392025) | CC BY 4.0. Version 2 holds the model, the fine-tuned models and the tables of the revised paper |

The archive stores 16-bit CF-NetCDF, one file per month: inputs as `CASPER_NARRin1km_*.nc` and targets as
`CASPER_WRF1km_*.nc`, with variable names as above. Its README explains how to assemble the fields into model inputs.

Large files never go in this repository. The only data here are the 6 MB in `examples/quickstart/input/`.

## Preprocessing

`python preprocess.py --config config.yaml --workers 12` does the following:

1. Pairs each hourly WRF file with the two surrounding 3-hourly forcing files and interpolates linearly in time.
2. Destaggers winds and interpolates to 10 levels (see [theory.md](theory.md)).
3. Clips values to `data.validation.bounds` and fills missing values.
4. Computes the statistics on up to 3,000 random samples of the training split.
5. Normalizes each hour and writes the `.npz` file.

For a new region or event with no WRF run, set `preprocessing.inference_mode: true`.

## Postprocessing

Outputs are denormalized with the statistics of the training data. To compare a model with data
preprocessed under other statistics, use `experiments/transfer/norm_bridge.py`.
