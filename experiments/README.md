# Experiments

Scripts behind the paper's results. Every script takes paths as arguments; run `python <script> -h`.

## `data_budget/`: how much data, which data, and measuring generalization

| Script | Purpose | Needs |
|---|---|---|
| `make_experiment.py` | Build a training run from a subset of the eight months (symlinks + config); `--own_statistics`, `--absolute`, `--seed` | preprocessed months |
| `own_statistics.py` | Standardization with a configuration's own statistics: the maps, and a wrapper to score such a model | preprocessed months |
| `similarity_features.py` | Per-sample domain-mean (T2, RH) of each month → `features.csv` | preprocessed months |
| `similarity_metrics.py` | Distances between a training month-set and a target month (standardized-Euclidean centre distance d, edge and nearest-neighbour variants) | `features.csv` |
| `validate_heldout.py` | Score every trained run on its held-out months → `heldout_validation.csv` | checkpoints + preprocessed months |
| `fit_error_distance.py` | Fit RMSE = a + b·d and the plateau form, leave-one-month-out R², month-block bootstrap CI | `heldout_validation.csv` only |
| `fig_budget_vs_distance.py` | **Figure 2**: error by training budget, coloured by distance | the two CSVs |
| `fig_error_distance.py` | **Figure 3**: the error–distance relation and its leave-one-month-out validation (`--si`: distance-metric comparison) | the two CSVs |

Once `features.csv` and `heldout_validation.csv` exist, the fit and Figures 2–3 need neither a GPU
nor the simulation data. [`DISTANCE_COLUMNS_README.md`](data_budget/DISTANCE_COLUMNS_README.md)
documents the columns.

All runs used `config.yaml` unchanged except for the training months (100 epochs, early-stopping
patience 15). The paper uses 23 runs (one to seven months each, 112 model/held-out-month pairs);
the months behind each run are recorded in the `train_months` column of `heldout_validation.csv`.

## `transfer/`: regional adaptation

| Script | Purpose |
|---|---|
| `norm_bridge.py` | Convert between two datasets' normalizations through physical units (static channels passed through) |
| `finetune_transfer.py` | Freeze the encoder, fine-tune the decoder on a target region's samples (random, or an explicit `--select_list`) |
| `guided_select.py` | Farthest-point (coverage) selection over sample-mean (T2, RH): nested lists for a budget ladder |

Typical use:

```bash
python guided_select.py --samples_dir <city>/city_preprocessed --name city --budgets 8 16 32 64 128 256
python finetune_transfer.py --base_ckpt b8_all.pt --model_norm <train>/inference_info/normalization_params.json \
    --samples_dir <city>/city_preprocessed --data_norm <city>/inference_info/normalization_params.json \
    --select_list guided_lists/city_n128.txt --out ft_city_g128.pt
```

## `validation/`: new domains, heat events, stations

| Script | Purpose |
|---|---|
| `infer_casper.py` | Run a checkpoint over preprocessed samples → NetCDF of T2, TSK, 970 hPa winds with the domain's lat/lon |
| `validate_stations.py` | Match the NetCDF to hourly ECCC station observations: per-station MAE, bias, correlation, RMSE + figure |
| `eccc_obs.py` | Client for the MSC GeoMet `climate-hourly` API |
