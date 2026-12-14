# `heldout_validation.csv`: columns and how to fit the error–distance relation

`validate_heldout.py` writes one row per `(model, held-out month)` pair: a data-budget model
evaluated on a month it was **not** trained on (same Montréal d03 domain), scored against the WRF
simulation. In the paper there are 112 pairs from 23 models trained on one to seven of the eight
months; the table of these pairs is in the data archive. `rmse_T2_K` is the held-out-month 2 m air-temperature RMSE.

## Fitting the relation

    T2 RMSE = 2.36 + 0.36 · d        R² = 0.60,  leave-one-month-out R² = 0.49,
                                     slope 95% CI ≈ 0.19–0.42 (month-block bootstrap)
    T2 RMSE = 2.61 up to d = 0.90, then + 0.38 · (d − 0.90)      R² = 0.61,  leave-one-month-out R² = 0.49

Fit `rmse_T2_K` on **`d_center_std`**:

    python fit_error_distance.py

The fit reads only the CSV (numpy + pandas).

## Columns

| column | definition |
|---|---|
| `model`, `train_months`, `n_train_months`, `n_train_samples`, `epoch` | the run and the months it was trained on |
| `eval_month`, `n_eval_samples` | the held-out month and the number of hourly samples scored (`--stride`) |
| `rmse_T2_K`, `mae_T2_K`, `bias_T2_K` | 2 m temperature error in K |
| `rmse_all_norm` | RMSE over all 42 output channels in normalized units |
| `d_center_std` | **the paper's d**: standardized-Euclidean centre distance `‖(mean_target − mean_train) / std_train‖` in the training cloud's per-axis (T2, RH) z-space; `similarity_metrics.all_metrics(...)['center']` |
| `d_edge_mean` | mean over eval-month samples of the distance **beyond** the training per-axis support box (0 inside), same z-space; `['edge_mean']` |
| `rmse_T2_bias_part_K`, `rmse_T2_remainder_K` | archived table only: the part of the error due to the domain-mean bias of each hour, and the remainder (their squares add up to the squared `rmse_T2_K`) |
| `rmse_T2_interpolated_input_K` | archived table only: error of the interpolated input on the same month |
| `d_fixed_scale` | archived table only: the centre distance with both axes divided by fixed climatological standard deviations (11.9 K and 12.4%) |

Both distances are deterministic functions of `features.csv` (per-sample domain-mean T2 and RH for
each month, from `similarity_features.py`) and the `train_months` / `eval_month` fields:

```python
import similarity_metrics as SM
SM.all_metrics(["200207"], "198101")["center"]
```

`fig_error_distance.py --si` compares the centre distance against the edge and nearest-neighbour
alternatives.
