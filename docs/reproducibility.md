# Reproducing the published results

## Which version produced which result

The paper is Marey et al. (2026), arXiv:2609.40140, submitted to *npj Natural Hazards*.

### Revised manuscript

Version **1.1.0** of this repository is the code of the revised manuscript. Three options of the configuration
distinguish it from `v1.0.0-arxiv`, all set in `config.yaml`:

| Option | Meaning | Code |
|---|---|---|
| `model.residual_skip: true` | The network predicts a correction to the interpolated coarse input | `model.py` |
| `data.rh_at_air_temperature: true` | The humidity target is the relative humidity at air temperature | `humidity.py`, `data_loader.py` |
| `data.norm_override` (optional) | Standardization with a configuration's own statistics | `experiments/data_budget/own_statistics.py` |

All 24 data-budget configurations and their repeated trainings use the first two; the five contrast models that
predict the field itself are trained with `make_experiment.py --absolute`, and the configurations with their own
statistics with `--own_statistics`. Version 2 of the data archive holds the eight-month model of the revised
manuscript, its three fine-tuned versions, `level_pressure.npz`, `rh_statistics.json` and the table of the 112
held-out pairs.

| Result of the revised manuscript | Data | Script |
|---|---|---|
| Error–distance relation (Figures 2 and 3, Supplementary Table S3) | `heldout_validation.csv` (archive, version 2) | `experiments/data_budget/fit_error_distance.py` |
| Held-out scores of a trained configuration | Preprocessed months, checkpoint | `experiments/data_budget/validate_heldout.py` |
| Training of any configuration | Preprocessed months | `experiments/data_budget/make_experiment.py`, `train.py` |
| Scores on the test weeks, maps, spectra and distributions | Test weeks, checkpoint | `evaluate_multiple.py` |
| Regional adaptation | Transfer windows (archive) | `experiments/transfer/finetune_transfer.py` |

### First submission

Figure and table numbers in this part follow the first submission.

Tag **`v1.0.0-arxiv`** (commit `635b9b1`) is the code that corresponds to the arXiv paper. Its `model.py`,
`train.py`, `data_loader.py`, `preprocess.py`, `adaptive_spatial.py`, `config.yaml` and `evaluate_multiple.py`
were compared line by line with the working copy that trained the models. The only differences are
a log message, the per-epoch `history.csv` and the optional cache limit, none of which affect results.
The drivers in `experiments/paper_results/` were added afterwards.

The checkpoints and tables of version 1 of the data archive and the numbers of the first submission come from
`v1.0.0-arxiv`. To repeat the training behind a result of the first submission, use that tag. The archived targets
and inputs are the same in both versions of the archive.

| Result | Code version | Data | Script | Notes |
|---|---|---|---|---|
| Table 1 | none | Literature review | none | No computation |
| Figure 1 | none | none | none | Schematic, drawn by hand |
| Figure 2 | v1.0.0-arxiv | `features.csv`, `heldout_validation.csv` (archive) | `experiments/data_budget/fig_budget_vs_distance.py` | No GPU needed |
| Figure 3 and the relation | v1.0.0-arxiv | `features.csv`, `heldout_validation.csv` (archive) | `fit_error_distance.py`, `fig_error_distance.py` in `experiments/data_budget/` | Fit verified on 2026-11-08 from the archived CSV |
| Table 2 | v1.0.0-arxiv for CASPER and the L1 U-Net | Test weeks and trained models | `experiments/paper_results/table2_all_methods.py` with `train_rf.py`, `train_gan.py` | Quadratic baseline is fitted inside the script |
| Figure 4 | v1.0.0-arxiv | Test weeks and trained models | `experiments/paper_results/fig4_spatial_maps.py` | Extreme test set |
| Figure 5 | v1.0.0-arxiv | Output of `table2_all_methods.py` | `experiments/paper_results/fig5_power_spectra.py --split test_extreme` | Pixel-identical to the submitted figure on 2026-11-08 |
| Figure 6 | v1.0.0-arxiv | NARR, event inputs and ECCC stations | `fig6_case_studies.py`, `fig6_station_timeseries.py`, `fig6_combine.py` in `experiments/paper_results/` | |
| Figure 7a–c | v1.0.0-arxiv | Transfer windows (archive) | `experiments/paper_results/fig7_transfer.py`, `experiments/transfer/finetune_transfer.py` | |
| Figure 7d | v1.0.0-arxiv | Transfer windows (archive) | `experiments/paper_results/fig7d_budget_ladder.py`, `experiments/transfer/guided_select.py` | |

"Archive" means the Zenodo record [10.5281/zenodo.23392025](https://doi.org/10.5281/zenodo.23392025), described
in [input_output.md](input_output.md). The archive holds the eight-month model. The 23 data-budget models
are retrained as described under Training in the README; their configurations differ only in the months used.

## Fastest check of the main result

```bash
pip install -r requirements.txt
python experiments/data_budget/fit_error_distance.py --csv heldout_validation.csv
```

Expected: `a = 2.36`, `b = 0.36`, `R² = 0.60`, leave-one-month-out `R² = 0.49`, slope 95% CI 0.19–0.42; plateau of
2.61 K up to `d0 = 0.90`, then 0.38 K per unit (`R² = 0.61`, leave-one-month-out `R² = 0.49`).

## Seeds

| What | Seed |
|---|---|
| Train/validation split | Fixed at 42 in `data_loader.py` |
| Weight initialization and shuffling, published models | **None was set**, so the published runs cannot be reproduced bit for bit |
| Weight initialization and shuffling, new runs | Optional `training.seed` in the configuration |
| Normalization statistics | Random subset of up to 3,000 samples, unseeded. Use the archived `normalization_params.json` |
| Random subsets of months | Chosen once from a fixed seed before results were examined; the months are recorded in `heldout_validation.csv` |
| Fine-tuning sample selection, bootstrap | `--seed`, default 0 |

## Tolerances and expected differences

See [validation.md](validation.md) for numerical tolerances.

- A retrained model will not match a published checkpoint exactly, because the published training was not seeded and
  GPU operations are not deterministic. Six repeated trainings with other seeds in the revised manuscript measure the
  size of this effect (pooled standard deviation of 0.16 K on held-out months).
- Training used one GPU. There is no multi-GPU or distributed code.
- The training runs of the revised manuscript took about 13 minutes per epoch for four months and 28 minutes per epoch
  for eight months (47 hours for the eight-month model) on one RTX 6000 Ada GPU.
- The `experiments/paper_results/` scripts expect the project layout in their
  [README](../experiments/paper_results/README.md).
