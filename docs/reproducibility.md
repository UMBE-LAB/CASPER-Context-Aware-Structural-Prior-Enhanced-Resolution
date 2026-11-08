# Reproducing the published results

## Which version produced which result

The paper is Marey et al. (2026), arXiv:2609.40140, submitted to *npj Natural Hazards*. Figure and table
numbers below follow the submitted manuscript.

Tag **`v1.0.0-arxiv`** (commit `635b9b1`) is the code that corresponds to the arXiv paper. Its `model.py`,
`train.py`, `data_loader.py`, `preprocess.py`, `adaptive_spatial.py`, `config.yaml` and `evaluate_multiple.py`
were compared line by line with the working copy that trained the models. The only differences are
a log message, the per-epoch `history.csv` and the optional cache limit, none of which affect results.
The drivers in `experiments/paper_results/` were added afterwards.

The published checkpoints, archived targets and published numbers all come from `v1.0.0-arxiv`. To repeat the
preprocessing or training behind a published result, use that tag. Data preprocessed or models trained with a later
version are not interchangeable with them.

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

"Archive" means the Zenodo record [10.5281/zenodo.23392026](https://doi.org/10.5281/zenodo.23392026), described
in [input_output.md](input_output.md). The archive holds the eight-month model. The 23 data-budget models
are retrained as described under Training in the README; their configurations differ only in the months used.

## Fastest check of the main result

```bash
pip install -r requirements.txt
python experiments/data_budget/fit_error_distance.py --csv heldout_validation.csv
```

Expected: `a = 0.83`, `b = 2.95`, `R² = 0.90`, leave-one-month-out `R² = 0.89`, slope 95% CI 2.50–3.10.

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
  GPU operations are not deterministic. The additional seeds in the journal revision measure the size of this effect.
- Training used one GPU. There is no multi-GPU or distributed code.
- The published training runs took 3 minutes per epoch for one month and 31 minutes per epoch for eight months.
- The `experiments/paper_results/` scripts expect the project layout in their
  [README](../experiments/paper_results/README.md).

## Revision in progress

Additional experiments for the journal revision are running and are not yet in this repository. See
[limitations.md](limitations.md).
