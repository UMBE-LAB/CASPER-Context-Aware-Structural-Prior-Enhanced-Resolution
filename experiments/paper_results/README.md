# Drivers for Table 2 and Figures 4–7

These are the scripts that produced the results of the first submission (tag `v1.0.0-arxiv`; figure and table numbers
are those of that version), with personal paths replaced by a configurable project root. They are records of what was run: they read checkpoints, data and caches from an expected layout, and
need the data archive and a GPU unless stated. For new work, prefer `evaluate_multiple.py` and `experiments/`.

Set the project root before running:

```bash
export CASPER_PROJECT_ROOT=/path/to/project
```

| Script | Result | Reads (under `CASPER_PROJECT_ROOT`) | Writes |
|---|---|---|---|
| `train_rf.py --data_path <root>` | Random-forest baseline | preprocessed training data | `RF_b8.pkl` |
| `train_gan.py --data_path <root>` | Conditional GAN baseline | preprocessed training data | `gan_run/` |
| `table2_all_methods.py` | Table 2 | `processed_data_sw/`, test splits, checkpoints | `gan_comparison/table1_all5.json`, `spectra_all5.npz`, `fields_all5.npz` |
| `fig4_spatial_maps.py` | Figure 4 | test splits, checkpoints | `figures/06_spatial_maps_gan*.png` |
| `fig5_power_spectra.py --split test_extreme` | Figure 5 | `gan_comparison/spectra_all5.npz`, `table1_all5.json`; no GPU | `figures/08_power_spectra_extreme.png` |
| `fig6_case_studies.py`, `fig6_station_timeseries.py`, `fig6_combine.py` | Figure 6 | test splits, event inputs, station data | `figures/06_case_studies.png`, `07_station_timeseries.png`, `07_case_studies_full.png` |
| `fig7_transfer.py` | Figure 7a–c | transfer windows, checkpoints; `--replot` needs no GPU | `figures/09_transfer_*.png` |
| `fig7d_budget_ladder.py` | Figure 7d | fine-tuned budget ladder | `figures/09_transfer_d_budget.png` |

`spatial_panels.py`, `corrdiff_dataset.py` and `fig_style.py` are helpers. Output file names keep the numbering used
while the paper was being written, which differs from the final figure numbers.

The default location of the L1 U-Net checkpoint can be overridden with the `L1_CKPT` environment variable.

**Checks made on 2026-11-08.** `fig5_power_spectra.py` was re-run and its output is pixel-identical to the submitted
Figure 5. The others were checked to start and to resolve all their imports, but were not re-run end to end, because
they need a GPU and the shared GPUs were in use.
