# Quick-start example

Trains a small CASPER network on real data on a CPU, using the same `train.py`, data loader and loss as the paper.

## Run it

From any folder, with the environment from [`docs/installation.md`](../../docs/installation.md) active:

```bash
bash examples/quickstart/run_example.sh
```

| | |
|---|---|
| Expected runtime | About 2 minutes on 4 CPU cores |
| Memory | About 2 GB of RAM (1.9 GB measured). No GPU is used, even if one is present |
| Disk | About 10 MB for the output |

## What it does

| Step | Script | Output in `output/` |
|---|---|---|
| Train for 40 epochs | `train.py` with `config_quickstart.yaml` | `checkpoints/best_model.pt`, `checkpoints/history.csv` |
| Score on four held-out hours | `evaluate_example.py` | `metrics.json`, `fields_t2.npz` |
| Plot | `plot_results.py` | `quickstart_t2.png` |
| Check against the reference | `compare_with_expected.py` | Printed table; exit code 1 if out of tolerance |

## Input

`input/` holds a 64 × 64 km crop of the 1 km Montréal domain (6 MB), in the same layout as the full preprocessed data:
14 training hours from seven months, and four test hours from July 2008, a month the example never trains on.
`make_input.py` records how it was made.

## Expected output

`expected_output/metrics.json`, and `expected_output/quickstart_t2.png` for the figure.

| Quantity | Expected |
|---|---|
| Parameters | 1,797,290 |
| Training loss, first to last epoch | 0.47 to 0.23 |
| Best validation loss | 0.26 |
| T2 RMSE, this model | 1.38 K |
| T2 RMSE, interpolated input | 1.87 K |

## How to read the result

**This example checks the workflow and is not a demonstration of skill.** The model has 1.8 M parameters and 14 training
hours, against 626 M parameters and 5,902 hours in the paper. Like the published model it predicts a correction to the
interpolated input, so training starts at the error of the interpolated input and lowers it. The training loss should
fall, and the numbers should match the reference.

Tolerances are explained in [`docs/validation.md`](../../docs/validation.md).
