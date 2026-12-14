# Testing and validation

## Running the tests

```bash
python -m pytest -q                  # everything, about 40 seconds on a CPU
python -m pytest -q -m "not integration"   # without the end-to-end training run
```

Tests always run on the CPU and cannot disturb a job on a GPU. GitHub Actions runs them on every pull request.

To include the regression test of the published result, get `heldout_validation.csv` from the data archive:

```bash
CASPER_HELDOUT_CSV=/path/to/heldout_validation.csv python -m pytest -q
```

## What is tested

| Validation type | Test | Check |
|---|---|---|
| Analytical | `test_losses.py` | Sobel gradients of a linear field equal its slope; L1 of a known offset; loss terms vanish for identical fields |
| Analytical | `test_preprocess.py` | Linear vertical interpolation is exact for a linear profile; destaggering; relative humidity from known inputs |
| Analytical | `test_error_distance.py` | Least squares recovers an exact line and an exact plateau; `d` matches a hand-computed value of √13 |
| Dimensional and scaling | `test_normalization.py` | Physical values are preserved across normalizations; static channels are unchanged |
| Conventions | `test_preprocess.py` | The target "T" is θ; winds are destaggered |
| Size regression | `test_model.py` | The published configuration has exactly 625,717,802 parameters |
| Output regression | `test_example_workflow.py` | Network output statistics match a stored reference; example data match their expected baseline |
| Published-result regression | `test_error_distance.py` | RMSE = 2.36 + 0.36 d, R² 0.60, leave-one-month-out R² 0.49; plateau of 2.61 K up to d = 0.90, then 0.38 K per unit |
| Structural prior | `test_model.py` | An untrained model returns the prior; its 2 m temperature is the input temperature of the surface level |
| Humidity | `test_humidity.py` | Level pressure decreases upward from the surface pressure; the derived humidity is a percentage and changes only the humidity channels |
| Own statistics | `test_own_statistics.py` | The maps standardize the chosen samples; the wrapper returns fields in the shared standardization |
| Integration | `test_example_workflow.py` | `train.py` runs end to end and writes valid checkpoints |
| Error handling | `test_losses.py`, `test_example_workflow.py` | A failure in a loss term or an unreadable sample stops the run; a resumed run reaches the requested epoch |
| Hygiene | `test_repository.py` | No personal machine paths; no file above 10 MB |

## Tolerances

| Check | Tolerance | Why |
|---|---|---|
| Analytical tests | 10⁻⁹ for pure NumPy, 10⁻⁶ to 10⁻⁴ for single-precision torch | Round-off |
| Identical-field SSIM | 10⁻³ | Stabilizing constants in the denominator |
| Network reference | 10⁻³ | Differences between CPUs and thread counts |
| Published fit | Equal after rounding to two decimals, as reported | |
| Interpolation baseline of the example | 10⁻³ K in tests, 0.01 K in the example | Depends only on stored data |
| Example first and last training loss | 0.05 | |
| Example best validation loss | 0.08 | |
| Example T2 RMSE and bias | 0.75 K and 1.0 K | A very small network on 14 hours is sensitive to floating-point differences |

On one machine, two runs of the example are identical to all digits.

## Benchmark cases for scientific validation

These need the data archive and a GPU. See [reproducibility.md](reproducibility.md).

| Case | What it tests |
|---|---|
| Held-out months | Every data-budget model on the months it never saw (112 pairs) |
| Typical and extreme test weeks | Table 2, against quadratic interpolation, random forest, U-Net L1 and GAN baselines |
| Station observations | July 2010 (Québec) and June 2021 (British Columbia, Alberta) against 48 ECCC stations: a comparison with measurements |
| Vancouver, Calgary, Toronto | Transfer to domains that contributed no training data |

## Before merging a change

Run the tests. If the change touches `model.py`, `train.py`, `data_loader.py`, `preprocess.py` or
`config.yaml`, also run the example. Any change to a reference value needs a human reviewer and an
explanation in the pull request.
