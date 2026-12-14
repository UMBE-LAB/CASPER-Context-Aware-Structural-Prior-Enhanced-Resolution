# CASPER: Context-Aware Structural Prior Enhanced Resolution

[![arXiv](https://img.shields.io/badge/arXiv-2609.40140-b31b1b.svg)](https://arxiv.org/abs/2609.40140)
[![tests](https://github.com/UMBE-LAB/CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution/actions/workflows/tests.yml/badge.svg)](https://github.com/UMBE-LAB/CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution/actions/workflows/tests.yml)

**Status: research prototype.** This is the code of one paper. It is used for research and is not yet a
general-purpose tool. Bugs may be fixed, and major new features are not planned.

Code for **"Less is more: error-distance scaling relation for data-efficient kilometer-scale
downscaling of extreme heat"** (Marey et al., 2026, [arXiv:2609.40140](https://arxiv.org/abs/2609.40140)).

Kilometer-scale deep-learning downscaling is usually trained on decades of regional-climate
simulation, which few groups can afford. This repository contains the model and the experiments
the paper uses to ask four practical questions:

1. **How much simulation is needed?** For targets across the year, held-out error depends on how
far the target climate lies from the training climate, not on how many months were simulated.
Across 112 (model, held-out month) pairs, the 2 m temperature RMSE stays near 2.6 K up to a
climatological distance d of 0.9 and rises by 0.4 K per unit beyond (straight-line fit
2.36 + 0.36 d, R² = 0.60; leave-one-month-out R² = 0.49). On extreme and typical summer weeks,
four months, half of the simulation, match all eight with the right choice of months.
2. **Which data should be simulated?** Months chosen to span the target climate, instead of
simply more months.
3. **How should generalization be measured?** By the climatological distance d between the
target and the training data, which can be computed *before* any simulation is run. Within two
units of distance the model improves on the interpolated input in most cases. Predicting a
correction to the interpolated input, instead of the field itself, lowers the growth of error
with distance from 3.2 to 0.4 K per unit.
4. **How is a model adapted to a new region?** By fine-tuning the decoder on a small sample of the
new region's own simulation. A few weeks bring the error on days withheld from fine-tuning
18 to 38% below the interpolated input in two new regions.

CASPER itself is a deterministic U-Net with attention and a multi-component loss. It predicts a
correction to the interpolated coarse input (`model.residual_skip`). It is the fixed instrument for
these experiments. Trained on the same eight months, it matches a diffusion baseline in 2 m
temperature at half its training time, and the diffusion baseline is closer to the target spectrum
of near-surface temperature.

The code is meant for students and researchers who want to reproduce the paper, or to study or
apply kilometer-scale downscaling in a new region. Its limitations are listed in
[`docs/limitations.md`](docs/limitations.md).

<p align="center">
  <img src="docs/images/casper_framework.png" width="780" alt="The CASPER framework: training months chosen to span the climate, a U-Net with a structure-preserving loss that predicts a correction to the interpolated input, and the resulting error-distance relation and regional adaptation.">
</p>

**The CASPER framework** (Figure 1 of the paper). (a) Training months are chosen to span the climate before any
simulation is run, and the network returns a correction that is added to the interpolated reanalysis to give the
1 km column. (b) The structure-preserving loss acts during training. (c) Held-out error is flat near the training
climate and rises beyond it, about eight times faster when the network predicts the field itself; a new region
can be adapted with a short local simulation.

## Documentation

|||
|-|-|
|[Installation](docs/installation.md)|Requirements, setup, container|
|[Quick start](examples/quickstart/README.md)|A small example that runs on a CPU in about 2 minutes|
|[Theory](docs/theory.md)|Model, loss, error-distance relation, units and conventions|
|[Inputs and outputs](docs/input_output.md)|File formats, channel layout, data sources and archive|
|[Validation](docs/validation.md)|Tests, tolerances, benchmark cases|
|[Reproducibility](docs/reproducibility.md)|Which code and script produced each paper result|
|[Limitations](docs/limitations.md)|Limitations of the model and the code|
|[Troubleshooting](docs/troubleshooting.md)|Common errors|
|[Developer guide](docs/developer_guide.md)|Workflow, design decisions, fragile parts, starter tasks|
|[Handover](docs/handover.md)|Notes for the next maintainer|
|[Contributing](CONTRIBUTING.md)|Issues, branches, review, style|

## Setup

|||
|-|-|
|Input|NARR reanalysis, 32 km: U, V, T, RH, P on 10 pressure levels + PSFC, plus static terrain height (HGT_M) and land use (LU_INDEX), 53 channels|
|Target|WRF simulation, 1 km, Montréal d03 domain (363 × 390): T, U, V, RH on 10 levels (970–105 hPa) + T2, TSK, 42 channels|
|Model|U-Net, base 256 channels, multipliers [1,2,3,4,5,6], attention at encoder levels [2,3,4,5], ~626 M parameters|
|Loss|L1 (0.5) + Sobel gradient (2.0) + multiscale structure (0.5) + patch (0.1) + multivariate bias correction, MBC (0.1)|

### The eight training months

Selected from a 40-year NARR climatology of the domain to cover the four seasons and their extremes:

|Winter|Spring|Summer|Fall|
|-|-|-|-|
|Jan 1981|May 1984|Jul 2002|Sep 1999|
|Jan 1999|May 2005|Jul 2008|Sep 2016|

5,902 hourly samples in total.

### Example result

<p align="center">
  <img src="docs/images/spatial_maps_extreme.png" width="780" alt="Maps of potential temperature, wind and relative humidity at 970 hPa, 2 m temperature and skin temperature for the NARR input, the WRF target, CASPER trained with the L1 term alone, a conditional GAN, CorrDiff and CASPER.">
</p>

**Spatial prediction maps for the extreme test set**, averaged over its 670 warm-season hours (Figure 5 of the paper).
Columns: NARR input (32 km), WRF target (1 km), CASPER trained with the L1 term alone, conditional GAN, CorrDiff,
CASPER. Rows: potential temperature, zonal wind, meridional wind and relative humidity at 970 hPa, then 2 m temperature
and skin temperature. Each panel gives the RMSE and bias against WRF. The domain covers 363 × 390 km around
Montréal–Ottawa at 1 km.

## Installation

```bash
git clone https://github.com/UMBE-LAB/CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution
cd CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # or .../whl/cpu
pip install -r requirements-dev.txt
```

Tested on Ubuntu 24.04 with Python 3.12 and PyTorch 2.5.1. Training the full model needs a 48 GB GPU
and about 64 GB of RAM for preprocessing. See [`docs/installation.md`](docs/installation.md).

## Quick start

```bash
python -m pytest -q                       # tests, about 40 seconds
bash examples/quickstart/run_example.sh   # train, score and plot a small model, about 2 minutes on a CPU
```

See [`examples/quickstart/README.md`](examples/quickstart/README.md) for the expected output.

## Repository layout

```
model.py, train.py, data_loader.py   CASPER model, training loop, cached data loading
preprocess.py, adaptive_spatial.py   met_em/wrfout -> normalized .npz samples; grid-size handling
config.yaml                          configuration used for every model in the paper
evaluate_multiple.py                 multi-model evaluation: metrics, maps, spectra, distributions
experiments/
  data_budget/   training-budget experiments and the error-distance relation   (questions 1-3)
  transfer/      regional adaptation: decoder fine-tuning, guided sample selection (question 4)
  validation/    inference on new domains/events and validation against weather stations
  paper_results/ baselines and the drivers for Table 2 and Figures 4-7
examples/quickstart/                 small example that runs on a CPU
tests/                               automatic tests
docs/                                documentation
```

See [`experiments/README.md`](experiments/README.md) for the scripts behind each figure.

## Reproducing the error-distance relation

```bash
cd experiments/data_budget
python similarity_features.py --processed <processed_root>      # climate features -> features.csv
python validate_heldout.py   --source <processed_root>          # held-out scores  -> heldout_validation.csv
python fit_error_distance.py          # straight line and plateau fits, leave-one-month-out R², slope interval
python fig_budget_vs_distance.py      # Figure 2
python fig_error_distance.py          # Figure 3
```

`validate_heldout.py` scores the data-budget models trained as described under [Training](#training).

## Data preparation

```
data/raw/
├── geo_em/geo_em.d03.nc               static fields (terrain, land use)
├── met_em_training/met_em.d03.*       3-hourly NARR forcing on the 1 km grid (WPS metgrid output)
├── wrf_output_training/wrfout_d03_*   hourly WRF output (training target)
└── met_em_test_*/, wrf_output_test_*/ test splits
```

```bash
python preprocess.py --config config.yaml --workers 12
```

Preprocessing interpolates the 3-hourly forcing to hourly, interpolates vertically to 10 levels,
normalizes with statistics computed on the training split, and writes one compressed `.npz` per
hour. The statistics are saved to `<processed>/inference_info/normalization_params.json`.

> **Normalization rule.** Each preprocessed dataset carries its own `normalization_params.json`.
> A checkpoint must be fed inputs normalized with, and its outputs denormalized with, the
> statistics of the dataset it was **trained** on. Applying a model to data preprocessed with
> other statistics needs [`experiments/transfer/norm_bridge.py`](experiments/transfer/norm_bridge.py).
> A mismatch typically shows up as a several-kelvin temperature offset.

For inference without a WRF target (new events, new regions), set `preprocessing.inference_mode: true`.

## Training

```bash
python train.py --config config.yaml
python train.py --config config.yaml --checkpoint checkpoints/latest_checkpoint.pt   # resume
```

Checkpoints go to `training.checkpoint.path` (`best_model.pt` + periodic saves), and per-epoch
losses go to `history.csv` in the same directory. Set `CASPER_MAX_CACHE_GB` to cap the in-RAM
sample cache when running several trainings on one machine.

To train on a subset of the months (the data-budget experiments):

```bash
python experiments/data_budget/make_experiment.py --source <processed_root> \
    --name b2_warm --months 200207 200807
python train.py --config experiments/data_budget/runs/b2_warm/config.yaml
```

`--own_statistics` standardizes a run with the statistics of its own months, `--absolute` trains the
network to predict the field itself, without the structural prior, and `--seed` sets the training seed.

## Evaluation

```bash
python evaluate_multiple.py \
    --unet_models checkpoints/best_model.pt \
    --rf_models rf.pkl \
    --data_path <processed_root> \
    --splits test_typical test_extreme \
    --output_dir results/
```

`--unet_models` takes several checkpoints for side-by-side comparison, and `--intr` adds an
interpolation baseline. The evaluator writes metrics (RMSE, MAE, bias, R², KS), spatial maps, power
spectra, distributions, gradient and vertical-profile figures. All models must share the
normalization of `--data_path` (see the rule above). CorrDiff comparison (`--corrdiff_reg`,
`--corrdiff_diff`) additionally needs a CorrDiff checkpoint and its dataset module and is optional.

## Applying CASPER to a new region or event

1. Download NARR for the period and run WPS (`ungrib.exe` + `metgrid.exe`) with the region's 1 km
`geo_em` file. No WRF run is needed for inference.
2. Preprocess with `inference_mode: true`.
3. Run the model and export surface fields:
`python experiments/validation/infer_casper.py --checkpoint ... --norm_json ... --samples_dir ... --geo_em ... --out run.nc`
4. Validate against Environment and Climate Change Canada stations:
`python experiments/validation/validate_stations.py --casper run.nc --start ... --end ... --cities vancouver --out_prefix out/van`
5. Optionally adapt with a small sample of the region's own WRF simulation:
`experiments/transfer/guided_select.py` → `experiments/transfer/finetune_transfer.py --select_list ...`

## Data and weights

NARR is available from the NCAR Research Data Archive (ds608.0). Station observations are from the
Environment and Climate Change Canada historical climate archive (MSC GeoMet API).

The WRF targets, model inputs, trained eight-month model, and the transfer windows with their fine-tuned
models are archived on Zenodo, DOI [10.5281/zenodo.23392026](https://doi.org/10.5281/zenodo.23392026). See [`docs/input_output.md`](docs/input_output.md).

## Citation

```bibtex
@misc{marey2026less,
  title         = {Less is more: error-distance scaling relation for data-efficient
                   kilometer-scale downscaling of extreme heat},
  author        = {Marey, Ahmed and Lu, Henry and Gaur, Abhishek and Goubran, Sherif and
                   Aloui, Malek and Potsis, Theodore and Rolnick, David and
                   Hernandez-Garcia, Alex and Wang, Liangzhu Leon},
  year          = {2026},
  eprint        = {2609.40140},
  archivePrefix = {arXiv},
  primaryClass  = {physics.ao-ph},
  doi           = {10.48550/arXiv.2609.40140}
}
```

Contributors are listed in [AUTHORS.md](AUTHORS.md), and changes in [CHANGELOG.md](CHANGELOG.md).

## License

This software is available only for noncommercial academic research
and teaching by eligible academic users.

Commercial use, paid consulting, commercial product development,
and research performed for commercial sponsors are prohibited
under this license.

See [LICENSE](LICENSE) for the complete terms.

## Contact

Liangzhu Leon Wang, Concordia University: leon.wang@concordia.ca

