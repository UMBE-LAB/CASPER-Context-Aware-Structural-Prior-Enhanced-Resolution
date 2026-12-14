# Changelog

Notable changes to this project. Versions follow [semantic versioning](https://semver.org/).

## v1.1.0 (2026-12-14)

The code of the revised manuscript.

### Added
- Structural prior (`model.residual_skip`): the network predicts a correction to the interpolated coarse input.
- Relative humidity at air temperature as the humidity target (`humidity.py`, `data.rh_at_air_temperature`), with
  `level_pressure.npz` and `rh_statistics.json` in `inference_info/`.
- Standardization with a configuration's own statistics (`experiments/data_budget/own_statistics.py`,
  `make_experiment.py --own_statistics`), and `make_experiment.py --absolute` and `--seed`.
- Plateau form of the error-distance relation in `fit_error_distance.py`.
- Tests for the prior, the humidity derivation, the own-statistics maps and the plateau fit.

### Changed
- `config.yaml` and the quick-start use the structural prior and the relative humidity at air temperature. The
  quick-start reference output was regenerated.
- README and documentation give the results of the revised manuscript. The data archive is cited by the DOI of all
  its versions; version 2 holds the model and the tables of the revised manuscript.

## Unreleased (before v1.1.0)

### Added
- Quick-start example with real data, running on a CPU in about 2 minutes (`examples/quickstart/`).
- Automatic tests (`tests/`, 45 tests) and continuous integration.
- Documentation in `docs/`: installation, theory, inputs and outputs, validation, reproducibility, limitations,
  developer guide, troubleshooting and handover.
- `AGENTS.md`, `AUTHORS.md`, `CONTRIBUTING.md`, this changelog, issue and pull request templates, and a `Dockerfile`.
- Baselines and the drivers for Table 2 and Figures 4–7 (`experiments/paper_results/`).
- Optional `training.seed`, which has no effect on existing configurations.
- Framework and spatial result figures in the README.

### Changed
- `requirements.txt` now pins the exact tested versions. `torchvision`, which nothing imports, was removed.

### Tested
- 2026-11-08: installation, tests and quick-start in a new virtual environment and a new container.

## v1.0.0-arxiv (2026-10-14)

The code corresponding to arXiv:2609.40140. Added the evaluation, the error-distance experiments, regional transfer
and station validation, and rewrote the README to match the paper.

## Before v1.0.0-arxiv

Initial source code release (2026-01-12), and updates to the attention path and SSIM loss (January and February 2026).
