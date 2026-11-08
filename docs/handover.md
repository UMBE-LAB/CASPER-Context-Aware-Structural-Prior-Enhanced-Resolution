# Handover notes

For the next maintainer. Read this with [limitations.md](limitations.md) and
[developer_guide.md](developer_guide.md).

## First steps

1. Get access to the repository and the lab server.
2. Follow [installation.md](installation.md) and run the tests and the quick-start example.
3. Check that your result matches `examples/quickstart/expected_output/`. Record the date in `CHANGELOG.md`.
4. Reproduce the error-distance fit from the archived CSV ([reproducibility.md](reproducibility.md)).
5. Read the paper's Methods alongside [theory.md](theory.md).

## Where things are

| What | Where |
|---|---|
| Code steward and backup maintainer | Yirui Xiang |
| Code | This repository, in the UMBE-LAB organization |
| Tagged release for the paper | `v1.0.0-arxiv` |
| WRF targets, model inputs, eight-month model, transfer windows, fine-tuned models | Zenodo, DOI 10.5281/zenodo.23392026 |
| NARR | NCAR RDA ds608.0 |
| Stations | ECCC, downloaded by `experiments/validation/eccc_obs.py` |
| The 23 data-budget models, baselines, raw WRF for January 1981 | Lab server; see the completed continuity checklist in the project folder |

Only this repository is the maintained copy of the code. Older checkouts on the lab server are not maintained.

Raw WRF output is on the lab server only for January 1981. For the other months the archived 42-channel fields
are the surviving copy, so they must be kept.

## Current state

The status of the repository is **research prototype**. It is the code of one paper, and no new features are
planned beyond the journal revision. The revision is unfinished; see [limitations.md](limitations.md).

## Do not change without the supervisor's agreement

- The preprocessing of targets, and the loss. The published models depend on both.
- Reference values in `tests/reference/` and `examples/quickstart/expected_output/`.
- `config.yaml`, which is the configuration in the paper.

## Ideas for future development

1. Retrain the models with the current version of the code.
2. Learn a residual on top of the interpolated input, which should limit failures far outside the training climate.
3. Add a probabilistic model and compare its spread with the error-distance relation.
4. Train on more than one domain to separate geographic from climatological distance.
5. Add temporal context, using more than one input hour.
6. Replace the Toronto domain with a complete simulation.
