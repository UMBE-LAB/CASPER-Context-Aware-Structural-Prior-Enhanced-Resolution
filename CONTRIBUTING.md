# Contributing

CASPER is a research prototype maintained by the UMBE lab. These notes are for current and future students.

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/UMBE-LAB/CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution/issues) and
choose the bug report or feature request template. For anything that may affect published results, also tell the supervisor.

### Issue labels

`bug`, `documentation`, `validation`, `testing`, `good-first-issue`, `performance`, `refactor`, `question`,
`publication-result`, `urgent`.

Suitable first tasks are listed in the [developer guide](docs/developer_guide.md#starter-tasks-for-new-students).

## Making a change

1. Create a branch from `main`: `feature/<topic>`, `fix/<topic>`, `docs/<topic>` or `experiment/<topic>`.
2. Make the change and add or update tests and documentation.
3. Run `python -m pytest -q`. If you touched `model.py`, `train.py`, `data_loader.py`, `preprocess.py` or
   `config.yaml`, also run `bash examples/quickstart/run_example.sh`.
4. Add a line to `CHANGELOG.md` under Unreleased.
5. Open a pull request into `main` and complete its template.

## Review

Every pull request needs one review from someone other than its author. Do not push directly to `main`.

The supervisor or code steward must approve changes to any of these:

- scientific logic, numerical methods, the loss or preprocessing of targets;
- validation cases, reference values or tolerances;
- anything that produces a published figure or table.

A change that alters published numbers needs a new version tag and an entry in
[reproducibility.md](docs/reproducibility.md).

## Coding style

- Python 3.12, PEP 8 style, 120-character lines, four-space indents.
- Descriptive names. State physical units in names or comments (`t2_rmse_K`).
- Paths come from arguments, configuration files or environment variables, never from a personal machine.
- Long runs should log progress. Errors should say what to do next.
- Do not commit data, checkpoints (`*.pt`), tokens or passwords. Large files belong in the data archive.

Every change must keep `pytest` passing.

## Using AI coding assistants

Assistants may draft code, tests and documentation, following [AGENTS.md](AGENTS.md). They work on branches and do not
merge. A person reviews all of their output and is responsible for it.
