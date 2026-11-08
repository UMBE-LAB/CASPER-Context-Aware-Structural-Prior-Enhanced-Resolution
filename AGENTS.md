# AGENTS.md

Instructions for AI coding assistants working in this repository.

## Project purpose

CASPER is a deterministic U-Net that downscales coarse reanalysis (NARR, 32 km) to a 1 km regional simulation (WRF).
The repository holds the model and the experiments for the paper "Less is more" (arXiv:2609.40140), which studies how
much simulation data a downscaling model needs, and which data. See `README.md` and `docs/theory.md`.

## Important commands

```bash
# Install (CPU)
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# Run tests (about 40 seconds; always on the CPU)
python -m pytest -q

# Run quick-start example (about 2 minutes; always on the CPU)
bash examples/quickstart/run_example.sh
```

There is no build step and no documentation build; the documentation is Markdown in `docs/`.

## Coding rules

- Follow `CONTRIBUTING.md`: PEP 8, 120-character lines, descriptive names, and units for physical quantities.
- Paths come from arguments, configuration files or environment variables. Never add a personal machine path.
- Never commit data, checkpoints, tokens or passwords. Keep files below 10 MB.
- GPUs on the lab machine are shared and usually busy. Do not use one unless asked: hide them with
  `CUDA_VISIBLE_DEVICES=""`. A job that takes memory on a GPU can crash someone else's training.

## Scientific rules

- Channel layout. Input (53): U 0–9, V 10–19, T 20–29, RH 30–39, P 40–49, PSFC 50, LU_INDEX 51, HGT_M 52.
  Output (42): T 0–9, U 10–19, V 20–29, RH 30–39, T2 40, TSK 41.
- The 3-D target `T` is potential temperature. Winds are grid-relative. Time is UTC. See `docs/theory.md`.
- Inputs and outputs must use the normalization statistics the checkpoint was trained with.
- Numerical tolerances are in `docs/validation.md`.
- Do not claim that CASPER outperforms other methods. Use "error–distance relation" in public text.

## Do not change without human approval

- `model.py` (architecture and losses), `preprocess.py` (targets), `config.yaml`, and the training logic in `train.py`.
- Reference values: `tests/reference/`, `examples/quickstart/expected_output/` and the tolerances.
- `experiments/paper_results/` and anything that produces a published figure or table.
- `CITATION.cff`, `LICENSE`, and the deposited data.

## Working rules

- Work on a branch and open a pull request. **Never merge into or push to `main`.**
- A person reviews all generated code and checks all generated documentation.
- Scientific logic, numerical methods, validation cases and publication results need human review.
- Do not expose private data, passwords, tokens or confidential sponsor information.
- Report failures as they are. Do not weaken a test or a tolerance to make a run pass.

## Definition of done

A change is complete only when the tests pass, the example still matches its expected output (when core code was
touched), the documentation and `CHANGELOG.md` are updated, and validation cases remain correct.
