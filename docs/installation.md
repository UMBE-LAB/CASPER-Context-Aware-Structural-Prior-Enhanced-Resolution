# Installation

## Requirements

| | |
|---|---|
| Operating system | Linux. Tested on Ubuntu 24.04. Windows and macOS are untested |
| Language | Python 3.12. The pinned packages need Python 3.11 or newer |
| Compiler | None. CASPER is pure Python |
| Quick-start and tests | CPU only: 4 cores, 2 GB RAM, about 2 GB of disk for the environment |
| Full model | GPU with 48 GB of memory (tested on NVIDIA RTX 6000 Ada, driver 580, CUDA 12.1). A training run reaches about 32 GB, so a smaller card needs a smaller batch |
| Full preprocessing | About 64 GB RAM, and about 500 GB of fast disk for the eight training months (85 MB per hourly sample) |
| MPI, OpenMP, HPC | Not used. Training ran on one workstation GPU with no scheduler and no environment modules |

WRF and WPS are needed only to create new data. They are not part of this repository.

## Install

Create an isolated environment, then install PyTorch for your hardware, then the pinned packages.

```bash
git clone https://github.com/UMBE-LAB/CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution
cd CASPER-Context-Aware-Structural-Prior-Enhanced-Resolution
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Pick one:
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # NVIDIA GPU
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu     # CPU only

pip install -r requirements-dev.txt      # requirements.txt plus pytest
```

Check the installation:

```bash
python -m pytest -q                      # about 40 seconds; "44 passed, 1 skipped"
bash examples/quickstart/run_example.sh  # about 2 minutes
```

The skipped test checks the published error-distance fit. It runs when `CASPER_HELDOUT_CSV` points to
`heldout_validation.csv` from the data archive.

## Container

The `Dockerfile` builds the CPU environment and runs the tests. It is the quickest way to check that
the repository works on a machine with nothing else installed.

```bash
docker build -t casper .
docker run --rm casper                                         # the tests
docker run --rm casper bash examples/quickstart/run_example.sh
```

The tests in the container report "42 passed, 3 skipped", because git and the archived CSV are not in the image.
The container is CPU only. For GPU training, use the environment above.

## How this was tested

The instructions were last tested on 2026-11-08 in a new virtual environment and in a new container,
each using only the files in this repository. See `CHANGELOG.md` for the version.

If something goes wrong, see [troubleshooting.md](troubleshooting.md).
