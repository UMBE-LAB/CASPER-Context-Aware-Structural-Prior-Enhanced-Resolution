"""Shared fixtures. Tests always run on the CPU, so they can never disturb a training job on a GPU."""
import copy
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "experiments" / "transfer", ROOT / "experiments" / "data_budget"):
    sys.path.insert(0, str(path))

EXAMPLE = ROOT / "examples" / "quickstart"


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


@pytest.fixture(scope="session")
def example_dir():
    return EXAMPLE


@pytest.fixture()
def tiny_config():
    """The quick-start configuration: real data flow and loss weights, 1.8 M parameters."""
    config = copy.deepcopy(yaml.safe_load((EXAMPLE / "config_quickstart.yaml").read_text()))
    config["data"]["paths"]["processed"] = str(EXAMPLE / "input")      # absolute, so tests run from any directory
    return config


@pytest.fixture(scope="session")
def paper_config():
    """config.yaml, the configuration of every model in the paper."""
    return yaml.safe_load((ROOT / "config.yaml").read_text())
