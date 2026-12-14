"""The example data, a fixed reference for the network, and the training script end to end."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from data_loader import OptimizedWRFDataset
from model import WRFUNet

REFERENCE = Path(__file__).parent / "reference" / "forward_reference.json"


def test_example_data_have_the_documented_layout(example_dir):
    train = sorted((example_dir / "input/training_preprocessed").glob("sample_*.npz"))
    test = sorted((example_dir / "input/test_typical_preprocessed").glob("sample_*.npz"))
    assert (len(train), len(test)) == (14, 4)
    with np.load(train[0]) as sample:
        assert sample["input"].shape == (53, 64, 64) and sample["output"].shape == (42, 64, 64)


def test_interpolated_baseline_matches_the_reference_value(example_dir):
    """Depends only on the stored data, so it should reproduce on any machine."""
    norm = json.loads((example_dir / "input/inference_info/normalization_params.json").read_text())["normalization_params"]
    errors = []
    for path in sorted((example_dir / "input/test_typical_preprocessed").glob("sample_*.npz")):
        with np.load(path) as sample:
            baseline = sample["input"][20].astype(np.float32) * norm["input"]["T"]["std"] + norm["input"]["T"]["mean"]
            truth = sample["output"][40].astype(np.float32) * norm["output"]["T2"]["std"] + norm["output"]["T2"]["mean"]
        errors.append((baseline - truth) ** 2)
    expected = json.loads((example_dir / "expected_output/metrics.json").read_text())["t2_rmse_interpolated_input_K"]
    assert float(np.sqrt(np.mean(errors))) == pytest.approx(expected, abs=1e-3)


def network_summary(config, example_dir):
    torch.manual_seed(0)
    model = WRFUNet(config).eval()
    with np.load(next(iter(sorted((example_dir / "input/test_typical_preprocessed").glob("sample_*.npz"))))) as sample:
        x = torch.from_numpy(sample["input"].astype(np.float32))[None]
    with torch.no_grad():
        output = model(x)
    return {"mean": output.mean().item(), "std": output.std().item(), "channel_40_mean": output[:, 40].mean().item()}


def test_network_output_matches_the_stored_reference(tiny_config, example_dir):
    """Regression check for architecture and initialization: same seed, same input, same output statistics."""
    reference = json.loads(REFERENCE.read_text())
    tiny_config["model"]["residual_skip"] = False      # the reference is the output of the network without the prior
    for key, value in network_summary(tiny_config, example_dir).items():
        assert value == pytest.approx(reference[key], abs=1e-3), key


@pytest.mark.integration
def test_training_script_runs_end_to_end(tiny_config, example_dir, repo_root, tmp_path):
    tiny_config["training"]["num_epochs"] = 2
    tiny_config["training"]["checkpoint"]["path"] = str(tmp_path / "checkpoints")
    tiny_config["data"]["paths"]["processed"] = str(example_dir / "input")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(tiny_config))
    result = subprocess.run([sys.executable, "train.py", "--config", str(config_path)], cwd=repo_root,
                            env={**os.environ, "OMP_NUM_THREADS": "2"}, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    history = (tmp_path / "checkpoints/history.csv").read_text().splitlines()
    assert len(history) == 3
    checkpoint = torch.load(tmp_path / "checkpoints/best_model.pt", map_location="cpu", weights_only=False)
    assert {"model_state_dict", "epoch", "best_val_loss", "config"} <= set(checkpoint)


def run_training(config, repo_root, config_path, *extra):
    config_path.write_text(yaml.safe_dump(config))
    result = subprocess.run([sys.executable, "train.py", "--config", str(config_path), *extra], cwd=repo_root,
                            env={**os.environ, "OMP_NUM_THREADS": "2"}, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.integration
def test_resumed_training_continues_to_the_requested_epoch(tiny_config, example_dir, repo_root, tmp_path):
    checkpoints = tmp_path / "checkpoints"
    tiny_config["training"]["checkpoint"]["path"] = str(checkpoints)
    tiny_config["data"]["paths"]["processed"] = str(example_dir / "input")
    tiny_config["training"]["num_epochs"] = 2
    run_training(tiny_config, repo_root, tmp_path / "first.yaml")
    tiny_config["training"]["num_epochs"] = 4
    run_training(tiny_config, repo_root, tmp_path / "second.yaml", "--checkpoint", str(checkpoints / "latest_checkpoint.pt"))
    epochs = [int(line.split(",")[0]) for line in (checkpoints / "history.csv").read_text().splitlines()[1:]]
    assert epochs == [1, 2, 3, 4]


def test_unreadable_sample_stops_with_the_file_name(tiny_config, example_dir, tmp_path):
    split = tmp_path / "training_preprocessed"
    split.mkdir()
    good = sorted((example_dir / "input/training_preprocessed").glob("sample_*.npz"))[0]
    (split / good.name).write_bytes(good.read_bytes())
    bad = split / "sample_29990101_000000.npz"
    bad.write_bytes(b"not a valid file")
    dataset = OptimizedWRFDataset(tmp_path, tiny_config, split="training")
    try:
        with pytest.raises(RuntimeError, match=bad.name):
            dataset._load_sample_from_disk(dataset.data_files.index(bad))
    finally:
        dataset.cleanup()
