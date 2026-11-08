#!/usr/bin/env python3
"""
Score the quick-start model on the four held-out hours and write output/metrics.json.

Compares the 2 m temperature (T2) from the network with WRF, and with the coarse-model 2 m temperature
interpolated to the 1 km grid (input channel 20), both in kelvin.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from model import create_adaptive_model  # noqa: E402

INPUT_T_LEVEL0, OUTPUT_T2 = 20, 40


def main():
    output_dir = HERE / "output"
    norm = json.loads((HERE / "input/inference_info/normalization_params.json").read_text())["normalization_params"]
    checkpoint = torch.load(output_dir / "checkpoints/best_model.pt", map_location="cpu", weights_only=False)
    samples = sorted((HERE / "input/test_typical_preprocessed").glob("sample_*.npz"))
    model = create_adaptive_model(checkpoint["config"], samples[0])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    t2 = norm["output"]["T2"]
    t_in = norm["input"]["T"]
    predictions, truths, baselines = [], [], []
    for path in samples:
        with np.load(path) as sample:
            x = torch.from_numpy(sample["input"].astype(np.float32))[None]
            y = sample["output"].astype(np.float32)
        with torch.no_grad():
            predictions.append(model(x)[0, OUTPUT_T2].numpy() * t2["std"] + t2["mean"])
        truths.append(y[OUTPUT_T2] * t2["std"] + t2["mean"])
        baselines.append(x[0, INPUT_T_LEVEL0].numpy() * t_in["std"] + t_in["mean"])
    predictions, truths, baselines = map(np.stack, (predictions, truths, baselines))

    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    history = np.genfromtxt(output_dir / "checkpoints/history.csv", delimiter=",", names=True)
    metrics = {
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "n_test_hours": len(samples),
        "epochs_run": int(history["epoch"].max()),
        "train_loss_first_epoch": float(history["train_loss"][0]),
        "train_loss_last_epoch": float(history["train_loss"][-1]),
        "best_val_loss": float(checkpoint["best_val_loss"]),
        "t2_rmse_model_K": rmse(predictions, truths),
        "t2_bias_model_K": float(np.mean(predictions - truths)),
        "t2_rmse_interpolated_input_K": rmse(baselines, truths),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(output_dir / "fields_t2.npz", prediction=predictions, truth=truths, interpolated=baselines)
    for key, value in metrics.items():
        print(f"{key:32s} {value:.4f}" if isinstance(value, float) else f"{key:32s} {value}")


if __name__ == "__main__":
    main()
