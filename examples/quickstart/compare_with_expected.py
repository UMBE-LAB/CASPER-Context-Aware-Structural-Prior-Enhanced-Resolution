#!/usr/bin/env python3
"""
Compare output/metrics.json with expected_output/metrics.json. Exit code 1 if any value is out of tolerance.

Tolerances are wider than the run-to-run spread on one machine because floating-point results differ
between CPUs and thread counts. See docs/validation.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOLERANCES = {
    "n_parameters": 0,
    "n_test_hours": 0,
    "epochs_run": 0,
    "train_loss_first_epoch": 0.05,
    "train_loss_last_epoch": 0.05,
    "best_val_loss": 0.08,
    "t2_rmse_model_K": 0.75,
    "t2_bias_model_K": 1.0,
    "t2_rmse_interpolated_input_K": 0.01,
}


def main():
    result = json.loads((HERE / "output/metrics.json").read_text())
    expected = json.loads((HERE / "expected_output/metrics.json").read_text())
    failed = False
    for key, tolerance in TOLERANCES.items():
        difference = abs(result[key] - expected[key])
        status = "ok" if difference <= tolerance else "OUT OF TOLERANCE"
        failed |= difference > tolerance
        print(f"{key:32s} got {result[key]:>12.4f}  expected {expected[key]:>12.4f}  tolerance {tolerance:<6g} {status}")
    if failed:
        print("\nThe example ran, but its result differs from the reference. See docs/troubleshooting.md.")
        return 1
    print("\nQuick-start result matches the reference within tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
