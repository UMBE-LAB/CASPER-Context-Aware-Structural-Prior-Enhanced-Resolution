#!/usr/bin/env python3
"""
Build the small input dataset in examples/quickstart/input/ from the full preprocessed Montreal data.

You do NOT need to run this to use the quick-start: its output is committed. It records exactly how
the example data were made, and needs the preprocessed archive (see docs/input_output.md).

The example is a 64 x 64 km crop of the 1 km Montreal domain. Fourteen hours from seven training
months form the training split; four hours of a month the example never trains on (July 2008) form
the test split. Values are the original normalized fields stored as float16 to keep the repository
small, which changes T2 by less than 0.05 K.

Usage: python make_input.py --processed <processed_root> [--y0 160 --x0 170 --size 64]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN_MONTHS = ["198101", "198405", "199901", "199909", "200207", "200505", "201609"]
TRAIN_TIMES = ["15_000000", "15_120000"]
TEST_MONTH = "200807"
TEST_TIMES = ["15_000000", "15_060000", "15_120000", "15_180000"]


def write_sample(source, destination, y0, x0, size):
    with np.load(source) as sample:
        crop = {key: sample[key][:, y0:y0 + size, x0:x0 + size].astype(np.float16) for key in ("input", "output")}
        timestamp = sample["timestamp"]
    np.savez_compressed(destination, input=crop["input"], output=crop["output"], timestamp=timestamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", required=True, help="root holding training_preprocessed/ and inference_info/")
    parser.add_argument("--y0", type=int, default=160)
    parser.add_argument("--x0", type=int, default=170)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()

    source_root = Path(args.processed)
    output_root = HERE / "input"
    if output_root.exists():
        shutil.rmtree(output_root)
    splits = {"training": [(m, t) for m in TRAIN_MONTHS for t in TRAIN_TIMES],
              "test_typical": [(TEST_MONTH, t) for t in TEST_TIMES]}
    for split, hours in splits.items():
        split_dir = output_root / f"{split}_preprocessed"
        split_dir.mkdir(parents=True)
        for month, time in hours:
            name = f"sample_{month}{time}.npz"
            write_sample(source_root / "training_preprocessed" / name, split_dir / name, args.y0, args.x0, args.size)

    info_dir = output_root / "inference_info"
    info_dir.mkdir()
    shutil.copy(source_root / "inference_info" / "variable_config.json", info_dir)
    shutil.copy(source_root / "inference_info" / "normalization_params.json", info_dir)
    shutil.copy(source_root / "inference_info" / "rh_statistics.json", info_dir)
    with np.load(source_root / "inference_info" / "level_pressure.npz") as constants:      # humidity.py: crop the pressure-ratio map
        np.savez_compressed(info_dir / "level_pressure.npz", c3h=constants["c3h"], c4h=constants["c4h"], p_top=constants["p_top"],
                            ratio=constants["ratio"][args.y0:args.y0 + args.size, args.x0:args.x0 + args.size])
    (output_root / "CROP.json").write_text(json.dumps(
        {"source": "Montreal d03, 1 km; crop of the 363 x 390 grid", "y0": args.y0, "x0": args.x0, "size": args.size}, indent=2) + "\n")


if __name__ == "__main__":
    main()
