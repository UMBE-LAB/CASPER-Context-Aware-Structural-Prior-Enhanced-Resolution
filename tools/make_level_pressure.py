#!/usr/bin/env python3
"""Write the two files that humidity.py reads for a domain:

    <processed>/inference_info/level_pressure.npz   c3h, c4h, p_top of the WRF hybrid coordinate and a map of the ratio
                                                    between the simulated and the input surface pressure
    <processed>/inference_info/rh_statistics.json   mean and standard deviation of the relative humidity at air temperature

The ratio map is the mean, over the chosen WRF output files, of PSFC of the simulation divided by the surface pressure of
the processed input of the same hour. One month of output is enough: the ratio reflects the difference between the
terrain of the two grids.

Usage:
    python tools/make_level_pressure.py --processed <processed_root> --wrfout "data/raw/wrf_output_training/wrfout_d03_1981-01-*"
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import humidity  # noqa: E402


def sample_of(wrfout, processed):
    """Processed training sample of the hour of a wrfout_<domain>_YYYY-MM-DD_HH_00_00 file."""
    stamp = Path(wrfout).name.split("_", 2)[2].replace(".nc", "")
    date, hour = stamp[:10].replace("-", ""), stamp[11:13]
    return processed / "training_preprocessed" / f"sample_{date}_{hour}0000.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True, help="preprocessed root with training_preprocessed/ and inference_info/")
    ap.add_argument("--wrfout", required=True, help="glob of WRF output files of the training period")
    ap.add_argument("--every", type=int, default=12, help="use every Nth file and every Nth training sample")
    args = ap.parse_args()

    processed = Path(args.processed); info = processed / "inference_info"
    norm = json.loads((info / "normalization_params.json").read_text())["normalization_params"]["input"]["PSFC"]
    files = sorted(glob.glob(args.wrfout))[::args.every]
    ratio_sum, used, coordinate = 0.0, 0, None
    for path in files:
        sample = sample_of(path, processed)
        if not sample.exists():
            continue
        with xr.open_dataset(path) as ds:
            simulated = ds["PSFC"].values[0].astype(np.float64)
            if coordinate is None:
                coordinate = (ds["C3H"].values[0].astype(np.float32), ds["C4H"].values[0].astype(np.float32), float(ds["P_TOP"].values.ravel()[0]))
        with np.load(sample) as data:
            interpolated = data["input"][humidity.PSFC_CHANNEL].astype(np.float64) * norm["std"] + norm["mean"]
        ratio_sum = ratio_sum + simulated / interpolated; used += 1
    if used == 0:
        raise SystemExit("No WRF output file has a matching processed sample.")
    np.savez_compressed(info / "level_pressure.npz", c3h=coordinate[0], c4h=coordinate[1], p_top=np.float64(coordinate[2]),
                        ratio=(ratio_sum / used).astype(np.float32))
    print(f"level_pressure.npz: ratio map from {used} hours, between {float((ratio_sum / used).min()):.3f} and {float((ratio_sum / used).max()):.3f}")

    (info / "rh_statistics.json").write_text(json.dumps({"mean": 50.0, "std": 30.0}) + "\n")      # placeholder, needed by humidity.load
    humidity._CACHE.clear()
    constants = humidity.load(info); total = squares = count = 0.0
    for sample in sorted((processed / "training_preprocessed").glob("sample_*.npz"))[::args.every]:
        with np.load(sample) as data:
            rh = humidity.relative_humidity(constants, data["input"], data["output"])
        total += rh.sum(); squares += (rh ** 2).sum(); count += rh.size
    mean = total / count; std = float(np.sqrt(squares / count - mean * mean))
    (info / "rh_statistics.json").write_text(json.dumps({"mean": float(mean), "std": std}, indent=1) + "\n")
    print(f"rh_statistics.json: mean {mean:.2f} %, standard deviation {std:.2f} %")


if __name__ == "__main__":
    main()
