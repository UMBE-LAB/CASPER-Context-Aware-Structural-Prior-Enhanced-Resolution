"""
Climatological feature space for the error-distance relation.

Every training month (and, optionally, any other target such as a heat event preprocessed in
inference mode) is placed in a (surface temperature, surface relative humidity) feature space in
physical units: one point per sample, equal to the domain mean of the model INPUT fields. The
input is used rather than the WRF target so that targets without a WRF simulation can be placed
in the same space.

  input layout (53 ch): U[0:10] V[10:20] T[20:30] RH[30:40] P[40:50] PSFC=50 LU_INDEX=51 HGT_M=52
  -> channel 20 = surface T (2 m, from the NARR forcing), channel 30 = surface RH.

Each dataset is denormalized with ITS OWN input statistics (inference_info/normalization_params.json).

Output: features.csv with columns  tag, kind, mkey, T2, RH, T2p95   (kind = 'month' or 'event').

Usage:
  python similarity_features.py --processed /data/processed_data_sw
  python similarity_features.py --processed /data/processed_data_sw \
      --target vancouver_jun2021=/data/events/vancouver_jun2021/proc
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd

MONTHS = {"198101": "Jan-1981(W)", "198405": "May-1984(Sp)", "199901": "Jan-1999(W)",
          "199909": "Sep-1999(F)", "200207": "Jul-2002(Su)", "200505": "May-2005(Sp)",
          "200807": "Jul-2008(Su)", "201609": "Sep-2016(F)"}
T_CH, RH_CH = 20, 30


def in_stats(info_json):
    d = json.load(open(info_json))["normalization_params"]["input"]
    return d["T"], d["RH"]


def features(files, info_json, tag, kind, mkey):
    tS, rS = in_stats(info_json)
    rows = []
    for f in files:
        try:
            x = np.load(f, allow_pickle=True)["input"]
        except Exception:
            continue                                    # unreadable / truncated sample
        rows.append({"tag": tag, "kind": kind, "mkey": mkey,
                     "T2": float(np.mean(x[T_CH])) * tS["std"] + tS["mean"],
                     "RH": np.clip(float(np.mean(x[RH_CH])) * rS["std"] + rS["mean"], 0, 100),
                     "T2p95": float(np.percentile(x[T_CH], 95)) * tS["std"] + tS["mean"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True,
                    help="preprocessed root holding training_preprocessed/ and inference_info/")
    ap.add_argument("--target", nargs="*", default=[],
                    help="extra targets (e.g. heat events) as name=<dir with event_preprocessed/ and inference_info/>")
    ap.add_argument("--stride", type=int, default=6, help="use every Nth hourly sample")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "features.csv"))
    args = ap.parse_args()

    root = Path(args.processed)
    info = root / "inference_info" / "normalization_params.json"
    frames = []
    for m, lab in MONTHS.items():
        files = sorted(glob.glob(str(root / "training_preprocessed" / f"sample_{m}*.npz")))[::args.stride]
        frames.append(features(files, info, lab, "month", m))
    for spec in args.target:
        name, d = spec.split("=", 1)
        files = sorted(glob.glob(os.path.join(d, "event_preprocessed", "sample_*.npz")))[::args.stride]
        frames.append(features(files, Path(d) / "inference_info" / "normalization_params.json",
                               name, "event", name))
    feat = pd.concat(frames, ignore_index=True)
    feat.to_csv(args.out, index=False)
    print(feat.groupby("mkey")[["T2", "RH"]].agg(["count", "mean"]).round(2))
    print(f"wrote {args.out}  ({len(feat)} samples)")


if __name__ == "__main__":
    main()
