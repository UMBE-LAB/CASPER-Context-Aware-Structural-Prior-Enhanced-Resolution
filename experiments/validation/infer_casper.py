"""
Run CASPER on preprocessed samples and write the surface fields to NetCDF.

Loads a checkpoint, runs inference over the matching sample_*.npz files, denormalizes the surface
fields (T2, TSK) and the lowest-level winds (U/V at 970 hPa), attaches the domain lat/lon from the
domain's geo_em file, and saves one NetCDF for validation against stations (validate_stations.py).
No WRF run is needed: the samples come from preprocess.py with `inference_mode: true`.

IMPORTANT: denormalize with the normalization_params.json of the dataset the CHECKPOINT was trained
on (and feed inputs normalized with those statistics; see ../transfer/norm_bridge.py otherwise).
A mismatch shows up as a temperature offset of several kelvin.

Output channel layout (42): T[0:10], U[10:20], V[20:30], RH[30:40], T2=40, TSK=41.

Usage:
  python infer_casper.py --checkpoint b8_all.pt --norm_json processed_data_sw/inference_info/normalization_params.json \
      --samples_dir events/montreal_jul2010/proc/event_preprocessed --geo_em geo_em.d03.nc \
      --out outputs/casper_montreal_jul2010.nc
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import xarray as xr
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]


def load_model(checkpoint):
    sys.path.insert(0, str(REPO))
    from model import create_adaptive_model
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or yaml.safe_load(open(REPO / "config.yaml"))
    model = create_adaptive_model(cfg, None)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(dev), dev


def denorm(arr, stats):
    return arr * stats["std"] + stats["mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples_dir", required=True)
    ap.add_argument("--pattern", default="sample_*.npz")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--norm_json", required=True,
                    help="normalization_params.json matching the CHECKPOINT's training normalization")
    ap.add_argument("--geo_em", required=True,
                    help="the domain's geo_em file, for lat/lon (XLAT_M/XLONG_M)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    norm = json.load(open(args.norm_json))["normalization_params"]["output"]
    g = xr.open_dataset(args.geo_em)
    lat = g["XLAT_M"].values.squeeze()       # (ny,nx) domain lat/lon
    lon = g["XLONG_M"].values.squeeze()

    files = sorted(f for f in glob.glob(os.path.join(args.samples_dir, args.pattern))
                   if "/._" not in f and os.path.basename(f).startswith("sample_"))
    if not files:
        raise SystemExit(f"No samples match {args.pattern} in {args.samples_dir}")
    print(f"{len(files)} samples")

    model, dev = load_model(args.checkpoint)
    times, T2, TSK, U10, V10 = [], [], [], [], []
    skipped = 0
    with torch.no_grad():
        for i, f in enumerate(files):
            try:
                z = np.load(f, allow_pickle=True)
                inp = z["input"]
            except Exception:
                skipped += 1
                continue  # unreadable / truncated sample
            x = torch.from_numpy(inp[None].astype(np.float32)).to(dev)
            y = model(x).cpu().numpy()[0]  # (42,ny,nx) normalized
            ts = str(z["timestamp"]) if "timestamp" in z else os.path.basename(f)[7:22]
            times.append(np.datetime64(f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}T{ts[9:11]}:00"))
            T2.append(denorm(y[40], norm["T2"]))
            TSK.append(denorm(y[41], norm["TSK"]))
            U10.append(denorm(y[10], norm["U"]))   # 970 hPa (lowest level)
            V10.append(denorm(y[20], norm["V"]))
            if (i + 1) % 24 == 0:
                print(f"  {i+1}/{len(files)}")

    ds = xr.Dataset(
        {"T2": (("time", "y", "x"), np.array(T2, np.float32)),
         "TSK": (("time", "y", "x"), np.array(TSK, np.float32)),
         "U970": (("time", "y", "x"), np.array(U10, np.float32)),
         "V970": (("time", "y", "x"), np.array(V10, np.float32))},
        coords={"time": np.array(times), "lat": (("y", "x"), lat), "lon": (("y", "x"), lon)},
        attrs={"source": f"CASPER {Path(args.checkpoint).name}", "units": "K (T2,TSK), m/s (U970,V970)"},
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(args.out)
    print(f"wrote {args.out}  ({len(times)} samples, {skipped} unreadable skipped)  "
          f"T2 range {np.nanmin(T2):.1f}..{np.nanmax(T2):.1f} K")


if __name__ == "__main__":
    main()
