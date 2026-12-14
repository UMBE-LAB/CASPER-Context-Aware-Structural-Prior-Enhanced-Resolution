"""
Held-out-month validation of the data-budget models.

For every trained data-budget model, evaluate on the months it did NOT train on (same Montreal
d03 domain). Each held-out month's npz `output` is the WRF truth, so the prediction is scored
against it on the identical grid.

All models share the all-season normalization of the source set, so T2 is denormalized with
<source>/inference_info and every error is directly cross-comparable.

Output: one row per (model, held-out month), appended to heldout_validation.csv
    model, n_train_months, train_months, n_train_samples, epoch,
    eval_month, n_eval_samples,
    rmse_T2_K, mae_T2_K, bias_T2_K,     # 2 m air-temperature error
    rmse_all_norm,                       # full 42-channel normalized RMSE
    d_center_std, d_edge_mean            # distance of the eval month to THIS model's training cloud
                                         # (similarity_metrics.py; d_center_std is the paper's d)

Usage:
  python validate_heldout.py --source /data/processed_data_sw              # all models under runs/
  python validate_heldout.py --source /data/processed_data_sw --models b1_su b4_warm --stride 3
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
import humidity  # noqa: E402
ALL_MONTHS = ["198101", "198405", "199901", "199909", "200207", "200505", "200807", "201609"]
T2_CH = 40                                                      # output channel: 2 m air temperature


def train_months(run):
    """Months a model actually trained on, read from its symlinked samples."""
    return sorted({os.path.basename(f)[7:13] for f in glob.glob(str(run / "training_preprocessed" / "sample_*.npz"))})


def n_train_samples(run):
    return len(glob.glob(str(run / "training_preprocessed" / "sample_*.npz")))


def load_model(run, device):
    sys.path.insert(0, str(REPO))
    from model import create_adaptive_model
    # load to CPU first: the checkpoint also holds optimizer/scheduler state
    ck = torch.load(str(run / "checkpoints" / "best_model.pt"), map_location="cpu", weights_only=False)
    config = ck["config"]
    net = create_adaptive_model(config, None)
    net.load_state_dict(ck["model_state_dict"], strict=False)
    ep = int(ck.get("epoch", -1)) + 1
    del ck
    net = net.to(device).eval()
    if config["data"].get("norm_override"):          # trained with its own statistics: score it in the shared standardization
        from own_statistics import Rescaled
        net = Rescaled(net, json.load(open(config["data"]["norm_override"])), device)
    return net, ep, bool(config["data"].get("rh_at_air_temperature", False))


def eval_month(net, device, src_tp, month, stat, stride, batch=4, rh_constants=None):
    """Score one held-out month. Returns (n, rmse_T2_K, mae_T2_K, bias_T2_K, rmse_all_norm).
    With rh_constants, the humidity target is the relative humidity at air temperature (humidity.py)."""
    files = sorted(glob.glob(str(src_tp / f"sample_{month}*.npz")))[::stride]
    mean, std = stat["mean"], stat["std"]
    se_t2 = ae_t2 = bias_t2 = 0.0; n_px = 0
    se_all = 0.0; n_all = 0; n = 0
    xb, yb = [], []

    def flush(xb, yb):
        nonlocal se_t2, ae_t2, bias_t2, n_px, se_all, n_all, n
        x = torch.from_numpy(np.stack(xb).astype(np.float32)).to(device)
        with torch.no_grad():
            pred = net(x).cpu().numpy()                         # (B,42,H,W) normalized
        truth = np.stack(yb).astype(np.float32)
        diff = (pred[:, T2_CH] - truth[:, T2_CH]) * std         # T2 error in K
        se_t2 += float(np.sum(diff**2)); ae_t2 += float(np.sum(np.abs(diff)))
        bias_t2 += float(np.sum(diff)); n_px += diff.size
        dall = pred - truth
        se_all += float(np.sum(dall**2)); n_all += dall.size
        n += len(xb)

    for f in files:
        try:
            z = np.load(f, allow_pickle=True)
            inp, out = z["input"], z["output"]
        except Exception:
            continue                                            # unreadable / truncated sample
        if rh_constants is not None:
            out = humidity.derive_target(rh_constants, inp, out)
        xb.append(inp); yb.append(out)
        if len(xb) == batch:
            flush(xb, yb); xb, yb = [], []
    if xb:
        flush(xb, yb)
    if n_px == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan")
    return n, (se_t2 / n_px) ** 0.5, ae_t2 / n_px, bias_t2 / n_px, (se_all / n_all) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="preprocessed root with all 8 months (training_preprocessed/ + inference_info/)")
    ap.add_argument("--runs", default=str(HERE / "runs"), help="directory of make_experiment.py runs")
    ap.add_argument("--models", nargs="+", default=None,
                    help="runs to validate (default: all with a finished checkpoints/best_model.pt)")
    ap.add_argument("--stride", type=int, default=3, help="evaluate every Nth hourly sample")
    ap.add_argument("--out", default=str(HERE / "heldout_validation.csv"))
    ap.add_argument("--skip_done", action="store_true", help="skip models already present in --out")
    args = ap.parse_args()

    os.environ.setdefault("CASPER_EXPERIMENTS", args.runs)
    import similarity_metrics as SM

    src = Path(args.source)
    runs = Path(args.runs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stat = json.load(open(src / "inference_info" / "normalization_params.json"))["normalization_params"]["output"]["T2"]

    models = args.models or sorted(p.parent.parent.name for p in runs.glob("*/checkpoints/best_model.pt"))
    if args.skip_done and Path(args.out).exists():
        import pandas as pd
        done = set(pd.read_csv(args.out)["model"].unique())
        models = [m for m in models if m not in done]
    print(f"device={device}  stride={args.stride}  models={models}", flush=True)

    header = ("model,n_train_months,train_months,n_train_samples,epoch,eval_month,n_eval_samples,"
              "rmse_T2_K,mae_T2_K,bias_T2_K,rmse_all_norm,d_center_std,d_edge_mean\n")
    write_header = not Path(args.out).exists()
    fh = open(args.out, "a")
    if write_header:
        fh.write(header)

    for mdl in models:
        run = runs / mdl
        tm = train_months(run); held = [m for m in ALL_MONTHS if m not in tm]
        if not held:
            print(f"{mdl}: trained on all months, no held-out month", flush=True); continue
        net, ep, derived_rh = load_model(run, device)
        rh_constants = humidity.load(src / "inference_info") if derived_rh else None
        ntr = n_train_samples(run)
        print(f"\n=== {mdl} | train {tm} ({ntr} samples, epoch {ep}) | held-out {held} ===", flush=True)
        for em in held:
            n, rmse, mae, bias, rall = eval_month(net, device, src / "training_preprocessed", em, stat, args.stride,
                                                  rh_constants=rh_constants)
            m = SM.all_metrics(tm, em)
            fh.write(f"{mdl},{len(tm)},{'|'.join(tm)},{ntr},{ep},{em},{n},"
                     f"{rmse:.4f},{mae:.4f},{bias:.4f},{rall:.5f},{m['center']:.4f},{m['edge_mean']:.4f}\n")
            fh.flush()
            print(f"  {em}: n={n:4d}  T2 RMSE={rmse:5.2f}K MAE={mae:5.2f}K bias={bias:+5.2f}K"
                  f"  d={m['center']:.2f}", flush=True)
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
    fh.close()
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
