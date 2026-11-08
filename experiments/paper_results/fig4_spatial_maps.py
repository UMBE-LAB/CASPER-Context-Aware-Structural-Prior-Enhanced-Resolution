"""
Figure 6 (refresh) — spatial prediction maps, temporal mean over the typical test split, with a GAN column.
Columns: NARR input | WRF target | U-Net L1 | GAN | CASPER. Rows: the six predicted variables
(temperature, zonal & meridional wind, relative humidity at 970 hPa, plus 2 m and skin temperature).
All models run through the identical NormBridge in physical units; the eight-month matched-budget
U-Net L1 (unet_l1_b8) is used, consistent with Table 1.

Writes figures/06_spatial_maps_gan.png .

  python fig06_maps_gan.py [--stride 1] [--split test_typical]
"""
import argparse, glob, pickle, sys, time
import os
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import fig_style; fig_style.apply()
except Exception:
    pass

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
from model import create_adaptive_model
from norm_bridge import NormBridge
from train_gan import UNetG
from corrdiff_dataset import pad_tensor, crop_tensor
import spatial_panels as sp   # shared colormaps / per-row colorbar / metric box (coherent with Fig 8)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM10 = str(REPO / "processed_data_10_norm")
COLS = ["NARR input (32 km)", "WRF target (1 km)", "U-Net L1 (1 km)", "GAN (1 km)", "CASPER (1 km)"]
# (row label, output channel, input channel proxy, cmap, unit, to_celsius)
ROWS = [
    ("Temperature, 970 hPa", 0, 20, "RdYlBu_r", "°C", True),
    ("Zonal wind U, 970 hPa", 10, 0, "PuOr_r", "m s$^{-1}$", False),
    ("Meridional wind V, 970 hPa", 20, 10, "PuOr_r", "m s$^{-1}$", False),
    ("Relative humidity, 970 hPa", 30, 30, "BrBG", "%", False),
    ("2 m temperature", 40, 20, "RdYlBu_r", "°C", True),
    ("Skin temperature", 41, 20, "RdYlBu_r", "°C", True),
]


def files_of(split, stride):
    fs = sorted(f for f in glob.glob(f"{NORM10}/{split}_preprocessed/sample_*.npz") if "/._" not in f)
    return fs[::stride]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--split", default="test_typical")
    ap.add_argument("--replot", action="store_true", help="re-render from cached fields (no GPU)")
    args = ap.parse_args()
    SUF = "" if args.split == "test_typical" else "_" + args.split.replace("test_", "")
    CACHE = REPO / f"figures/06_maps_cache{SUF}.pkl"
    t0 = time.time()

    if args.replot and CACHE.exists():
        d = pickle.load(open(CACHE, "rb")); mean, metrics, n = d["mean"], d["metrics"], d["n"]
        print(f"loaded cached fields (n={n})", flush=True)
        plot(mean, metrics, n, t0, args.split, SUF); return

    br = NormBridge(DEV)
    ckC = torch.load(str(REPO / "experiments/databudget/b8_all/checkpoints/best_model.pt"), map_location="cpu", weights_only=False)
    casper = create_adaptive_model(ckC["config"], None).to(DEV); casper.load_state_dict(ckC["model_state_dict"], strict=False); casper.eval()
    import os
    L1_CKPT = os.environ.get("L1_CKPT", str(REPO / "experiments/databudget/unet_l1_nostatic_b8/checkpoints/best_model.pt"))
    ckU = torch.load(L1_CKPT, map_location="cpu", weights_only=False)
    unet = create_adaptive_model(ckU["config"], None).to(DEV); unet.load_state_dict(ckU["model_state_dict"], strict=False); unet.eval()
    cg = torch.load(str(REPO / "gan_comparison/gan_run/gan_ep100.pt"), map_location="cpu")
    gan = UNetG(cin=53, cout=42, base=104).to(DEV); gan.load_state_dict(cg["G"]); gan.eval()
    im10 = br.im10[0, :, 0, 0].cpu().numpy(); is10 = br.is10[0, :, 0, 0].cpu().numpy()

    files = files_of(args.split, args.stride)
    # accumulators: [row][col] -> summed 2D field ; and per-sample RMSE/bias of each model vs WRF
    acc = [[None] * 5 for _ in ROWS]
    err = [[dict(sq=0.0, b=0.0, n=0) for _ in range(5)] for _ in ROWS]
    t0 = time.time()
    for i, f in enumerate(files):
        z = np.load(f)
        x10 = torch.from_numpy(z["input"][None].astype(np.float32)).to(DEV)
        y10 = torch.from_numpy(z["output"][None].astype(np.float32)).to(DEV)
        xsw = br.input_10_to_sw(x10)
        truth = br.output_10_to_raw(y10)[0].cpu().numpy()
        raw_in = z["input"].astype(np.float32) * is10[:, None, None] + im10[:, None, None]
        with torch.no_grad():
            cas = br.output_sw_to_raw(casper(xsw))[0].cpu().numpy()
            unl = br.output_sw_to_raw(unet(xsw[:, :51]))[0].cpu().numpy()   # no-static L1: 51 dyn channels
            gnp = br.output_sw_to_raw(crop_tensor(gan(pad_tensor(xsw[0])[None])[0])[None])[0].cpu().numpy()
        for r, (_, oc, ic, _, _, cels) in enumerate(ROWS):
            fields = [raw_in[ic], truth[oc], unl[oc], gnp[oc], cas[oc]]
            if cels:
                fields = [ff - 273.15 for ff in fields]
            for c in range(5):
                acc[r][c] = fields[c].copy() if acc[r][c] is None else acc[r][c] + fields[c]
            for c in (2, 3, 4):                       # model columns vs WRF truth (col 1) — per-sample
                e = fields[c] - fields[1]
                err[r][c]["sq"] += float((e ** 2).sum()); err[r][c]["b"] += float(e.sum()); err[r][c]["n"] += e.size
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)}  ({(time.time()-t0)/(i+1):.2f}s/samp)", flush=True)
    n = len(files)
    mean = [[acc[r][c] / n for c in range(5)] for r in range(len(ROWS))]
    metrics = [[None] * 5 for _ in ROWS]
    for r in range(len(ROWS)):
        for c in (2, 3, 4):
            e = err[r][c]; metrics[r][c] = (np.sqrt(e["sq"] / e["n"]), e["b"] / e["n"])

    pickle.dump({"mean": mean, "metrics": metrics, "n": n}, open(CACHE, "wb"))
    plot(mean, metrics, n, t0, args.split, SUF)


def plot(mean, metrics, n, t0, split="test_typical", suf=""):
    fig, axes = plt.subplots(len(ROWS), 5, figsize=(15.5, 2.95 * len(ROWS)))
    ims = []
    for r, (label, oc, ic, cmap, unit, cels) in enumerate(ROWS):
        stack = np.stack([mean[r][1], mean[r][2], mean[r][3], mean[r][4]])   # scale from WRF+models
        vmin, vmax = np.percentile(stack, [1, 99])
        for c in range(5):
            ax = axes[r][c]
            im = ax.imshow(mean[r][c], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(COLS[c], fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold")
            if c in (2, 3, 4) and metrics[r][c] is not None:   # RMSE / bias vs WRF for each model
                sp.metric_box(ax, *metrics[r][c])
        ims.append((im, unit))
    fig.suptitle(f"Spatial prediction maps, temporal mean over the {split.replace('test_', '')} test set (n={n})",
                 fontsize=14, fontweight="bold", y=0.997)
    # fix subplot positions FIRST, leaving a right margin for the dedicated per-row colorbars
    fig.subplots_adjust(top=0.955, bottom=0.02, left=0.055, right=0.90, hspace=0.11, wspace=0.04)
    for r in range(len(ROWS)):
        sp.row_colorbar(fig, axes[r][4], ims[r][0], ims[r][1])
    out = REPO / f"figures/06_spatial_maps_gan{suf}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"wrote {out}  ({(time.time()-t0)/60:.1f} min, n={n})")


if __name__ == "__main__":
    main()
