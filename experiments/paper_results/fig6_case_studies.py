"""
Case studies (reviewer R1.6): every other spatial figure in the paper shows a temporal mean, which can
hide errors that cancel across time. This pairs, for a typical event and for an extreme event, one
individual hour with the mean over the whole multi-day event, end to end -- NARR input, WRF target,
CASPER prediction and the error field. Showing the two together demonstrates that the single-hour skill
is not an artifact of averaging and that the event-mean skill is not carried by a few lucky hours.

The test sets are stored under the 10_norm statistics while b8_all was trained under sw, so inference
runs through NormBridge: un-normalize with the data's statistics, re-normalize with the model's, predict,
then convert back to physical units. Feeding 10_norm data straight into an sw-trained model produces
plausible-looking but wrong fields.

Writes figures/06_case_studies.png .
"""
import datetime as dt
import glob, json, re, sys
import os
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import fig_style; fig_style.apply()
except Exception:
    pass
from matplotlib.gridspec import GridSpec

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
from model import create_adaptive_model
from norm_bridge import NormBridge

CKPT = REPO / "experiments/databudget/b8_all/checkpoints/best_model.pt"
FIG = REPO / "figures"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_IN, T2_OUT = 20, 40                      # input surface T channel; output T2 channel
NPAR = json.load(open(REPO / "processed_data_10_norm/inference_info/normalization_params.json"))
TS = NPAR["normalization_params"]["input"]["T"]


def files_of(split):
    return sorted(f for f in glob.glob(str(REPO / f"processed_data_10_norm/{split}/sample_*.npz"))
                  if "/._" not in f)


def pick_hour(split, mode):
    """One sample: the hottest hour ('hot') or the climatologically median hour ('mid')."""
    means = []
    for f in files_of(split)[::3]:
        x = np.load(f)["input"][T_IN]
        means.append((float(np.mean(x)) * TS["std"] + TS["mean"], f))
    means.sort()
    return means[-1][1] if mode == "hot" else means[len(means) // 2][1]


def event_window(split, day, span=4):
    """Files within +/- `span` days of the case-study day -- the contiguous multi-day event it belongs
    to, rather than the whole (non-contiguous, multi-year) test split."""
    d0 = dt.datetime.strptime(day, "%Y%m%d")
    keep = []
    for f in files_of(split):
        d = re.search(r"sample_(\d{8})", f).group(1)
        if abs((dt.datetime.strptime(d, "%Y%m%d") - d0).days) <= span:
            keep.append(f)
    return keep


def infer(path, net, br):
    z = np.load(path)
    x10 = torch.from_numpy(z["input"].astype(np.float32))[None].to(DEV)
    y10 = torch.from_numpy(z["output"].astype(np.float32))[None].to(DEV)
    with torch.no_grad():
        pr = br.output_sw_to_10(net(br.input_10_to_sw(x10)))
    narr = z["input"][T_IN] * TS["std"] + TS["mean"] - 273.15
    wrf = br.output_10_to_raw(y10)[0, T2_OUT].cpu().numpy() - 273.15
    cas = br.output_10_to_raw(pr)[0, T2_OUT].cpu().numpy() - 273.15
    return narr, wrf, cas


def mean_over(paths, net, br):
    na = wr = ca = None
    for f in paths:
        n, w, c = infer(f, net, br)
        na = n if na is None else na + n
        wr = w if wr is None else wr + w
        ca = c if ca is None else ca + c
    k = len(paths)
    return na / k, wr / k, ca / k, k


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    net = create_adaptive_model(ck["config"], None).to(DEV)
    net.load_state_dict(ck["model_state_dict"], strict=False); net.eval()
    br = NormBridge(DEV)

    rows = []
    for split, mode, tag in (("test_typical_preprocessed", "mid", "Typical"),
                             ("test_extreme_preprocessed", "hot", "Extreme")):
        fh = pick_hour(split, mode)
        day = re.search(r"sample_(\d{8})", fh).group(1)
        na, wr, ca = infer(fh, net, br)
        rows.append((f"{tag} event\nsingle hour", day, na, wr, ca))
        print(f"{tag} hour {day}: NARR {na.mean():.1f} WRF {wr.mean():.1f} CASPER {ca.mean():.1f} °C  "
              f"RMSE {np.sqrt(((ca-wr)**2).mean()):.2f} K", flush=True)
        win = event_window(split, day)
        mna, mwr, mca, k = mean_over(win, net, br)
        d0, d1 = re.search(r"sample_(\d{8})", win[0]).group(1), re.search(r"sample_(\d{8})", win[-1]).group(1)
        rows.append((f"{tag} event\nmean, {k} h", f"{d0[4:]}–{d1[4:]}", mna, mwr, mca))
        print(f"{tag} event mean ({k} h, {d0}–{d1}): NARR {mna.mean():.1f} WRF {mwr.mean():.1f} "
              f"CASPER {mca.mean():.1f} °C  RMSE {np.sqrt(((mca-mwr)**2).mean()):.2f} K", flush=True)

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    fig = plt.figure(figsize=(16.2, 14.4))
    gs = GridSpec(4, 5, width_ratios=[1, 1, 1, 0.30, 1], hspace=0.12, wspace=0.07,
                  top=0.885, bottom=0.02)
    COL = {0: 0, 1: 1, 2: 2, 3: 4}
    for r, (label, when, narr, wrf, cas) in enumerate(rows):
        vmin, vmax = np.percentile(np.stack([wrf, cas]), [1, 99])
        err = cas - wrf; lim = float(np.percentile(np.abs(err), 99))
        for c, (fld, ttl, cm, kw) in enumerate((
                (narr, "NARR input (32 km)", "RdYlBu_r", dict(vmin=vmin, vmax=vmax)),
                (wrf,  "WRF target (1 km)",  "RdYlBu_r", dict(vmin=vmin, vmax=vmax)),
                (cas,  "CASPER (1 km)",      "RdYlBu_r", dict(vmin=vmin, vmax=vmax)),
                (err,  "CASPER − WRF",       "RdBu_r",   dict(vmin=-lim, vmax=lim)))):
            ax = fig.add_subplot(gs[r, COL[c]])
            im = ax.imshow(fld, origin="lower", cmap=cm, **kw)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(ttl, fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{label}\n{when}", fontsize=10.5, fontweight="bold")
            if c in (2, 3):
                # colorbar exactly the height of the (aspect-equal) image, not the grid cell
                cax = make_axes_locatable(ax).append_axes("right", size="4.5%", pad=0.07)
                cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=9)
                cb.locator = matplotlib.ticker.MaxNLocator(nbins=5); cb.update_ticks()
                cb.set_label("°C" if c == 2 else "K", fontsize=9)
            if c == 3:
                ax.text(0.03, 0.03, f"RMSE {np.sqrt((err**2).mean()):.2f} K", transform=ax.transAxes,
                        fontsize=9.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85))
    fig.suptitle("Case studies: an individual hour and the whole-event mean, 2 m temperature (°C)",
                 fontsize=14, fontweight="bold", y=0.955)
    out = FIG / "06_case_studies.png"
    fig.savefig(out, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
