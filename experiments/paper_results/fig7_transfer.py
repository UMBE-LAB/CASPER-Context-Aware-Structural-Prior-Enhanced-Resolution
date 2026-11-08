"""
Figure 9 (transfer, MAIN) rendered with evaluate_multiple.py's OWN house plotting function
(create_spatial_comparison_enhanced) so it is byte-for-byte consistent with the rest of the paper.

CASPER transfer by adaptation to three out-of-domain cities. For each city we take a HELD-OUT sample of
its 1 km simulation (never seen during fine-tuning), run the base 8-month model (zero-shot) and its
decoder-only fine-tuned variant (few-shot), and compare both against the WRF 1 km ground truth:

    columns = [ WRF ground truth | CASPER zero-shot | CASPER few-shot ] ,  rows = T2, TSK

Held-out selection (no train-on-test leakage):
  * Vancouver (Jul 2016, 721 h) / Calgary (May 1983, 735 h): the fine-tune consumed a random 600-sample
    subset (seed 0); we evaluate on the complementary samples it never saw.
  * Toronto (Jul 2016, 69 h single window, no separate event / no correct geo_em): fine-tuned on the
    earlier part with a temporally held-out tail (last 21 h); we evaluate on that unseen tail. Toronto
    therefore carries a shorter, in-regime adaptation caveat and has no station validation.

The mortality-relevant June-2021 heat-dome zero-shot-vs-few-shot station validation is a separate SI
display item (gan_comparison/fig09_transfer.py); its station-MAE gains are quoted in this figure's caption.

Rendering: bypass MultiModelEvaluator.__init__ and inject only the attributes the plotting function reads
(norm_params=None -> denormalize is identity; we pass physical-unit degC fields). One call per city (the
cities have different grids), then the per-city panels are stacked into
figures/09_transfer_zeroshot_vs_fewshot.png .
"""
import argparse, glob, json, pickle, sys
import os
from pathlib import Path
import numpy as np, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
try:
    import fig_style; fig_style.apply()
except Exception:
    pass
import spatial_panels as sp   # shared colormaps / per-row colorbar / metric box (coherent with Fig 5)
from model import create_adaptive_model
from norm_bridge import NormBridge

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
B8_ALL = REPO / "experiments/databudget/b8_all/checkpoints/best_model.pt"
FIG = REPO / "figures"
T2, TSK = 40, 41
K = 273.15
FT_MAX_TRAIN, FT_SEED = 600, 0     # must match finetune_transfer.py defaults used for Van/Cal
# all six predicted variables at 970 hPa (matches Fig 5 ordering): (name, display channel, is_3d, unit)
DISPLAY = [("T970", 0, True, "Temperature, 970 hPa (°C)"),
           ("U970", 10, True, "Zonal wind U, 970 hPa (m s$^{-1}$)"),
           ("V970", 20, True, "Meridional wind V, 970 hPa (m s$^{-1}$)"),
           ("RH970", 30, True, "Relative humidity, 970 hPa (%)"),
           ("T2", 40, False, "2 m temperature (°C)"),
           ("TSK", 41, False, "skin temperature (°C)")]
TEMP_CH = list(range(0, 10)) + [40, 41]   # channels in Kelvin -> convert to degC for display

CITIES = [
    dict(name="Vancouver", label="Jul 2016 simulation · held-out sample",
         proc=REPO / "processed_data_10_norm/vancouver_preprocessed",
         ft=REPO / "experiments/assimilation/models/b8all_ft_vancouver.pt",
         ft32=REPO / "experiments/assimilation/models/b8all_ft_vancouver_n32.pt", heldout="random600"),
    dict(name="Calgary", label="May 1983 simulation · held-out sample",
         proc=REPO / "processed_data_10_norm/calgary_preprocessed",
         ft=REPO / "experiments/assimilation/models/b8all_ft_calgary.pt",
         ft32=REPO / "experiments/assimilation/models/b8all_ft_calgary_n32.pt", heldout="random600"),
    dict(name="Toronto", label="Jul 2016 · held-out tail (48-sample in-regime adaptation)",
         proc=REPO / "processed_data_10_norm/toronto_preprocessed",
         ft=REPO / "experiments/assimilation/models/b8all_ft_toronto.pt",
         ft32=REPO / "experiments/assimilation/models/b8all_ft_toronto_n32.pt", heldout="tail21"),
]


def load_model(ckpt):
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    net = create_adaptive_model(ck["config"], None).to(DEV)
    net.load_state_dict(ck["model_state_dict"], strict=False); net.eval()
    return net


def heldout_files(city):
    """Samples the fine-tune never trained on (matches finetune_transfer.load_city selection)."""
    files = sorted(f for f in glob.glob(str(city["proc"] / "sample_*.npz")) if "/._" not in f)
    if city["heldout"] == "tail21":
        return files[-21:]                       # Toronto temporal held-out tail
    # Van/Cal: complement of the random 600-subset drawn with seed 0
    if len(files) > FT_MAX_TRAIN:
        perm = np.random.default_rng(FT_SEED).permutation(files)
        trained = set(str(x) for x in perm[:FT_MAX_TRAIN])
        return [f for f in files if f not in trained]
    return files


# the main figure carries T2 + TSK; the SI figure carries the 970 hPa temperature/winds/humidity.
# each city is a SEPARATE figure (a)/(b)/(c) — the cities have different aspect ratios and look uneven stacked.
VARSETS = {
    "main": dict(stem="09_transfer",
                 vars=[("T2", "2 m temperature (°C)"), ("TSK", "skin temperature (°C)")]),
    "si": dict(stem="SI_transfer_allvars",
               vars=[("T970", "Temperature, 970 hPa (°C)"),
                     ("U970", "Zonal wind U, 970 hPa (m s$^{-1}$)"),
                     ("V970", "Meridional wind V, 970 hPa (m s$^{-1}$)"),
                     ("RH970", "Relative humidity, 970 hPa (%)")]),
}
CH = {n: ch for (n, ch, _is3d, _u) in DISPLAY}   # display channel per variable name
NARRCH = {"T970": 20, "U970": 0, "V970": 10, "RH970": 30, "T2": 20, "TSK": 20}  # input proxies (fig06 convention)


COLTITLES = ["NARR input (32 km)", "WRF ground truth (1 km)", "CASPER zero-shot",
             "CASPER few-shot (32 samples)", "CASPER few-shot (full)"]


# absolute layout in INCHES -> identical gaps across all three cities; only the figure height changes
# with each city's image aspect ratio, so panels fill their boxes with no letterboxing.
LEFT, PW, GAPW, CBGAP, CBW, RIGHT = 0.74, 2.70, 0.11, 0.12, 0.13, 0.60
TOP, GAPH, BOTTOM = 0.86, 0.16, 0.12
# station strip (drawn under the maps for cities that have co-located stations): label, gap, height, legend
SLABEL, SGAP, SH, SLEG = 0.34, 0.34, 1.62, 0.40
STN_CACHE = FIG / "_transfer_stations_cache.pkl"
OBS_C, ZERO_C, FEW_C = "k", "#4C72B0", "#C44E52"


def render_city(city, results, varset, letter, stn=None):
    """One SEPARATE per-city figure (a)/(b)/(c) in Fig 5's house style: rows = variables,
    cols = [WRF GT, zero-shot, few-shot], per-variable diverging colormap, full-height per-row colorbar,
    RMSE/bias boxes. If `stn` (station time series for this city) is given, a station strip is drawn under
    the maps: independent ECCC obs vs CASPER zero-shot vs few-shot at that city's best-tracked stations.
    Axes are placed at fixed inch positions so the inter-panel gaps are IDENTICAL across cities. PNG path."""
    vars_ = varset["vars"]
    nv = len(vars_)
    g = results["targets"][0]                      # (42,H,W) physical (temps already degC)
    z = results["predictions"]["CASPER zero-shot"][0]
    f32 = results["predictions"]["CASPER few-shot (32)"][0]
    f = results["predictions"]["CASPER few-shot"][0]
    narr = results["narr"]                         # (53,H,W) physical NARR input (temps degC)
    m = results["metrics"]
    ar = g.shape[1] / g.shape[2]                   # image H/W
    ph = PW * ar                                   # panel height (inches)
    has_stn = bool(stn) and len(stn.get("cand", [])) > 0
    figW = LEFT + 5 * PW + 4 * GAPW + CBGAP + CBW + RIGHT
    maps_h = nv * ph + (nv - 1) * GAPH
    figH = TOP + maps_h + BOTTOM + (SLABEL + SGAP + SH + SLEG if has_stn else 0.0)
    fig = plt.figure(figsize=(figW, figH))

    def rect(x_in, top_in, w_in, h_in):            # inch box (top-referenced) -> figure-fraction rect
        return [x_in / figW, (figH - top_in - h_in) / figH, w_in / figW, h_in / figH]

    for r, (name, flabel) in enumerate(vars_):
        ch = CH[name]; cmap, unit = sp.VAR_STYLE[name]
        panels = [narr[NARRCH[name]], g[ch], z[ch], f32[ch], f[ch]]
        vmin, vmax = np.percentile(np.stack(panels[1:]), [1, 99])   # scale from WRF+models (fig06 convention)
        y_top = TOP + r * (ph + GAPH)
        axr = []
        for c, fld in enumerate(panels):
            ax = fig.add_axes(rect(LEFT + c * (PW + GAPW), y_top, PW, ph))
            im = ax.imshow(fld, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(COLTITLES[c], fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel(flabel, fontsize=11, fontweight="bold")
            axr.append(ax)
        sp.metric_box(axr[2], m["CASPER zero-shot"][name]["rmse"], m["CASPER zero-shot"][name]["bias"])
        sp.metric_box(axr[3], m["CASPER few-shot (32)"][name]["rmse"], m["CASPER few-shot (32)"][name]["bias"])
        sp.metric_box(axr[4], m["CASPER few-shot"][name]["rmse"], m["CASPER few-shot"][name]["bias"])
        cax = fig.add_axes(rect(LEFT + 5 * PW + 4 * GAPW + CBGAP, y_top, CBW, ph))
        cb = fig.colorbar(im, cax=cax); cb.set_label(unit, fontsize=9); cb.ax.tick_params(labelsize=8)

    # ---- station strip under the maps ----
    if has_stn:
        cand = stn["cand"]; hours = stn["hours"]
        # one tick at the start of each calendar day, labelled MM-DD (series may be 1- or 3-hourly)
        dates = [h[5:10] for h in hours]
        ticks = [i for i in range(len(hours)) if i == 0 or dates[i] != dates[i - 1]]
        tlab = [dates[i] for i in ticks]
        fig.text(LEFT / figW, (figH - (TOP + maps_h + SLABEL * 0.45)) / figH,
                 f"Independent weather stations  ·  {stn.get('label', '')}", fontsize=10.5,
                 fontweight="bold", ha="left", va="center")
        s_top = TOP + maps_h + SLABEL + SGAP
        # one shared y-range across the strip: keeps neighbouring panels' tick labels from
        # colliding in the narrow gaps and makes the stations directly comparable
        allv = np.concatenate([np.concatenate([c["obs"], c["zero"], c["few"]]) for c in cand[:4]])
        pad = 0.05 * (allv.max() - allv.min())
        ylim = (allv.min() - pad, allv.max() + pad)
        # the 4 strip panels together span the full 5-column map width (no end gaps)
        maps_w = 5 * PW + 4 * GAPW
        WS = (maps_w - 3 * GAPW) / 4
        for k in range(4):
            ax = fig.add_axes(rect(LEFT + k * (WS + GAPW), s_top, WS, SH))
            if k < len(cand):
                c = cand[k]
                ax.set_ylim(ylim)
                if k > 0:
                    ax.tick_params(labelleft=False)
                ax.plot(c["x"], c["obs"], color=OBS_C, lw=1.6, zorder=5)
                ax.plot(c["x"], c["zero"], color=ZERO_C, lw=1.3, zorder=3)
                ax.plot(c["x"], c["few"], color=FEW_C, lw=1.4, zorder=4)
                nm = c["name"].title(); ax.set_title(nm if len(nm) <= 20 else nm[:19] + "…", fontsize=9.5,
                                                     fontweight="bold")
                ax.text(0.03, 0.05, f"MAE  zero {c['mae_z']:.1f}  few {c['mae_f']:.1f} K",
                        transform=ax.transAxes, va="bottom", fontsize=7.4,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.6", alpha=0.85))
                lab = tlab if k == 3 else tlab[:-1] + [""]   # avoid end/start labels touching in the gap
                ax.set_xticks(ticks); ax.set_xticklabels(lab, fontsize=7.5)
                if k == 0:
                    ax.set_ylabel("2 m temperature (°C)", fontsize=9.5)
                ax.grid(alpha=0.25)
            else:
                ax.axis("off")
        handles = [plt.Line2D([], [], color=OBS_C, lw=1.9, label="ECCC observations"),
                   plt.Line2D([], [], color=ZERO_C, lw=1.6, label="CASPER zero-shot"),
                   plt.Line2D([], [], color=FEW_C, lw=1.6, label="CASPER few-shot")]
        xc = (LEFT + (5 * PW + 4 * GAPW) / 2) / figW
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(xc, (BOTTOM + SLEG * 0.55) / figH),
                   ncol=3, fontsize=9, frameon=False)

    fig.text(LEFT / figW, (figH - 0.34) / figH, f"({letter})  {city['name']}   ·   {city['label']}",
             fontsize=13, fontweight="bold", ha="left", va="center")
    out = FIG / f"{varset['stem']}_{letter}_{city['name'].lower()}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def peak_file(files):
    """representative sample = warmest hour (max spatial-mean T2 of the WRF target)."""
    best, bi = -1e9, 0
    for i, f in enumerate(files):
        m = float(np.load(f)["output"][T2].mean())
        if m > best:
            best, bi = m, i
    return files[bi]


def fields_for(city, base, br, replot=False):
    cache = FIG / f"09_transfer_cache_{city['name']}.npz"
    if replot and cache.exists() and "few32" in np.load(cache, allow_pickle=True).files:
        d = np.load(cache, allow_pickle=True)
        preds = {"CASPER zero-shot": d["zero"], "CASPER few-shot (32)": d["few32"],
                 "CASPER few-shot": d["few"]}
        return dict(predictions=preds, targets=d["gt"], narr=d["inp"], inputs=None,
                    metrics=json.loads(str(d["metrics"]))), str(d["when"]), int(d["nheld"])
    files = heldout_files(city)
    pf = peak_file(files)
    when = Path(pf).stem.replace("sample_", "")
    z = np.load(pf)
    x10 = torch.from_numpy(z["input"][None].astype(np.float32)).to(DEV)
    y10 = torch.from_numpy(z["output"][None].astype(np.float32)).to(DEV)
    ft = load_model(city["ft"])
    ft32 = load_model(city["ft32"])
    with torch.no_grad():
        xsw = br.input_10_to_sw(x10)
        zero = br.output_sw_to_raw(base(xsw))[0].cpu().numpy()
        few32 = br.output_sw_to_raw(ft32(xsw))[0].cpu().numpy()
        few = br.output_sw_to_raw(ft(xsw))[0].cpu().numpy()
        gt = br.output_10_to_raw(y10)[0].cpu().numpy()
    del ft, ft32
    if DEV.type == "cuda":
        torch.cuda.empty_cache()

    def phys(a):  # full 42-channel physical field, temps K->degC, add batch dim -> (1,42,H,W)
        a = a.copy(); a[TEMP_CH] -= K
        return a[None]
    gtA, zA, f32A, fA = phys(gt), phys(zero), phys(few32), phys(few)
    im10 = br.im10[0, :, 0, 0].cpu().numpy(); is10 = br.is10[0, :, 0, 0].cpu().numpy()
    narr = z["input"].astype(np.float32) * is10[:, None, None] + im10[:, None, None]
    narr[20:30] -= K                                   # input T levels to degC
    preds = {"CASPER zero-shot": zA, "CASPER few-shot (32)": f32A, "CASPER few-shot": fA}
    metrics = {}
    for mname, arr in preds.items():
        metrics[mname] = {vn: {"rmse": float(np.sqrt(((arr[0, ch] - gtA[0, ch]) ** 2).mean())),
                               "bias": float((arr[0, ch] - gtA[0, ch]).mean())}
                          for (vn, ch, _is3d, _u) in DISPLAY}
    np.savez(FIG / f"09_transfer_cache_{city['name']}.npz", gt=gtA, zero=zA, few32=f32A, few=fA,
             inp=narr, metrics=json.dumps(metrics), when=when, nheld=len(files))
    return dict(predictions=preds, targets=gtA, narr=narr, inputs=None, metrics=metrics), when, len(files)


def title_banner(width_px, title, sub):
    """A coherent-font overall title strip to sit above the stacked city panels."""
    dpi = 150
    fig = plt.figure(figsize=(width_px / dpi, 1.15), dpi=dpi)
    fig.text(0.5, 0.66, title, ha="center", va="center", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.24, sub, ha="center", va="center", fontsize=10.5, color="0.3")
    p = FIG / "_09_banner.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    return Image.open(p).convert("RGB")


def stack(pngs, banner_img, out):
    ims = [Image.open(p).convert("RGB") for p in pngs]
    W = max(im.width for im in ims)
    ims = [im.resize((W, round(im.height * W / im.width))) for im in ims]
    b = banner_img.resize((W, round(banner_img.height * W / banner_img.width)))
    blocks = [b] + ims
    canvas = Image.new("RGB", (W, sum(im.height for im in blocks)), "white")
    y = 0
    for im in blocks:
        canvas.paste(im, (0, y)); y += im.height
    canvas.save(out)
    print(f"wrote {out}  ({canvas.width}x{canvas.height})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    br = NormBridge(DEV)
    base = None if args.replot else load_model(B8_ALL)
    full = {}
    for city in CITIES:
        if not city["ft"].exists():
            print(f"[skip] {city['name']}: fine-tuned model not found ({city['ft']})", flush=True)
            continue
        results, when, nheld = fields_for(city, base, br, replot=args.replot)
        full[city["name"]] = (city, results)
        m = results["metrics"]
        print(f"[{city['name']}] {nheld} held-out | peak {when} | T2 RMSE vs WRF  "
              f"zero-shot {m['CASPER zero-shot']['T2']['rmse']:.2f} -> few-shot {m['CASPER few-shot']['T2']['rmse']:.2f} °C  "
              f"| TSK {m['CASPER zero-shot']['TSK']['rmse']:.2f} -> {m['CASPER few-shot']['TSK']['rmse']:.2f} °C", flush=True)
    if not full:
        print("no city panels produced"); return

    STN = pickle.load(open(STN_CACHE, "rb")) if STN_CACHE.exists() else {}
    for setname, cfg in VARSETS.items():
        # each city is its OWN figure (a)/(b)/(c); the main (T2/TSK) figure also carries a station strip
        want_stn = cfg["stem"] == "09_transfer"
        outs = [render_city(city, results, cfg, letter, STN.get(city["name"]) if want_stn else None)
                for (city, results), letter in zip(full.values(), "abc")]
        print(f"[{setname}] wrote {len(outs)} per-city figures: " + ", ".join(p.name for p in outs), flush=True)


if __name__ == "__main__":
    main()
