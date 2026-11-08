"""
Evaluate the few-shot budget ladders (random prefix AND guided coverage selection) on the SAME
held-out protocol as the transfer figure, and draw the budget-versus-error panel (Figure 7d).

Guided = farthest-point (coverage) selection over the fine-tuning pool in the (T2, RH) climate
features (guided_select.py); every budget is drawn from the same pool the full-window fine-tune
used, so all budgets stay disjoint from the held-out evaluation samples. At the full window the
guided and random ladders coincide (the whole pool), so the final point is shared.

The panel plots the GUIDED curves with each city's plateau point N* (the smallest budget whose
error is within 0.25 K of the full-window result) starred; the random-prefix ladder is drawn as
a light reference.

Writes figures/ft_budget_curve.csv (columns city,N,strategy,t2_rmse) and
figures/09_transfer_d_budget.png .
"""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
try:
    import fig_style; fig_style.apply()
except Exception:
    pass
from model import create_adaptive_model
from norm_bridge import NormBridge

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MOD = REPO / "experiments/assimilation/models"
B8 = REPO / "experiments/databudget/b8_all/checkpoints/best_model.pt"
FIG = REPO / "figures"
T2 = 40
FT_MAX_TRAIN, FT_SEED = 600, 0

def ladders(city, slug, fullN):
    L = [(0, B8, "zero-shot")]
    for n in (8, 32, 128):
        L.append((n, MOD / f"b8all_ft_{slug}_n{n}.pt", "random"))
    gN = (8, 16, 32, 64, 128, 256) if fullN == 600 else (8, 16, 32)
    for n in gN:
        L.append((n, MOD / f"b8all_ft_{slug}_g{n}.pt", "guided"))
    L.append((fullN, MOD / f"b8all_ft_{slug}.pt", "full"))
    return L

CITIES = [("Vancouver", "vancouver", 600), ("Calgary", "calgary", 600), ("Toronto", "toronto", 48)]
CITY_C = {"Vancouver": "#0072B2", "Calgary": "#D55E00", "Toronto": "#009E73"}


def heldout_files(slug, fullN):
    files = sorted(f for f in glob.glob(str(REPO / f"processed_data_10_norm/{slug}_preprocessed/sample_*.npz"))
                   if "/._" not in f)
    if fullN == 48:
        return files[-21:]
    perm = np.random.default_rng(FT_SEED).permutation(files)
    trained = set(str(x) for x in perm[:FT_MAX_TRAIN])
    return [f for f in files if f not in trained]


def load_model(ckpt):
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    net = create_adaptive_model(ck["config"], None).to(DEV)
    net.load_state_dict(ck["model_state_dict"], strict=False); net.eval()
    return net


def plot_panel(df):
    # Toronto is omitted: its 48-sample window is too short to resolve a plateau, so its
    # 3-point ladder just crowds the left margin — its budgets are reported in the text
    cities = [c for c in CITIES if c[0] != "Toronto"]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for city, slug, fullN in cities:
        d = df[df.city == city]
        c = CITY_C[city]
        z = d[d.strategy == "zero-shot"].t2_rmse.values
        if len(z):
            ax.axhline(z[0], color=c, ls="--", lw=1.1, alpha=0.6)
        fullv = d[d.strategy == "full"]
        g = pd.concat([d[d.strategy == "guided"], fullv]).sort_values("N")
        r = pd.concat([d[d.strategy == "random"], fullv]).sort_values("N")
        ax.plot(r.N, r.t2_rmse, ":", color=c, lw=1.1, alpha=0.55, marker="o", ms=3.5, zorder=2)
        ax.plot(g.N, g.t2_rmse, "-o", color=c, lw=2.1, ms=7, markeredgecolor="k",
                markeredgewidth=0.6, label=city, zorder=4)
        # plateau point N*: smallest budget within 0.25 K of the full-window result
        fe = float(fullv.t2_rmse.iloc[0])
        cand = g[g.t2_rmse - fe <= 0.25]
        nstar = int(cand.N.min()) if len(cand) else None
        if nstar is not None:
            v = float(g[g.N == nstar].t2_rmse.iloc[0])
            ax.plot(nstar, v, marker="*", ms=17, color=c, markeredgecolor="k", zorder=6)
    # linear axis: the improvement is confined to the first ~250 samples and the long
    # flat run to the full window is what shows the plateau
    ax.set_xlim(-10, 625)
    ax.set_xticks([8, 64, 128, 256, 600])
    ax.set_xticklabels(["8", "64", "128", "256", "600\n(1 month)"])
    ax.set_xlabel("fine-tuning samples, coverage-selected (hourly)", fontsize=11.5)
    ax.set_ylabel("held-out 2 m temperature RMSE  (K)", fontsize=11.5)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=CITY_C[c[0]], lw=2.1, marker="o", markeredgecolor="k", label=c[0])
               for c in cities]
    handles += [Line2D([], [], color="0.4", ls=":", lw=1.1, marker="o", ms=3.5, label="random subset (reference)"),
                Line2D([], [], color="0.4", ls="--", lw=1.1, label="zero-shot"),
                Line2D([], [], color="0.4", ls="", marker="*", ms=13, markeredgecolor="k",
                       label="N*: within 0.25 K of the full window — stop adding data")]
    # legend sits in the empty band below the zero-shot lines and above the curve tails
    ax.legend(handles=handles, fontsize=8.8, frameon=False, loc="center right",
              bbox_to_anchor=(0.98, 0.62), bbox_transform=ax.transAxes, ncol=2)
    ax.set_title("(d)  Held-out error against the guided fine-tuning budget", fontsize=12.5,
                 fontweight="bold", loc="left")
    fig.tight_layout()
    out = FIG / "09_transfer_d_budget.png"
    fig.savefig(out, dpi=300); plt.close(fig)
    print(f"wrote {out}")


def main():
    br = NormBridge(DEV)
    rows = []
    for city, slug, fullN in CITIES:
        files = heldout_files(slug, fullN)
        data = []
        for f in files:
            try:
                z = np.load(f)
            except Exception:
                continue
            y = br.output_10_to_raw(torch.from_numpy(z["output"][None].astype(np.float32)).to(DEV))[0, T2].cpu().numpy()
            data.append((z["input"].astype(np.float32), y))
        print(f"[{city}] {len(data)} held-out samples", flush=True)
        for n, ckpt, strat in ladders(city, slug, fullN):
            if not Path(ckpt).exists():
                print(f"  [skip] {strat} N={n}: missing {Path(ckpt).name}"); continue
            net = load_model(ckpt)
            rm = []
            with torch.no_grad():
                for x, y in data:
                    p = br.output_sw_to_raw(net(br.input_10_to_sw(torch.from_numpy(x[None]).to(DEV))))[0, T2].cpu().numpy()
                    rm.append(float(np.sqrt(((p - y) ** 2).mean())))
            del net
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            rows.append(dict(city=city, N=n, strategy=strat, t2_rmse=float(np.mean(rm))))
            print(f"  {strat:>9} N={n:>3}: {np.mean(rm):.2f} K", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(FIG / "ft_budget_curve.csv", index=False)
    plot_panel(df)


if __name__ == "__main__":
    main()
