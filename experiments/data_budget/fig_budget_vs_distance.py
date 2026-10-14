"""
Figure 2: held-out error is set by climatological distance, not by training budget.

Each point is one (model, held-out month) pair (n = 112), placed in the column of the model's
training budget in months and coloured by its climatological distance d. Within a column the points
are spread in order of d, so the same low-to-high colour gradient recurs at every budget. The corner
annotation compares the variance explained by distance and by budget.

Usage: python fig_budget_vs_distance.py [--out_dir figures]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB = Path(__file__).resolve().parent
sys.path.insert(0, str(DB))
import similarity_metrics as SM
try:
    import fig_style; fig_style.apply()
except Exception:
    pass
ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", default=str(DB / "figures"))
FIG = Path(ap.parse_args().out_dir); FIG.mkdir(parents=True, exist_ok=True)

hv = pd.read_csv(DB / "heldout_validation.csv"); hv["eval_month"] = hv.eval_month.astype(str)
hv["d"] = [SM.dist(str(r.train_months).split("|"), r.eval_month, "center") for _, r in hv.iterrows()]
y = hv.rmse_T2_K.values


def r2(x):
    b, a = np.polyfit(x, y, 1)
    return 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)


r2_d = r2(hv.d.values)
r2_k = r2(hv.n_train_months.values.astype(float))

# in-distribution floor: pairs whose target sits inside the training support (edge distance ~ 0)
inside = hv[hv.d_edge <= 1e-6] if "d_edge" in hv.columns else hv[hv.d <= hv.d.quantile(0.15)]
flo, fhi = float(inside.rmse_T2_K.min()), float(inside.rmse_T2_K.max())

budgets = sorted(hv.n_train_months.unique())
pos = {k: i for i, k in enumerate(budgets)}                # evenly spaced categorical positions

fig, ax = plt.subplots(figsize=(9.2, 5.3))
norm = plt.Normalize(hv.d.min(), hv.d.max())
cmap = plt.cm.viridis_r
HALF = 0.34

for k in budgets:
    sub = hv[hv.n_train_months == k].sort_values("d")
    n = len(sub)
    offs = np.linspace(-HALF, HALF, n) if n > 1 else np.array([0.0])
    xs = pos[k] + offs
    ax.scatter(xs, sub.rmse_T2_K, c=sub.d, cmap=cmap, norm=norm, s=70,
               edgecolor="k", linewidth=0.5, zorder=3)
    med = sub.rmse_T2_K.median()
    ax.plot([pos[k] - HALF - 0.06, pos[k] + HALF + 0.06], [med, med],
            color="0.15", lw=1.6, zorder=4)

# in-distribution floor band
ax.axhspan(flo, fhi, color="0.80", alpha=0.35, zorder=0)
ax.text(len(budgets) - 0.5, fhi, f"  in-distribution error {flo:.1f}–{fhi:.1f} K",
        va="bottom", ha="right", fontsize=8.8, color="0.35", style="italic")

ax.set_xticks(range(len(budgets))); ax.set_xticklabels([str(k) for k in budgets])
ax.set_xlabel("training budget (months of simulation)", fontsize=12)
ax.set_ylabel("held-out month  $T_2$  RMSE  (K)", fontsize=12)
ax.set_ylim(0, None); ax.set_xlim(-0.6, len(budgets) - 0.4)
ax.grid(alpha=0.20, axis="y")
ax.plot([], [], color="0.15", lw=1.6, label="median at that budget")
ax.legend(fontsize=9, frameon=False, loc="lower left")

# competing-predictor punchline (replaces old panel b)
ax.text(0.985, 0.955,
        f"variance of held-out error explained:\n"
        f"  by climatological distance $d$:  $R^2$ = {r2_d:.2f}\n"
        f"  by training budget (months):     $R^2$ = {r2_k:.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.6,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6", alpha=0.92))

sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
cb = fig.colorbar(sm, ax=ax, pad=0.02); cb.set_label("distance to training climate  $d$", fontsize=10.5)

ax.set_title("Held-out 2 m temperature error by training budget",
             fontsize=12.8, fontweight="bold", loc="left")
fig.tight_layout()
out = FIG / "fig2_budget_vs_distance.png"
fig.savefig(out, dpi=300); plt.close(fig)
print(f"R2 distance={r2_d:.3f}  budget={r2_k:.3f}   floor {flo:.2f}-{fhi:.2f} K  (n_inside={len(inside)})")
for k in budgets:
    v = hv[hv.n_train_months == k].rmse_T2_K
    print(f"  {k} month(s): n={len(v)}  RMSE {v.min():.2f}-{v.max():.2f} K  median {v.median():.2f}")
print(f"wrote {out}")
