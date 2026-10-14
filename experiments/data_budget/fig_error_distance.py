"""
Figure 3: the error-distance relation.

  (a) held-out T2 RMSE against the climatological distance d between each held-out month and the
      model's training months, with the fitted relation RMSE = a + b*d and its 90% prediction
      interval; points coloured by the season of the held-out month. The fitted intercept lies
      below the smallest observed distance and should not be read as an error floor.
  (b) leave-one-MONTH-out cross-validation: predicted against observed. The 112 pairs come from only
      8 climate states, so this is the relevant test of predicting a new month.

--si also writes the distance-metric comparison (centre vs edge vs nearest-neighbour distances).

Usage: python fig_error_distance.py [--metric center] [--si] [--out_dir figures]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import similarity_metrics as SM
try:
    import fig_style; fig_style.apply()
except Exception:
    pass

DB = Path(__file__).resolve().parent
SC = {"winter": "#0072B2", "spring": "#009E73", "summer": "#D55E00", "fall": "#E69F00"}
CAND = ["edge_mean", "edge_p90", "center", "knn2_mean", "knn1_mean", "edge_frac"]


def seas(m):
    return {"01": "winter", "05": "spring", "07": "summer", "09": "fall"}[str(m)[4:6]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default=SM.DEFAULT_METRIC)
    ap.add_argument("--si", action="store_true", help="also write the distance-metric comparison figure")
    ap.add_argument("--out_dir", default=str(DB / "figures"))
    args = ap.parse_args()
    FIG = Path(args.out_dir); FIG.mkdir(parents=True, exist_ok=True)

    hv = pd.read_csv(DB / "heldout_validation.csv"); hv["eval_month"] = hv.eval_month.astype(str)
    mets = [SM.all_metrics(str(r.train_months).split("|"), r.eval_month) for _, r in hv.iterrows()]
    for k in CAND:
        hv[k] = [m[k] for m in mets]
    hv["seas"] = hv.eval_month.map(seas)

    d, y, mo = hv[args.metric].values, hv.rmse_T2_K.values, hv.eval_month.values
    F = SM.fit_with_loo(d, y, mo)
    a, b, n = F["a"], F["b"], F["n"]

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 5.3))

    # ---- (a) the relation ---------------------------------------------------------------------------
    xs = np.linspace(0, d.max() * 1.06, 100)
    tcrit = stats.t.ppf(0.95, n - 2)
    pi = tcrit * F["s"] * np.sqrt(1 + 1 / n + (xs - F["dbar"]) ** 2 / F["Sxx"])
    axs[0].fill_between(xs, np.clip(a + b * xs - pi, 0, None), a + b * xs + pi,
                        color="0.75", alpha=0.35, label="90% prediction interval")
    for s in ["winter", "spring", "summer", "fall"]:
        g = hv[hv.seas == s]
        axs[0].scatter(g[args.metric], g.rmse_T2_K, s=48, color=SC[s], edgecolor="k", lw=0.5,
                       zorder=3, label=s.capitalize())
    axs[0].plot(xs, a + b * xs, "k-", lw=2.2, zorder=4)
    axs[0].text(0.03, 0.95, f"RMSE = {a:.2f} + {b:.2f}·$d$\n$R^2$ = {F['r2']:.2f}",
                transform=axs[0].transAxes, fontsize=11, va="top",
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    axs[0].set_xlabel(SM.label(args.metric), fontsize=11)
    axs[0].set_ylabel("held-out month $T_2$ RMSE  (K)", fontsize=11)
    axs[0].set_title("(a) fitted error–distance relation", fontsize=12, loc="left", fontweight="bold")
    axs[0].legend(fontsize=8.6, frameon=False, loc="lower right")
    axs[0].grid(alpha=0.2); axs[0].set_xlim(0, None); axs[0].set_ylim(0, None)

    # ---- (b) leave-one-MONTH-out validation ------------------------------------------------------
    # Each point carries the 90% PREDICTION INTERVAL the relation itself quotes at that distance, taken from
    # the fit that excluded this month. So the panel is a CALIBRATION check -- does the stated
    # uncertainty actually contain what happened? -- rather than a single average miss, which says
    # nothing about whether the relation knows when it is unsure.
    pi = F["pi_loo"]
    lim = [0, max(y.max(), (F["pred_loo"] + pi).max()) * 1.04]
    axs[1].fill_between(lim, [l - np.median(pi) for l in lim], [l + np.median(pi) for l in lim],
                        color="0.75", alpha=0.30, zorder=0,
                        label=f"relation's 90% interval (median ±{np.median(pi):.1f} K)")
    axs[1].plot(lim, lim, "k--", lw=1.2, alpha=0.7, zorder=1)
    for s in ["winter", "spring", "summer", "fall"]:
        m = hv.seas.values == s
        axs[1].errorbar(y[m], F["pred_loo"][m], yerr=pi[m], fmt="o", ms=6.5, color=SC[s],
                        markeredgecolor="k", markeredgewidth=0.5, ecolor=SC[s], elinewidth=1.1,
                        capsize=2.5, alpha=0.9, zorder=3, label=s.capitalize())
    axs[1].set_xlim(lim); axs[1].set_ylim(lim)
    axs[1].set_xlabel("actual held-out month RMSE  (K)", fontsize=11)
    axs[1].set_ylabel("predicted by the relation, month held out  (K)", fontsize=11)
    axs[1].set_title("(b) leave-one-month-out validation", fontsize=12, loc="left", fontweight="bold")
    axs[1].text(0.04, 0.96,
                f"LOO-$R^2$ = {F['loo']:.2f}\n{F['coverage']*100:.0f}% of months fall inside\nthe relation's 90% interval",
                transform=axs[1].transAxes, fontsize=9.5, va="top",
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    axs[1].legend(fontsize=8.2, frameon=False, loc="lower right")
    axs[1].grid(alpha=0.2)

    fig.suptitle("Held-out error against climatological distance",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG / "fig3_error_distance.png"
    fig.savefig(out, dpi=300); plt.close(fig)

    # ---- SI: the metric ablation (moved out of Fig 4 -- see the module docstring) ------------------
    scores = sorted([(k, SM.fit_with_loo(hv[k].values, y, mo)["loo"]) for k in CAND], key=lambda t: t[1])
    if args.si:
        f2, a2 = plt.subplots(figsize=(7.4, 4.4))
        a2.barh([k for k, _ in scores], [v for _, v in scores],
                color=["#0072B2" if k == args.metric else "#9a9a9a" for k, _ in scores])
        for i, (k, v) in enumerate(scores):
            a2.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
        a2.set_xlabel("leave-one-month-out  $R^2$", fontsize=11); a2.set_xlim(0, 1.25)
        a2.set_title("Distance-metric ablation for the error–distance scaling", fontsize=12, fontweight="bold")
        a2.grid(alpha=0.25, axis="x")
        a2.text(0.99, 0.04, "blue = used by the headline relation", transform=a2.transAxes,
                ha="right", va="bottom", fontsize=8.5, color="0.3")
        f2.tight_layout(); f2.savefig(FIG / "figS_distance_metrics.png", dpi=160); plt.close(f2)
        print(f"wrote {FIG}/figS_distance_metrics.png")

    print(f"metric = {args.metric}")
    print(f"  relation: RMSE = {a:.3f} + {b:.3f}*d   R2={F['r2']:.3f}  LOO-R2={F['loo']:.3f}  n={n}")
    print(f"  90% prediction half-width near the data: ±{tcrit*F['s']:.2f} K")
    print("\nmetric ablation (leave-month-out R^2):")
    for k, v in sorted(scores, key=lambda t: -t[1]):
        print(f"   {k:<12}{v:>8.3f}")
    hv.to_csv(FIG / "heldout_validation_metrics.csv", index=False)
    print(f"\nwrote {out} and heldout_validation_metrics.csv")


if __name__ == "__main__":
    main()
