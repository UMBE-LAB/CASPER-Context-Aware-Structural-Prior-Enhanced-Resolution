#!/usr/bin/env python3
"""
Fit the error-distance relation from heldout_validation.csv (written by validate_heldout.py).

    held-out-month  T2 RMSE  =  a  +  b * d                            (straight line, OLS)
    held-out-month  T2 RMSE  =  floor  +  slope * max(d - d0, 0)        (plateau, then a linear rise)

where d is the standardized-Euclidean distance from the held-out month's mean (T2, RH) climate to
the mean of the months the model was trained on, measured in the training cloud's per-axis z-space:

        d = || (mean_target - mean_train) / std_train ||          (column d_center_std)

Needs only numpy + pandas. Prints, for the straight line, the intercept a, slope b, in-sample R^2,
leave-one-MONTH-out (LOMO) R^2 (the pairs come from only 8 climate states, so this is the relevant
generalization test) and a month-block bootstrap interval for the slope; and, for the plateau form,
the threshold d0, the floor, the slope beyond d0 and the same two R^2 (d0 is chosen again in every fold).

Published values (paper): straight line a = 2.36, b = 0.36, R^2 = 0.60, LOMO R^2 = 0.49;
plateau 2.61 K up to d0 = 0.90, then 0.38 K per unit, R^2 = 0.61, LOMO R^2 = 0.49.

Usage:  python fit_error_distance.py [--csv heldout_validation.csv] [--col d_center_std]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def ols(d, y):
    """Return (intercept a, slope b, in-sample R^2) for y = a + b*d."""
    b, a = np.polyfit(d, y, 1)
    yhat = a + b * d
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return a, b, 1.0 - ss_res / ss_tot


def lomo_r2(d, y, months):
    """Leave-one-MONTH-out CV R^2 (blocks = eval months / climate states)."""
    pred = np.empty_like(y, dtype=float)
    for mo in np.unique(months):
        te = months == mo
        b, a = np.polyfit(d[~te], y[~te], 1)
        pred[te] = a + b * d[te]
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - np.sum((y - pred) ** 2) / ss_tot


def plateau(d, y, thresholds=np.linspace(0, 3, 61)):
    """Least-squares fit of y = floor + slope * max(d - d0, 0). Returns (d0, floor, slope, in-sample R^2)."""
    best = None
    for d0 in thresholds:
        z = np.maximum(d - d0, 0.0)
        slope, floor = np.polyfit(z, y, 1)
        sse = np.sum((y - floor - slope * z) ** 2)
        if best is None or sse < best[0]:
            best = (sse, float(d0), float(floor), float(slope))
    sse, d0, floor, slope = best
    return d0, floor, slope, 1.0 - sse / np.sum((y - y.mean()) ** 2)


def lomo_r2_plateau(d, y, months):
    """Leave-one-MONTH-out R^2 of the plateau form; the threshold is chosen again in every fold."""
    pred = np.empty_like(y, dtype=float)
    for mo in np.unique(months):
        te = months == mo
        d0, floor, slope, _ = plateau(d[~te], y[~te])
        pred[te] = floor + slope * np.maximum(d[te] - d0, 0.0)
    return 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def month_block_bootstrap_slope_ci(d, y, months, n_boot=10000, seed=0, alpha=0.05):
    """95% CI for the slope by resampling whole MONTHS (climate states) with replacement.

    Month-blocked because the pairs are clustered within 8 climate states; a pair-level
    bootstrap would treat correlated points as independent and understate the interval.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(months)
    groups = {m: np.where(months == m)[0] for m in uniq}
    slopes = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([groups[m] for m in pick])
        slopes[i] = np.polyfit(d[idx], y[idx], 1)[0]
    lo, hi = np.percentile(slopes, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(np.median(slopes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(HERE / "heldout_validation.csv"))
    ap.add_argument("--col", default="d_center_std",
                    help="distance column to fit (default: d_center_std, the published relation)")
    ap.add_argument("--ycol", default="rmse_T2_K")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.col not in df.columns:
        raise SystemExit(
            f"column '{args.col}' not in {args.csv}. Columns: {list(df.columns)}\n"
            "Fit on 'd_center_std' (the standardized-Euclidean centre distance).")
    d = df[args.col].to_numpy(float)
    y = df[args.ycol].to_numpy(float)
    months = df["eval_month"].astype(str).to_numpy()

    a, b, r2 = ols(d, y)
    loo = lomo_r2(d, y, months)
    lo, hi, med = month_block_bootstrap_slope_ci(
        d, y, months, n_boot=args.n_boot, seed=args.seed)

    print(f"CASPER error-distance relation   (fit column: {args.col},  n = {len(d)} pairs,"
          f"  {len(np.unique(months))} climate states)")
    print("-" * 66)
    print(f"  RMSE = {a:.2f} + {b:.2f} * d")
    print(f"  intercept a      = {a:.4f} K")
    print(f"  slope     b      = {b:.4f} K per unit z-distance")
    print(f"  in-sample R^2    = {r2:.4f}")
    print(f"  LOMO R^2         = {loo:.4f}   (leave-one-month-out)")
    print(f"  slope 95% CI     = {lo:.4f} - {hi:.4f}   "
          f"(month-block bootstrap, n_boot={args.n_boot}, seed={args.seed}; median {med:.4f})")
    d0, floor, slope, r2p = plateau(d, y)
    print(f"  plateau          = {floor:.2f} K up to d0 = {d0:.2f}, then +{slope:.2f} K per unit")
    print(f"  in-sample R^2    = {r2p:.4f}")
    print(f"  LOMO R^2         = {lomo_r2_plateau(d, y, months):.4f}   (threshold chosen again in every fold)")
    print("-" * 66)
    print("  published:  a=2.36  b=0.36  R^2=0.60  LOMO=0.49 | plateau 2.61 K to d0=0.90, then +0.38, R^2=0.61, LOMO=0.49")


if __name__ == "__main__":
    main()
