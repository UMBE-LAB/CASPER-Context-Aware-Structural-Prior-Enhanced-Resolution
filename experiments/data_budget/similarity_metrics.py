"""
Shared distance definitions for the error-distance relation.

All metrics are computed in per-axis z-space using the TRAINING cloud's mean/std. Each point of a
cloud is one sample's domain-mean (2 m temperature, surface relative humidity), read from
features.csv (see similarity_features.py).

    center      ||(mean_target - mean_train) / sd_train||   standardized-Euclidean centre distance.
                This is the distance of the paper's relation (column d_center_std).
    edge_mean   mean over target samples of the distance beyond the training per-axis support box
                (0 inside)
    edge_p90    same, 90th percentile
    edge_frac   fraction of target samples outside the support box
    knn1_mean / knn2_mean   mean distance to the 1 / 2 nearest training samples

The centre distance is the one to use when deciding which months to simulate for training a model
from scratch. For choosing samples to add when fine-tuning an existing model, the edge distance is
the more informative quantity.

Paths: features.csv is read from this directory unless CASPER_FEATURES points elsewhere; model
directories built by make_experiment.py are looked up under CASPER_EXPERIMENTS (default: here).
"""
from pathlib import Path
import glob, os
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy import stats

HERE = Path(__file__).resolve().parent
DB = Path(os.environ.get("CASPER_EXPERIMENTS", HERE))
_feat = pd.read_csv(os.environ.get("CASPER_FEATURES", HERE / "features.csv"))
_mr = _feat[_feat.kind == "month"].copy(); _mr["mkey"] = _mr.mkey.astype(str)
CLOUD = {mk: g[["T2", "RH"]].values for mk, g in _mr.groupby("mkey")}
DEFAULT_METRIC = "center"


def train_months(model):
    """The months a data-budget model was actually trained on (read from its symlinked samples)."""
    return sorted({os.path.basename(f)[7:13]
                   for f in glob.glob(str(DB / model / "training_preprocessed" / "sample_*.npz"))})


def all_metrics(tm, eval_month):
    """Every candidate distance between a training month-set and an eval month, in training z-space."""
    tr = np.vstack([CLOUD[m] for m in tm])
    tgt = CLOUD[str(eval_month)]
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    Z, V = (tr - mu) / sd, (tgt - mu) / sd
    lo, hi = Z.min(0), Z.max(0)
    beyond = np.sqrt((np.maximum(np.maximum(lo - V, V - hi), 0.0) ** 2).sum(1))
    d1, _ = cKDTree(Z).query(V, k=1)
    d2, _ = cKDTree(Z).query(V, k=2)
    return {"center": float(np.sqrt((V.mean(0) ** 2).sum())),
            "edge_mean": float(beyond.mean()),
            "edge_p90": float(np.percentile(beyond, 90)),
            "edge_frac": float((beyond > 0).mean()),
            "knn1_mean": float(d1.mean()),
            "knn2_mean": float(d2.mean(1).mean())}


def dist(tm, eval_month, metric=DEFAULT_METRIC):
    return all_metrics(tm, eval_month)[metric]


def label(metric=DEFAULT_METRIC):
    return {"edge_mean": "distance beyond the training support  $d_{\\mathrm{edge}}$",
            "edge_p90": "distance beyond the training support (p90)  $d_{\\mathrm{edge}}$",
            "center": "distance to the training centre  $d_{\\mathrm{centre}}$",
            "knn1_mean": "distance to nearest training sample  $d_{\\mathrm{1NN}}$",
            "knn2_mean": "distance to 2 nearest training samples  $d_{\\mathrm{2NN}}$",
            }.get(metric, metric) + "   ($T_2$–RH, z-scored)"


def fit_with_loo(d, y, months):
    """OLS fit + leave-one-MONTH-out CV R^2. Month-blocked because the pairs come from only 8
    climate states, so a plain R^2 badly overstates how well the relation predicts a NEW month."""
    d, y, months = np.asarray(d), np.asarray(y), np.asarray(months)
    b, a = np.polyfit(d, y, 1); yh = a + b * d
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - yh) ** 2) / sst
    pred = np.empty_like(y, dtype=float)
    pi = np.empty_like(y, dtype=float)          # per-point 90% PREDICTION interval half-width
    for mo in np.unique(months):
        m = months == mo
        dt, yt = d[~m], y[~m]
        bb, aa = np.polyfit(dt, yt, 1)
        pred[m] = aa + bb * d[m]
        # the interval the relation itself quotes for a NEW observation at this distance, from the
        # month-held-out fit -- so it can be checked against what actually happened (calibration)
        nt = len(dt); st = np.sqrt(np.sum((yt - (aa + bb * dt)) ** 2) / (nt - 2))
        Sxxt = np.sum((dt - dt.mean()) ** 2)
        pi[m] = stats.t.ppf(0.95, nt - 2) * st * np.sqrt(1 + 1 / nt + (d[m] - dt.mean()) ** 2 / Sxxt)
    loo = 1 - np.sum((y - pred) ** 2) / sst
    resid_sd = np.sqrt(np.sum((y - yh) ** 2) / (len(d) - 2))
    return dict(a=a, b=b, r2=r2, loo=loo, s=resid_sd, pred_loo=pred, pi_loo=pi,
                coverage=float(np.mean(np.abs(y - pred) <= pi)),
                dbar=d.mean(), Sxx=np.sum((d - d.mean()) ** 2), n=len(d))
