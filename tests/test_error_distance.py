"""The error-distance relation: statistics on known answers, and the published fit when its data are available."""
import importlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fit_error_distance as fit


def synthetic_pairs(noise=0.0):
    rng = np.random.default_rng(1)
    months = np.repeat(np.arange(8), 14)
    d = rng.uniform(0.2, 2.5, months.size)
    return d, 2.36 + 0.36 * d + noise * rng.standard_normal(months.size), months


def test_ols_recovers_an_exact_line():
    d, y, _ = synthetic_pairs()
    a, b, r2 = fit.ols(d, y)
    assert (a, b, r2) == pytest.approx((2.36, 0.36, 1.0), abs=1e-9)


def test_leave_one_month_out_is_perfect_for_an_exact_line():
    d, y, months = synthetic_pairs()
    assert fit.lomo_r2(d, y, months) == pytest.approx(1.0, abs=1e-9)


def test_bootstrap_interval_contains_the_true_slope():
    d, y, months = synthetic_pairs(noise=0.05)
    low, high, _ = fit.month_block_bootstrap_slope_ci(d, y, months, n_boot=500, seed=0)
    assert low < 0.36 < high


def test_plateau_fit_recovers_a_known_threshold():
    rng = np.random.default_rng(2)
    months = np.repeat(np.arange(8), 14)
    d = rng.uniform(0.0, 6.0, months.size)
    y = 2.6 + 0.4 * np.maximum(d - 0.9, 0.0)
    d0, floor, slope, r2 = fit.plateau(d, y)
    assert (d0, floor, slope, r2) == pytest.approx((0.9, 2.6, 0.4, 1.0), abs=1e-6)
    assert fit.lomo_r2_plateau(d, y, months) == pytest.approx(1.0, abs=1e-6)


def test_centre_distance_on_a_hand_computed_case(tmp_path, monkeypatch):
    """Training cloud T2 = {-1, 1}, RH = {-2, 2}: means 0, standard deviations 1 and 2.
    A target cloud centred at (3, 4) therefore lies at sqrt(3^2 + 2^2) = sqrt(13) in the training z-space."""
    frame = pd.DataFrame({"kind": ["month"] * 4, "mkey": ["200001", "200001", "200002", "200002"],
                          "T2": [-1.0, 1.0, 3.0, 3.0], "RH": [-2.0, 2.0, 4.0, 4.0]})
    csv = tmp_path / "features.csv"
    frame.to_csv(csv, index=False)
    monkeypatch.setenv("CASPER_FEATURES", str(csv))
    import similarity_metrics
    metrics = importlib.reload(similarity_metrics).all_metrics(["200001"], "200002")
    assert metrics["center"] == pytest.approx(np.sqrt(13.0), abs=1e-5)
    assert metrics["edge_frac"] == 1.0


PUBLISHED_CSV = os.environ.get("CASPER_HELDOUT_CSV", str(Path(fit.__file__).parent / "heldout_validation.csv"))


@pytest.mark.skipif(not Path(PUBLISHED_CSV).exists(), reason="heldout_validation.csv not available (it is in the data archive)")
def test_published_error_distance_relation():
    """Regression on the paper's numbers: RMSE = 2.36 + 0.36 d, R2 0.60, leave-one-month-out R2 0.49; plateau 2.61 K to d = 0.90."""
    frame = pd.read_csv(PUBLISHED_CSV)
    d, y, months = frame["d_center_std"].to_numpy(), frame["rmse_T2_K"].to_numpy(), frame["eval_month"].astype(str).to_numpy()
    a, b, r2 = fit.ols(d, y)
    assert len(frame) == 112
    assert (round(a, 2), round(b, 2), round(r2, 2)) == (2.36, 0.36, 0.60)
    assert round(fit.lomo_r2(d, y, months), 2) == 0.49
    d0, floor, slope, r2_plateau = fit.plateau(d, y)
    assert (round(d0, 2), round(floor, 2), round(slope, 2), round(r2_plateau, 2)) == (0.90, 2.61, 0.38, 0.61)
    assert round(fit.lomo_r2_plateau(d, y, months), 2) == 0.49
