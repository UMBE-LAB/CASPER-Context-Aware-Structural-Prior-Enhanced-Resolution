"""
Figure 8 — power spectral density for the six predicted variables, eight-month matched budget.
Restyled to match the original evaluate_multiple.py figure: the WRF target is a black solid line, each
baseline a dashed coloured line, with the per-panel "Spectral Error" box (relative L2 error in log-space,
lower is better) and shaded mesoscale (10-100 km) and fine-scale (1-10 km) bands. Spectra are the mean
isotropic radial power spectrum over the typical test split (gan_comparison/spectra_all5.npz); spectral
errors are read from table1_all5.json. No GPU needed.

Reviewer request (T. Potsis): the y axis is premultiplied and variance-normalized, k*S(k)/sigma^2, so the
six panels share one dimensionless axis and the k^-5/3 slope is flattened enough for the curves to
separate. sigma^2 is the RESOLVED VARIANCE OF THE WRF TARGET, sum_k>=1 S_WRF(k), and the SAME constant
divides every curve in a panel -- normalizing each curve by its own variance would cancel exactly the
variance deficit this figure exists to show. Because the constant is shared, the log-space spectral
error is unchanged by the normalization and the annotated values are identical to before.

Writes figures/08_power_spectra.png .
"""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import fig_style; fig_style.apply()
except Exception:
    pass

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
NPZ = REPO / "gan_comparison/spectra_all5.npz"
JSON = REPO / "gan_comparison/table1_all5.json"
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--split", default="test_typical")
SPLIT = _ap.parse_args().split
SUF = "" if SPLIT == "test_typical" else "_" + SPLIT.replace("test_", "")
DOMAIN_KM = 376.0                     # ~mean of the 363x390 km domain, for the wavenumber->wavelength bands
VARS = [("T2", "2 m temperature"), ("TSK", "skin temperature"), ("T3D", "temperature (970-105 hPa)"),
        ("RH", "relative humidity"), ("U", "zonal wind"), ("V", "meridional wind")]
# (key in npz/json, colour, label, linestyle, lw) — WRF solid black, baselines dashed, CASPER solid red
SERIES = [("WRF", "k", "WRF target", "-", 2.4),
          ("Quadratic", "#1f77b4", "Quadratic", "--", 1.4),
          ("RF", "#ff7f0e", "Random Forest", "--", 1.4),
          ("UNet-L1", "#2ca02c", "U-Net L1", "--", 1.5),
          ("GAN", "#9467bd", "GAN", "--", 1.5),
          ("CASPER", "#d62728", "CASPER", "-", 1.9)]

d = np.load(NPZ)
res = json.load(open(JSON))
se = res[SPLIT].get("spectral_error", {})

fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
for ax, (vk, vlabel) in zip(axes.ravel(), VARS):
    ref = d[f"{SPLIT}__WRF__{vk}"]
    s2 = float(ref[np.arange(len(ref)) >= 1].sum())      # resolved variance of the target
    for skey, col, slab, ls, lw in SERIES:
        key = f"{SPLIT}__{skey}__{vk}"
        if key not in d.files:
            continue
        P = d[key]; k = np.arange(len(P)); m = k >= 1
        ax.loglog(k[m], k[m] * P[m] / s2, color=col, ls=ls, lw=lw, label=slab,
                  alpha=0.9 if skey != "WRF" else 1.0, zorder=3)
    ax.set_title(vlabel, fontweight="bold")
    ax.set_xlabel("Wavenumber"); ax.set_ylabel(r"$k\,S(k)\,/\,\sigma^{2}_{\mathrm{WRF}}$")
    ax.grid(alpha=0.3, which="both")
    # per-panel spectral-error box (mean over the typical test set; matches Table 1 and the text)
    if se:
        lines = "\n".join(f"{slab}: {se[skey][vk]:.3f}"
                          for skey, _, slab, _, _ in SERIES if skey in se and vk in se.get(skey, {}))
        ax.text(0.03, 0.03, "Spectral Error:\n" + lines, transform=ax.transAxes, va="bottom",
                fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.85))
axes.ravel()[0].legend(fontsize=8.6, framealpha=0.9, loc="best")
fig.suptitle("Premultiplied, variance-normalized power spectra by variable — CASPER recovers the "
             f"fine-scale variance the baselines miss ({SPLIT.replace('test_', '')} test set, mean over samples)",
             fontweight="bold")
fig.tight_layout(rect=[0, 0.0, 1, 0.97])
out = REPO / f"figures/08_power_spectra{SUF}.png"
fig.savefig(out, dpi=185); plt.close(fig)
print(f"wrote {out}")
