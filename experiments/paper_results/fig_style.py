"""Shared matplotlib style so every paper figure uses ONE coherent font and consistent sizing,
matching the Times New Roman manuscript. Import and call apply() at the top of each figure script:

    try:
        import fig_style; fig_style.apply()
    except Exception:
        pass

A copy lives in both gan_comparison/ and experiments/databudget/ (or on sys.path) so all scripts find it.
"""
import matplotlib as mpl
from matplotlib import font_manager

_PREFERRED = ["Times New Roman", "Nimbus Roman", "Nimbus Roman No9 L", "Liberation Serif", "DejaVu Serif"]


def pick_serif():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in _PREFERRED:
        if name in have:
            return name
    return "DejaVu Serif"


def apply():
    serif = pick_serif()
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [serif] + _PREFERRED,
        "mathtext.fontset": "dejavuserif" if serif == "DejaVu Serif" else "stix",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": True,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
        "axes.linewidth": 0.9,
        "savefig.dpi": 200,
    })
    return serif


if __name__ == "__main__":
    print("resolved serif:", apply())
