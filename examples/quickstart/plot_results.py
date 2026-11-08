#!/usr/bin/env python3
"""Plot the quick-start result: training curves and T2 maps for one held-out hour (output/quickstart_t2.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
HOUR = 2  # 2008-07-15 12:00 UTC


def main():
    fields = np.load(OUTPUT / "fields_t2.npz")
    history = np.genfromtxt(OUTPUT / "checkpoints/history.csv", delimiter=",", names=True)
    truth, prediction, interpolated = (fields[k][HOUR] for k in ("truth", "prediction", "interpolated"))
    low, high = np.percentile(truth, [1, 99])

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), gridspec_kw={"width_ratios": [1.1, 1, 1, 1, 1]})
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set(xlabel="epoch", ylabel="loss", title="Training curves")
    axes[0].legend(frameon=False)
    for ax, field, title in zip(axes[1:4], (interpolated, prediction, truth), ("Interpolated input", "Quick-start model", "WRF 1 km")):
        image = ax.imshow(field, origin="lower", vmin=low, vmax=high, cmap="inferno")
        ax.set(title=f"{title}: T2", xticks=[], yticks=[])
        fig.colorbar(image, ax=ax, fraction=0.046, label="K")
    error = prediction - truth
    limit = max(abs(np.percentile(error, 1)), abs(np.percentile(error, 99)))
    image = axes[4].imshow(error, origin="lower", vmin=-limit, vmax=limit, cmap="RdBu_r")
    axes[4].set(title="Model - WRF", xticks=[], yticks=[])
    fig.colorbar(image, ax=axes[4], fraction=0.046, label="K")
    fig.tight_layout()
    fig.savefig(OUTPUT / "quickstart_t2.png", dpi=110)


if __name__ == "__main__":
    main()
