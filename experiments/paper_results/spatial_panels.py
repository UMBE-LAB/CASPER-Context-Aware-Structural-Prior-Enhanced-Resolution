"""
Shared spatial-panel styling so the spatial-maps figure (Fig 5) and the transfer figure (Fig 8) are
visually coherent: identical per-variable diverging colormaps, identical clean per-row colorbars
(a dedicated, explicitly-positioned axis to the right of the last panel — no overlap), and identical
RMSE/bias annotation boxes.

Colorbars MUST be added AFTER the subplot positions are final (call fig.subplots_adjust first), because
row_colorbar reads each row's last-panel position.
"""
import matplotlib.pyplot as plt

# per-variable diverging colormaps + display unit (matches Fig 5)
VAR_STYLE = {
    "T970":  ("RdYlBu_r", "°C"),
    "U970":  ("PuOr_r",   "m s$^{-1}$"),
    "V970":  ("PuOr_r",   "m s$^{-1}$"),
    "RH970": ("BrBG",     "%"),
    "T2":    ("RdYlBu_r", "°C"),
    "TSK":   ("RdYlBu_r", "°C"),
}


def row_colorbar(fig, last_ax, im, unit):
    """A slim colorbar to the right of a row's last panel, spanning the FULL panel height (same height
    as the plots). Rows stay separated by the subplot hspace, so full-height bars still never collide."""
    pos = last_ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.010, pos.y0, 0.010, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(unit, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    return cb


def metric_box(ax, rmse, bias):
    ax.text(0.035, 0.045, f"RMSE {rmse:.2f}\nbias {bias:+.2f}", transform=ax.transAxes,
            fontsize=7.8, fontweight="bold", va="bottom", color="0.1",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="0.6", alpha=0.82))
