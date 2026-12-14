"""Relative humidity with respect to saturation over water at air temperature.

The humidity variable of the processed fields is referred to the saturation vapour pressure at potential temperature
(docs/input_output.md). With `data.rh_at_air_temperature: true` the target is expressed, when a sample is loaded, with
respect to saturation at the air temperature of each level:

    RH = RH_stored * e_s(theta) / e_s(T),        T = theta * (p / p0)^kappa

theta is the potential-temperature target at the same level and p the pressure of the level. The ten output levels are
positions evenly spaced over the index of the 39 mass levels of WRF, so their pressure follows from the hybrid vertical
coordinate (C3H, C4H, P_TOP) and the surface pressure. The surface pressure is the input surface pressure multiplied by
a map of the ratio between the simulated and the input surface pressure.

Files read from <processed>/inference_info/:
    normalization_params.json   statistics of the processed fields
    level_pressure.npz          c3h, c4h (39 mass levels), p_top (Pa), ratio (H x W)
    rh_statistics.json          mean and standard deviation (%) of the derived relative humidity, used to standardize it

`tools/make_level_pressure.py` writes the two last files for a new domain.
"""
import json
from pathlib import Path

import numpy as np

KAPPA = 0.2857
P0 = 1.0e5
N_LEVELS = 10
RH_CHANNELS = slice(30, 40)      # relative humidity in the 42 output channels
THETA_CHANNELS = slice(0, 10)    # potential temperature in the 42 output channels
PSFC_CHANNEL = 50                # surface pressure in the input channels
_CACHE = {}


def saturation_vapour_pressure(temperature):
    """Saturation vapour pressure over water (hPa) at a temperature in K (Bolton, 1980)."""
    return 6.112 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))


def load(info_dir):
    """Constants of one preprocessed dataset, read once from its inference_info directory."""
    key = str(Path(info_dir).resolve())
    if key not in _CACHE:
        info = Path(info_dir)
        cal = np.load(info / "level_pressure.npz")
        n_mass = cal["c3h"].shape[0]
        idx = np.interp(np.linspace(0, 1, N_LEVELS), np.linspace(0, 1, n_mass), np.arange(n_mass))
        k0 = np.floor(idx).astype(int); k1 = np.minimum(k0 + 1, n_mass - 1); w = idx - k0
        _CACHE[key] = {
            "a": (cal["c3h"][k0] * (1 - w) + cal["c3h"][k1] * w).astype(np.float64)[:, None, None],
            "b": (cal["c4h"][k0] * (1 - w) + cal["c4h"][k1] * w).astype(np.float64)[:, None, None],
            "ratio": cal["ratio"].astype(np.float64),
            "p_top": float(cal["p_top"]),
            "norm": json.loads((info / "normalization_params.json").read_text())["normalization_params"],
            "stats": json.loads((info / "rh_statistics.json").read_text()),
        }
    return _CACHE[key]


def level_pressure(constants, surface_pressure):
    """Input surface pressure [H, W] (Pa) -> pressure at the ten output levels [10, H, W] (Pa)."""
    c = constants
    return c["a"] * (c["ratio"] * surface_pressure - c["p_top"]) + c["b"] + c["p_top"]


def relative_humidity(constants, inputs, outputs):
    """Standardized input [>= 51, H, W] and output [42, H, W] of one sample -> relative humidity (%) at air
    temperature on the ten output levels. `outputs` may be a target or a prediction of the processed humidity variable."""
    norm = constants["norm"]
    destandardize = lambda values, stat: values.astype(np.float64) * stat["std"] + stat["mean"]
    stored = destandardize(outputs[RH_CHANNELS], norm["output"]["RH"])
    theta = destandardize(outputs[THETA_CHANNELS], norm["output"]["T"])
    pressure = level_pressure(constants, destandardize(inputs[PSFC_CHANNEL], norm["input"]["PSFC"]))
    temperature = theta * (np.maximum(pressure, 1000.0) / P0) ** KAPPA
    ratio = saturation_vapour_pressure(theta) / saturation_vapour_pressure(temperature)
    return np.clip(np.maximum(stored, 0.0) * ratio, 0.0, 100.0)


def derive_target(constants, inputs, outputs):
    """Copy of a standardized target whose humidity channels hold the derived relative humidity, standardized with
    its own statistics."""
    stats = constants["stats"]
    derived = outputs.copy()
    derived[RH_CHANNELS] = ((relative_humidity(constants, inputs, outputs) - stats["mean"]) / stats["std"]).astype(outputs.dtype)
    return derived
