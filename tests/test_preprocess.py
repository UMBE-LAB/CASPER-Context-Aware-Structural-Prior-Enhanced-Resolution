"""Preprocessing conventions, on small synthetic WRF and WPS files."""
import numpy as np
import pytest
import xarray as xr

import preprocess


@pytest.fixture()
def wrf_file(tmp_path):
    ny, nx, nz = 4, 5, 3
    path = tmp_path / "wrfout.nc"
    xr.Dataset({
        "T": (("Time", "z", "y", "x"), np.full((1, nz, ny, nx), 10.0, np.float32)),
        "U": (("Time", "z", "y", "xs"), np.tile(np.arange(nx + 1, dtype=np.float32), (1, nz, ny, 1))),
        "V": (("Time", "z", "ys", "x"), np.tile(np.arange(ny + 1, dtype=np.float32)[:, None], (1, nz, 1, nx))),
        "QVAPOR": (("Time", "z", "y", "x"), np.full((1, nz, ny, nx), 0.005, np.float32)),
        "P": (("Time", "z", "y", "x"), np.zeros((1, nz, ny, nx), np.float32)),
        "PB": (("Time", "z", "y", "x"), np.full((1, nz, ny, nx), 90000.0, np.float32)),
        "T2": (("Time", "y", "x"), np.full((1, ny, nx), 295.0, np.float32)),
    }).to_netcdf(path)
    return path


def load(path, name, is_3d=True):
    return preprocess.load_variable_from_file(path, name, is_3d, is_output=True).squeeze()


def test_wrf_T_target_is_potential_temperature(wrf_file):
    """Convention: the 3-D "T" target is theta = T perturbation + 300 K, not air temperature."""
    assert load(wrf_file, "T") == pytest.approx(310.0)


def test_staggered_winds_are_averaged_to_mass_points(wrf_file):
    u, v = load(wrf_file, "U"), load(wrf_file, "V")
    assert u.shape[-2:] == v.shape[-2:] == (4, 5)
    assert u[0, 0, :] == pytest.approx([0.5, 1.5, 2.5, 3.5, 4.5])
    assert v[0, :, 0] == pytest.approx([0.5, 1.5, 2.5, 3.5])


def test_surface_field_is_read_unchanged(wrf_file):
    assert load(wrf_file, "T2", is_3d=False) == pytest.approx(295.0)


def test_rh_target_is_computed_at_air_temperature(wrf_file):
    """Analytical case: air temperature from theta and pressure, Bolton saturation vapour pressure."""
    pressure, mixing_ratio = 90000.0, 0.005
    temperature = 310.0 * (pressure / 100000.0) ** (2.0 / 7.0)
    e = mixing_ratio * pressure / (0.622 + mixing_ratio)
    es = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    assert load(wrf_file, "RH") == pytest.approx(100 * e / es, rel=1e-4)


def test_vertical_interpolation_is_exact_for_a_linear_profile():
    """Analytical case: linear interpolation reproduces a linear profile exactly."""
    input_levels, output_levels = np.linspace(0, 1, 6), np.linspace(0, 1, 4)
    field = np.ones((2, 3))[None] * (2.0 + 5.0 * input_levels)[:, None, None]
    result = preprocess.interpolate_to_output_levels(field, "T", True, input_levels, output_levels, 6, 4)
    assert result.shape == (4, 2, 3)
    assert result[:, 0, 0] == pytest.approx(2.0 + 5.0 * output_levels)


def test_two_dimensional_fields_gain_a_level_axis():
    result = preprocess.interpolate_to_output_levels(np.zeros((2, 3)), "T2", False, None, None, 1, 1)
    assert result.shape == (1, 2, 3)


def test_outlier_handling_applies_the_configured_bounds():
    bounds = {"bounds": {"RH": [0, 100]}}
    assert preprocess.handle_outliers(np.array([[-5.0, 50.0, 120.0]]), "RH", bounds).tolist() == [[0.0, 50.0, 100.0]]


def test_outlier_handling_fills_missing_values():
    filled = preprocess.handle_outliers(np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]]), "T2", {"bounds": {}})
    assert filled.tolist() == [[1.0, 2.0], [1.0, 3.0], [4.0, 5.0]]
