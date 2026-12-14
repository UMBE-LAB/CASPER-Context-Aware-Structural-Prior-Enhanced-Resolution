"""Relative humidity at air temperature, derived from the processed humidity variable."""
import numpy as np
import pytest

import humidity


@pytest.fixture()
def constants(example_dir):
    return humidity.load(example_dir / "input/inference_info")


@pytest.fixture()
def sample(example_dir):
    with np.load(sorted((example_dir / "input/training_preprocessed").glob("sample_*.npz"))[0]) as data:
        return data["input"].astype(np.float32), data["output"].astype(np.float32)


def test_saturation_vapour_pressure_at_the_freezing_point():
    assert humidity.saturation_vapour_pressure(273.15) == pytest.approx(6.112)


def test_level_pressure_decreases_upward_from_the_surface(constants):
    pressure = humidity.level_pressure(constants, np.full(constants["ratio"].shape, 1.0e5))
    assert pressure.shape == (10,) + constants["ratio"].shape
    assert np.all(np.diff(pressure, axis=0) < 0)
    assert pressure[-1].mean() == pytest.approx(constants["p_top"], rel=0.1)
    assert np.allclose(pressure[0], constants["ratio"] * 1.0e5, rtol=0.01)


def test_derived_humidity_is_a_percentage_and_changes_only_the_humidity_channels(constants, sample):
    inputs, outputs = sample
    rh = humidity.relative_humidity(constants, inputs, outputs)
    assert rh.shape == (10,) + outputs.shape[1:] and rh.min() >= 0.0 and rh.max() <= 100.0
    derived = humidity.derive_target(constants, inputs, outputs)
    other = np.r_[0:30, 40:42]
    assert np.array_equal(derived[other], outputs[other])
    assert derived.dtype == outputs.dtype and not np.allclose(derived[30:40], outputs[30:40])


def test_humidity_at_air_temperature_is_not_below_the_stored_variable(constants, sample):
    """Air temperature is below potential temperature where pressure is below 1000 hPa, so saturation is reached sooner."""
    inputs, outputs = sample
    norm = constants["norm"]["output"]["RH"]
    stored = np.clip(outputs[30:40].astype(np.float64) * norm["std"] + norm["mean"], 0.0, 100.0)
    rh = humidity.relative_humidity(constants, inputs, outputs)
    pressure = humidity.level_pressure(constants, inputs[50].astype(np.float64) * constants["norm"]["input"]["PSFC"]["std"] + constants["norm"]["input"]["PSFC"]["mean"])
    aloft = pressure < 1.0e5
    assert np.all(rh[aloft] >= stored[aloft] - 1e-6)
