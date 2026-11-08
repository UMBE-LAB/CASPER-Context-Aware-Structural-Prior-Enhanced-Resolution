"""The normalization bridge must be exact: a mismatch shows up as a temperature offset of several kelvin."""
import json

import pytest
import torch

from norm_bridge import IN_LAYOUT, OUT_LAYOUT, NormBridge


def write_norm(path, shift):
    def section(layout, base):
        return {key: {"mean": base + i * 10.0 + shift, "std": 2.0 + i + shift / 10.0} for i, (key, _, _) in enumerate(layout)}
    path.write_text(json.dumps({"normalization_params": {"input": section(IN_LAYOUT, 1.0), "output": section(OUT_LAYOUT, 5.0)}}))
    return str(path)


@pytest.fixture()
def norm_files(tmp_path):
    return write_norm(tmp_path / "data.json", 0.0), write_norm(tmp_path / "model.json", 3.0)


def test_same_statistics_give_the_identity(norm_files):
    bridge = NormBridge(norm_files[0], norm_files[0])
    x, y = torch.randn(2, 53, 8, 8), torch.randn(2, 42, 8, 8)
    assert torch.allclose(bridge.input_data_to_model(x), x, atol=1e-5)
    assert torch.allclose(bridge.output_model_to_data(y), y, atol=1e-5)


def test_physical_values_are_preserved_across_normalizations(norm_files):
    data_norm, model_norm = norm_files
    forward, backward = NormBridge(data_norm, model_norm), NormBridge(model_norm, data_norm)
    y_model = torch.randn(2, 42, 8, 8)
    y_data = forward.output_model_to_data(y_model)
    assert torch.allclose(forward.output_model_to_raw(y_model), forward.output_data_to_raw(y_data), atol=1e-4)
    assert torch.allclose(backward.output_model_to_data(y_data), y_model, atol=1e-4)


def test_static_channels_are_passed_through_unchanged(norm_files):
    bridge = NormBridge(*norm_files)
    x = torch.randn(1, 53, 8, 8)
    converted = bridge.input_data_to_model(x)
    assert torch.allclose(converted[:, 51:], x[:, 51:], atol=1e-6)
    assert not torch.allclose(converted[:, :51], x[:, :51], atol=1e-3)


def test_channel_layout_matches_the_documentation():
    assert sum(n for _, _, n in IN_LAYOUT) == 53 and sum(n for _, _, n in OUT_LAYOUT) == 42
    assert OUT_LAYOUT[-2:] == [("T2", 40, 1), ("TSK", 41, 1)]
