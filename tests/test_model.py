"""Shape, gradient and size checks for the CASPER network."""
import copy

import pytest
import torch

from model import WRFUNet

INPUT_CHANNELS, OUTPUT_CHANNELS = 53, 42
PAPER_PARAMETERS = 625_717_802


def test_forward_keeps_grid_and_gives_42_channels(tiny_config):
    model = WRFUNet(tiny_config).eval()
    with torch.no_grad():
        output = model(torch.zeros(1, INPUT_CHANNELS, 64, 64))
    assert output.shape == (1, OUTPUT_CHANNELS, 64, 64)


@pytest.mark.parametrize("grid", [(50, 58), (63, 65), (91, 98)])
def test_forward_handles_grids_not_divisible_by_the_downsampling_factor(tiny_config, grid):
    model = WRFUNet(tiny_config).eval()
    with torch.no_grad():
        output = model(torch.zeros(1, INPUT_CHANNELS, *grid))
    assert output.shape[-2:] == grid


def test_static_channels_can_be_left_out(tiny_config):
    tiny_config["model"]["use_static_features"] = False
    model = WRFUNet(tiny_config).eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 51, 64, 64))
    assert output.shape == (1, OUTPUT_CHANNELS, 64, 64)


def test_loss_backpropagates_to_every_parameter(tiny_config):
    model = WRFUNet(tiny_config)
    output = model(torch.randn(2, INPUT_CHANNELS, 64, 64))
    loss = model.compute_loss(output, torch.randn(2, OUTPUT_CHANNELS, 64, 64))["total"]
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_paper_configuration_has_the_published_parameter_count(paper_config, example_dir):
    """Built without allocating memory. A change here means config.yaml or the architecture no longer matches the paper."""
    config = copy.deepcopy(paper_config)
    config["data"]["paths"]["processed"] = str(example_dir / "input")      # statistics of the structural prior
    with torch.device("meta"):
        model = WRFUNet(config)
    assert sum(p.numel() for p in model.parameters()) == PAPER_PARAMETERS


def test_output_equals_the_structural_prior_before_training(tiny_config, example_dir):
    """The output projection starts at zero, so an untrained model returns the prior computed from its input."""
    import json
    import numpy as np
    model = WRFUNet(tiny_config).eval()
    with np.load(sorted((example_dir / "input/test_typical_preprocessed").glob("sample_*.npz"))[0]) as sample:
        x = torch.from_numpy(sample["input"].astype(np.float32))[None]
    with torch.no_grad():
        output = model(x)
    assert torch.allclose(output, model._residual_prior(x), atol=1e-6)
    norm = json.loads((example_dir / "input/inference_info/normalization_params.json").read_text())["normalization_params"]
    surface_temperature = x[0, 20] * norm["input"]["T"]["std"] + norm["input"]["T"]["mean"]
    t2 = output[0, 40] * norm["output"]["T2"]["std"] + norm["output"]["T2"]["mean"]
    assert torch.allclose(t2, surface_temperature, atol=1e-3)


def test_without_the_prior_the_network_predicts_the_field_itself(tiny_config):
    tiny_config["model"]["residual_skip"] = False
    model = WRFUNet(tiny_config).eval()
    assert not model.residual_skip
    with torch.no_grad():
        assert model(torch.zeros(1, INPUT_CHANNELS, 64, 64)).shape == (1, OUTPUT_CHANNELS, 64, 64)
