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


def test_paper_configuration_has_the_published_parameter_count(paper_config):
    """Built without allocating memory. A change here means config.yaml or the architecture no longer matches the paper."""
    with torch.device("meta"):
        model = WRFUNet(copy.deepcopy(paper_config))
    assert sum(p.numel() for p in model.parameters()) == PAPER_PARAMETERS
