"""Loss terms checked against values known in closed form."""
import pytest
import torch

from model import LocalPatchLoss, MBCLoss, MultiScaleStructuralLoss, SpatialGradientLoss, WRFUNet


def ramp(height=32, width=32, slope_x=0.25, slope_y=0.0):
    y, x = torch.meshgrid(torch.arange(height).float(), torch.arange(width).float(), indexing="ij")
    return (slope_x * x + slope_y * y)[None, None]


def test_sobel_recovers_the_slope_of_a_linear_field(tiny_config):
    """Analytical case: for f = a x + b y the normalized Sobel gradients are a and b away from the boundary."""
    loss = SpatialGradientLoss(tiny_config)
    grad_x, grad_y, magnitude = loss.compute_gradients_chunked(ramp(slope_x=0.25, slope_y=-0.5))
    inner = lambda field: field[..., 2:-2, 2:-2]
    assert torch.allclose(inner(grad_x), torch.tensor(0.25), atol=1e-6)
    assert torch.allclose(inner(grad_y), torch.tensor(-0.5), atol=1e-6)
    assert torch.allclose(inner(magnitude), torch.tensor((0.25**2 + 0.5**2) ** 0.5), atol=1e-4)


def test_gradient_loss_is_zero_for_identical_fields(tiny_config):
    field = torch.randn(1, 42, 32, 32)
    assert SpatialGradientLoss(tiny_config)(field, field.clone()).item() == pytest.approx(0.0, abs=1e-7)


def test_gradient_loss_ignores_a_uniform_offset(tiny_config):
    """A constant shift has no spatial gradient. Boundary pixels are excluded because Sobel zero-pads there."""
    field = torch.randn(1, 42, 32, 32)
    loss = SpatialGradientLoss(tiny_config)
    grad_a = loss.compute_gradients_chunked(field)[0][..., 2:-2, 2:-2]
    grad_b = loss.compute_gradients_chunked(field + 3.0)[0][..., 2:-2, 2:-2]
    assert torch.allclose(grad_a, grad_b, atol=1e-5)


def test_ssim_loss_is_zero_for_identical_fields(tiny_config):
    field = torch.randn(1, 42, 64, 64)
    assert MultiScaleStructuralLoss(tiny_config)(field, field.clone()).item() == pytest.approx(0.0, abs=1e-3)


def test_patch_loss_is_zero_for_a_perfect_prediction(tiny_config):
    field = torch.randn(1, 42, 64, 64)
    assert LocalPatchLoss(tiny_config)(field, field.clone()).item() == pytest.approx(0.0, abs=1e-4)


def test_patch_loss_is_large_for_an_unrelated_prediction(tiny_config):
    assert LocalPatchLoss(tiny_config)(torch.randn(1, 42, 64, 64), torch.randn(1, 42, 64, 64)).item() > 0.5


def test_errors_in_a_loss_term_are_raised(tiny_config, monkeypatch):
    model = WRFUNet(tiny_config)
    field = torch.zeros(1, 42, 64, 64)

    def fail(*args, **kwargs):
        raise ValueError("failure inside a loss term")

    monkeypatch.setattr(model.patch_loss, "extract_patches", fail)
    with pytest.raises(ValueError):
        model.compute_loss(field, field)


def test_mbc_loss_is_small_for_identical_fields_and_larger_for_a_biased_one(tiny_config):
    field = torch.randn(1, 42, 64, 64)
    loss = MBCLoss(tiny_config)
    assert loss(field, field.clone()).item() < loss(field + 2.0, field).item()


def test_total_loss_is_the_documented_weighted_sum(tiny_config):
    model = WRFUNet(tiny_config)
    prediction, target = torch.randn(1, 42, 64, 64), torch.randn(1, 42, 64, 64)
    torch.manual_seed(0)
    parts = model.compute_loss(prediction, target)
    weights = tiny_config["model"]["loss"]
    expected = (weights["mse_weight"] * parts["mse"] + weights["gradient_weight"] * parts["gradient"]
                + weights["multiscale_weight"] * parts["multiscale"] + weights["patch_weight"] * parts["patch"]
                + weights["mbc_weight"] * parts["mbc"])
    assert parts["total"].item() == pytest.approx(expected.item(), rel=1e-5)


def test_l1_term_equals_a_known_offset(tiny_config):
    model = WRFUNet(tiny_config)
    target = torch.zeros(1, 42, 64, 64)
    assert model.compute_loss(target + 0.5, target)["mse"].item() == pytest.approx(0.5, abs=1e-6)
