"""Grid handling for domains that differ in size from the training domain."""
import torch

from adaptive_spatial import AdaptiveSpatialTransform


class Identity(torch.nn.Module):
    def forward(self, x):
        return x


def test_matching_grid_is_a_pass_through():
    transform = AdaptiveSpatialTransform((64, 64), (64, 64))
    x = torch.randn(1, 3, 64, 64)
    assert torch.equal(transform.process_with_model(x, Identity()), x)


def test_smaller_grid_keeps_shape():
    transform = AdaptiveSpatialTransform((128, 128), (96, 104), safety_crop=0)
    assert transform.process_with_model(torch.randn(1, 3, 96, 104), Identity()).shape == (1, 3, 96, 104)


def test_padding_with_an_identity_model_returns_the_input():
    transform = AdaptiveSpatialTransform((128, 128), (96, 104), safety_crop=0)
    x = torch.randn(1, 3, 96, 104)
    assert torch.allclose(transform.process_with_model(x, Identity()), x, atol=1e-6)
