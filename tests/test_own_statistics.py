"""Standardization with a configuration's own statistics: the maps and the wrapper must be exact inverses."""
import json

import numpy as np
import torch

import own_statistics


def test_maps_standardize_the_chosen_samples_to_zero_mean_and_unit_spread(example_dir):
    files = sorted((example_dir / "input/training_preprocessed").glob("sample_*.npz"))[:6]
    maps = own_statistics.affine_maps(files, example_dir / "input/inference_info", rh_at_air_temperature=False, stride=1)
    a, b = np.asarray(maps["output"]["a"])[:, None, None], np.asarray(maps["output"]["b"])[:, None, None]
    t2 = np.concatenate([(np.load(f)["output"] * a + b)[40].ravel() for f in files])
    assert abs(t2.mean()) < 1e-3 and abs(t2.std() - 1.0) < 1e-3
    shared = json.loads((example_dir / "input/inference_info/normalization_params.json").read_text())["normalization_params"]
    assert maps["stats"]["input"]["static_HGT_M"]["mean"] == shared["input"]["static_HGT_M"]["mean"]


def test_wrapper_returns_fields_in_the_shared_standardization(example_dir):
    files = sorted((example_dir / "input/training_preprocessed").glob("sample_*.npz"))[:4]
    maps = own_statistics.affine_maps(files, example_dir / "input/inference_info", rh_at_air_temperature=True, stride=1)

    class Echo(torch.nn.Module):          # a "model" that returns the first 42 channels of its input
        def forward(self, x):
            return x[:, :42]

    x = torch.randn(1, 53, 8, 8)
    y = own_statistics.Rescaled(Echo(), maps, "cpu")(x)
    a_in, b_in = torch.tensor(maps["input"]["a"])[None, :42, None, None], torch.tensor(maps["input"]["b"])[None, :42, None, None]
    a_out, b_out = torch.tensor(maps["output"]["a"])[None, :, None, None], torch.tensor(maps["output"]["b"])[None, :, None, None]
    assert torch.allclose(y, ((x[:, :42] * a_in + b_in) - b_out) / a_out, atol=1e-5)
