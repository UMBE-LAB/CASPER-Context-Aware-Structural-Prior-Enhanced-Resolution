"""Standardization with the statistics of a configuration's own training months.

Every data-budget configuration is standardized with the statistics of the full eight-month set, which are stored with
the preprocessed data. To test whether this choice matters, a configuration can be trained with the mean and standard
deviation of its own months instead (make_experiment.py --own_statistics). The samples on disk keep the shared
standardization; the affine maps computed here move them to the configuration's statistics when they are loaded
(data.norm_override) and `Rescaled` moves a trained model back to the shared standardization for scoring.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
INPUT_LAYOUT = [("U", 0, 10), ("V", 10, 10), ("T", 20, 10), ("RH", 30, 10), ("P", 40, 10), ("PSFC", 50, 1),
                ("static_LU_INDEX", 51, 1), ("static_HGT_M", 52, 1)]
OUTPUT_LAYOUT = [("T", 0, 10), ("U", 10, 10), ("V", 20, 10), ("RH", 30, 10), ("T2", 40, 1), ("TSK", 41, 1)]


def affine_maps(files, info_dir, rh_at_air_temperature=True, stride=12):
    """Mean and standard deviation of each variable over `files` (pooled over levels and grid cells, as the shared
    statistics are), and the per-channel maps  own = a * shared + b  for the 53 input and 42 output channels."""
    sys.path.insert(0, str(REPO))
    import humidity
    info = Path(info_dir)
    shared = json.loads((info / "normalization_params.json").read_text())["normalization_params"]
    constants = humidity.load(info) if rh_at_air_temperature else None
    reference = {"input": {k: (shared["input"][k]["mean"], shared["input"][k]["std"]) for k, _, _ in INPUT_LAYOUT},
                 "output": {k: (shared["output"][k]["mean"], shared["output"][k]["std"]) for k, _, _ in OUTPUT_LAYOUT}}
    if constants is not None:
        reference["output"]["RH"] = (constants["stats"]["mean"], constants["stats"]["std"])
    sums = {section: {k: [0.0, 0.0, 0] for k, _, _ in layout} for section, layout in (("input", INPUT_LAYOUT), ("output", OUTPUT_LAYOUT))}
    for path in list(files)[::stride]:
        with np.load(path) as sample:
            inputs, outputs = sample["input"], sample["output"]
        if constants is not None:
            outputs = humidity.derive_target(constants, inputs, outputs)
        for section, layout, values in (("input", INPUT_LAYOUT, inputs), ("output", OUTPUT_LAYOUT, outputs)):
            for key, first, count in layout:
                mean, std = reference[section][key]
                physical = values[first:first + count].astype(np.float64) * std + mean
                total = sums[section][key]; total[0] += physical.sum(); total[1] += (physical ** 2).sum(); total[2] += physical.size
    maps, stats = {}, {}
    for section, layout, channels in (("input", INPUT_LAYOUT, 53), ("output", OUTPUT_LAYOUT, 42)):
        a, b = np.ones(channels), np.zeros(channels); stats[section] = {}
        for key, first, count in layout:
            s1, s2, n = sums[section][key]; mean = s1 / n; std = float(np.sqrt(max(s2 / n - mean * mean, 1e-12)))
            if key.startswith("static_"):          # same domain: terrain and land use keep the shared statistics
                mean, std = reference[section][key]
            stats[section][key] = {"mean": float(mean), "std": float(std)}
            a[first:first + count] = reference[section][key][1] / std
            b[first:first + count] = (reference[section][key][0] - mean) / std
        maps[section] = {"a": a.tolist(), "b": b.tolist()}
    maps["stats"] = stats
    return maps


class Rescaled(torch.nn.Module):
    """A model trained with its own statistics, applied to and returning fields in the shared standardization."""

    def __init__(self, net, maps, device):
        super().__init__()
        as_tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=device)[None, :, None, None]
        self.net = net
        self.a_in, self.b_in = as_tensor(maps["input"]["a"]), as_tensor(maps["input"]["b"])
        self.a_out, self.b_out = as_tensor(maps["output"]["a"]), as_tensor(maps["output"]["b"])

    def forward(self, x):
        channels = x.shape[1]
        return (self.net(x * self.a_in[:, :channels] + self.b_in[:, :channels]) - self.b_out) / self.a_out
