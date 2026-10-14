"""
Normalization bridge between two preprocessed datasets, via raw physical units, per channel.

Every preprocessed dataset carries its own inference_info/normalization_params.json. A checkpoint
must see inputs normalized with the statistics of the dataset it was TRAINED on, and its outputs
must be denormalized with those same statistics. When a model trained on one dataset (the "model"
normalization, e.g. the all-season eight-month set) is applied to or fine-tuned on samples
preprocessed with another (the "data" normalization, e.g. a new city), this bridge converts
between the two:

    x_model = bridge.input_data_to_model(x_data)
    y_data  = bridge.output_model_to_data(model(x_model))

Pitfalls this avoids (a mismatch shows up as a 7-11 K temperature offset):
  - the transform is PER VARIABLE, applied over each variable's channel block;
  - the static channels static_LU_INDEX (ch51) and static_HGT_M (ch52) are passed through
    unchanged (a categorical land-use index must never be rescaled).

Input layout  (53 ch): U 0:10, V 10:20, T 20:30, RH 30:40, P 40:50, PSFC 50, LU_INDEX 51, HGT_M 52.
Output layout (42 ch): T 0:10, U 10:20, V 20:30, RH 30:40, T2 40, TSK 41.
"""
import json
import numpy as np
import torch

# (variable key in norm json, start channel, count)
IN_LAYOUT = [("U", 0, 10), ("V", 10, 10), ("T", 20, 10), ("RH", 30, 10), ("P", 40, 10),
             ("PSFC", 50, 1), ("static_LU_INDEX", 51, 1), ("static_HGT_M", 52, 1)]
OUT_LAYOUT = [("T", 0, 10), ("U", 10, 10), ("V", 20, 10), ("RH", 30, 10), ("T2", 40, 1), ("TSK", 41, 1)]
STATIC_KEYS = {"static_LU_INDEX", "static_HGT_M"}      # passed through unchanged


def _per_channel(layout, section, path, n_ch):
    o = json.load(open(path))["normalization_params"][section]
    mean = np.zeros(n_ch, np.float32); std = np.ones(n_ch, np.float32)
    for key, c0, cnt in layout:
        mean[c0:c0 + cnt] = o[key]["mean"]; std[c0:c0 + cnt] = o[key]["std"]
    return mean, std


class NormBridge:
    """Affine per-channel maps between the data and model normalized spaces, through raw units."""
    def __init__(self, data_norm, model_norm, device="cpu"):
        imd, isd = _per_channel(IN_LAYOUT, "input", data_norm, 53)
        imm, ism = _per_channel(IN_LAYOUT, "input", model_norm, 53)
        omd, osd = _per_channel(OUT_LAYOUT, "output", data_norm, 42)
        omm, osm = _per_channel(OUT_LAYOUT, "output", model_norm, 42)
        for key, c0, cnt in IN_LAYOUT:
            if key in STATIC_KEYS:
                imm[c0:c0 + cnt] = imd[c0:c0 + cnt]; ism[c0:c0 + cnt] = isd[c0:c0 + cnt]
        t = lambda a: torch.tensor(a, device=device).view(1, -1, 1, 1)
        self.imd, self.isd, self.imm, self.ism = t(imd), t(isd), t(imm), t(ism)
        self.omd, self.osd, self.omm, self.osm = t(omd), t(osd), t(omm), t(osm)

    def input_data_to_model(self, x):                     # [B,53,H,W] data -> model normalization
        return (x * self.isd + self.imd - self.imm) / self.ism

    def output_model_to_data(self, y):                    # [B,42,H,W] model -> data normalization
        return (y * self.osm + self.omm - self.omd) / self.osd

    def output_model_to_raw(self, y):                     # model normalization -> physical units
        return y * self.osm + self.omm

    def output_data_to_raw(self, y):                      # data normalization -> physical units
        return y * self.osd + self.omd


if __name__ == "__main__":
    import argparse, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from model import create_adaptive_model
    ap = argparse.ArgumentParser(description="sanity check: bridged prediction vs WRF truth on one sample")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model_norm", required=True, help="normalization_params.json the checkpoint was trained with")
    ap.add_argument("--sample", required=True, help="one sample_*.npz from the data set")
    ap.add_argument("--data_norm", required=True, help="normalization_params.json of the sample's data set")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    br = NormBridge(args.data_norm, args.model_norm, dev)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = create_adaptive_model(ck["config"], None)
    net.load_state_dict(ck["model_state_dict"], strict=False)
    net = net.to(dev).eval()
    d = np.load(args.sample)
    x = torch.tensor(d["input"][None], dtype=torch.float32, device=dev)
    y = torch.tensor(d["output"][None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        t2_pred = br.output_model_to_raw(net(br.input_data_to_model(x)))[0, 40].cpu().numpy()
    t2_true = br.output_data_to_raw(y)[0, 40].cpu().numpy()
    print(f"WRF T2    mean {t2_true.mean():.2f} K  range [{t2_true.min():.1f}, {t2_true.max():.1f}]")
    print(f"CASPER T2 mean {t2_pred.mean():.2f} K  range [{t2_pred.min():.1f}, {t2_pred.max():.1f}]")
    print(f"domain-mean bias {t2_pred.mean() - t2_true.mean():+.2f} K, MAE {np.abs(t2_pred - t2_true).mean():.2f} K "
          "(a 7-11 K offset means the normalization files do not match the data/checkpoint)")
