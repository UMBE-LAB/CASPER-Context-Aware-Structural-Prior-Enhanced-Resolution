"""
Build a data-budget experiment: a `processed`-style dir whose training_preprocessed/ holds
symlinks to ONLY the chosen months' samples (drawn from the full eight-month preprocessed set),
plus a config.yaml pointing CASPER train.py at it. All experiments share the all-season
normalization of the source set, so differences reflect the training-data budget/composition,
not normalization.

Usage:
  python make_experiment.py --source /data/processed_data_sw --name b1_su --months 200207
  python make_experiment.py --source /data/processed_data_sw --name b4_balanced \
      --months 200207 198101 198405 199909
  python ../../train.py --config runs/b4_balanced/config.yaml
"""
import argparse, yaml
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="preprocessed root with training_preprocessed/ and inference_info/ for all 8 months")
    ap.add_argument("--name", required=True)
    ap.add_argument("--months", nargs="+", required=True, help="YYYYMM months to include")
    ap.add_argument("--out_root", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--base_config", default=str(REPO / "config.yaml"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--ram_gb", type=int, default=60, help="dataset cache cap per model")
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()

    src = Path(args.source).resolve()
    exp = Path(args.out_root).resolve() / args.name
    tp = exp / "training_preprocessed"
    tp.mkdir(parents=True, exist_ok=True)
    for f in tp.glob("sample_*.npz"):
        f.unlink()

    n = 0
    for m in args.months:
        for f in sorted((src / "training_preprocessed").glob(f"sample_{m}*.npz")):
            (tp / f.name).symlink_to(f)
            n += 1
    if n == 0:
        raise SystemExit(f"No samples found for months {args.months} in {src / 'training_preprocessed'}")

    # share the source normalization (train.py / evaluation read {processed}/inference_info)
    inf = exp / "inference_info"
    if not inf.exists():
        inf.symlink_to(src / "inference_info")

    cfg = yaml.safe_load(open(args.base_config))
    cfg["data"]["paths"]["processed"] = str(exp)
    cfg["training"]["num_epochs"] = args.epochs
    cfg["training"]["checkpoint"]["path"] = str(exp / "checkpoints")
    cfg["training"]["checkpoint"]["save_every"] = 200                    # keep only best + latest
    cfg["training"]["validation"]["patience"] = args.patience
    cfg["data"].setdefault("buffer", {})["max_ram_usage_gb"] = args.ram_gb
    with open(exp / "config.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)

    print(f"{args.name}: {n} samples from months {args.months} -> {exp}")
    print(f"  config: {exp / 'config.yaml'}  (epochs={args.epochs}, patience={args.patience}, ram={args.ram_gb}GB)")


if __name__ == "__main__":
    main()
