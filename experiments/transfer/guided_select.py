"""
Farthest-point (coverage) selection lists for the guided fine-tuning ladder.

The candidate pool is the set of samples a full-window fine-tune would draw from (by default the
same seeded random subset of --pool_size that finetune_transfer.py uses), so every guided budget
stays disjoint from the held-out evaluation samples. Features per sample: domain-mean 2 m
temperature (output ch 40) and domain-mean lowest-level relative humidity (input ch 30),
standardized over the pool. Farthest-point sampling starts at the sample nearest the pool centroid;
each next pick maximizes the distance to the already-selected set. The lists for the different
budgets are nested prefixes of one ordering.

Writes <out_dir>/<name>_n<N>.txt, one sample path per line, for finetune_transfer.py --select_list.

Usage:
  python guided_select.py --samples_dir processed_vancouver/vancouver_preprocessed --name vancouver \
      --pool_size 600 --budgets 8 16 32 64 128 256
  python guided_select.py --samples_dir ... --name toronto --pool_exclude_tail 21 --budgets 8 16 32
"""
import argparse, glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np


def feat(f):
    try:
        z = np.load(f)
        return f, [float(z["output"][40].mean()), float(z["input"][30].mean())]
    except Exception:
        return f, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    ap.add_argument("--pool_size", type=int, default=600, help="seeded random pool (as finetune_transfer --max_train)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool_exclude_tail", type=int, default=0,
                    help="instead of a random pool, use all samples except the LAST K (temporal hold-out)")
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parent / "guided_lists"))
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(str(Path(args.samples_dir) / "sample_*.npz")) if "/._" not in f)
    if args.pool_exclude_tail > 0:
        pool = files[:-args.pool_exclude_tail]
    else:
        pool = list(np.random.default_rng(args.seed).permutation(files)[:args.pool_size])

    feats, keep = [], []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for f, v in ex.map(feat, pool):
            if v is not None:
                feats.append(v); keep.append(f)
    F = np.array(feats); F = (F - F.mean(0)) / (F.std(0) + 1e-9)

    d0 = np.linalg.norm(F - F.mean(0), axis=1)
    order = [int(np.argmin(d0))]
    dmin = np.linalg.norm(F - F[order[0]], axis=1)
    for _ in range(1, min(max(args.budgets), len(keep))):
        nxt = int(np.argmax(dmin)); order.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(F - F[nxt], axis=1))

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for N in args.budgets:
        (out / f"{args.name}_n{N}.txt").write_text("\n".join(keep[i] for i in order[:N]) + "\n")
    print(f"{args.name}: pool {len(keep)}, lists {args.budgets} -> {out}")


if __name__ == "__main__":
    main()
