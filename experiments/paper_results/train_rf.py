"""
Retrain the Random-Forest downscaling baseline on the 8-month data (matched budget).
Reproduces exactly how evaluate_multiple.py feeds/uses RF (see _predict_with_rf_model): a per-PIXEL
sklearn MultiOutputRegressor(RandomForestRegressor) mapping the input channel vector -> the 42 output
channels. Input (C,H,W) -> transpose to (H*W, C); output (42,H,W) -> (H*W, 42); pool pixels over a
strided set of the 8-month samples (subsampled to keep it tractable).

Trained in sw-normalized space (like b8_all) -> at eval it must go through the NormBridge (BridgedRF),
same as CASPER, since the paper test splits are 10_norm.

CPU-only but RAM-heavy -> run AFTER the GPU sweep frees RAM. Reads from NVMe (fast).
Writes RF_b8.pkl.  Usage: python rf_train_b8.py [--sample_stride 7 --px 2500 --n_estimators 50 ...]
"""
import argparse, glob, pickle, time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

OUT_CH = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_stride", type=int, default=7, help="every Nth training sample (~843 of 5902)")
    ap.add_argument("--px", type=int, default=2500, help="pixels kept per sample")
    ap.add_argument("--n_estimators", type=int, default=50)
    ap.add_argument("--max_depth", type=int, default=20)
    ap.add_argument("--min_leaf", type=int, default=10)
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--data_path", required=True, help="root holding training_preprocessed/")
    ap.add_argument("--out", default="RF_b8.pkl")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    files = sorted(f for f in glob.glob(f"{args.data_path}/training_preprocessed/sample_*.npz") if "/._" not in f)[::args.sample_stride]
    print(f"collecting pixels from {len(files)} samples (stride {args.sample_stride}, {args.px} px each)...", flush=True)
    X, Y = [], []
    for i, f in enumerate(files):
        try:
            z = np.load(f, allow_pickle=True); inp = z["input"].astype(np.float32); out = z["output"].astype(np.float32)
        except Exception:
            continue
        C, H, W = inp.shape
        xp = inp.transpose(1, 2, 0).reshape(-1, C)         # (H*W, C_in)
        yp = out.transpose(1, 2, 0).reshape(-1, OUT_CH)    # (H*W, 42)
        k = rng.choice(xp.shape[0], size=min(args.px, xp.shape[0]), replace=False)
        X.append(xp[k]); Y.append(yp[k])
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)} samples", flush=True)
    X = np.vstack(X); Y = np.vstack(Y)
    print(f"training set: X {X.shape}  Y {Y.shape}  ({X.nbytes/1e9:.1f}+{Y.nbytes/1e9:.1f} GB)", flush=True)

    base = RandomForestRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                 min_samples_leaf=args.min_leaf, n_jobs=1, random_state=0)
    rf = MultiOutputRegressor(base, n_jobs=args.n_jobs)     # one RF per output channel (matches original type)
    t0 = time.time(); rf.fit(X, Y)
    print(f"fit done in {(time.time()-t0)/60:.1f} min", flush=True)

    with open(args.out, "wb") as fh:
        pickle.dump(rf, fh)
    nfi = rf.estimators_[0].n_features_in_
    print(f"saved {args.out}  n_features_in_={nfi}  (evaluate_multiple will bridge 10_norm->sw for this RF)", flush=True)
    print("RF_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
