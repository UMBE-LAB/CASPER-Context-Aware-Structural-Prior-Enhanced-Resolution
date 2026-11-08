"""
Matched-budget Table 1 + Figure 8 inputs, all five methods in ONE pass (so RF loads once).

Methods, all scored in PHYSICAL units on the identical 10_norm test splits via NormBridge:
  Quadratic  - per-output-channel quadratic fit y = c0 + c1 x + c2 x^2 from the matched input variable,
               fitted on the eight-month sw training set (the paper's "quadratic interpolation" baseline).
  RF         - RF_b8.pkl (sw-space 53->42), then sw->raw.
  UNet-L1    - unet_l1_b8 (sw), then sw->raw.
  CASPER     - b8_all (sw), then sw->raw.
  GAN        - gan_ep100 (sw, reflection-padded 368x400), cropped, then sw->raw.

Outputs:
  gan_comparison/table1_all5.json   per-variable RMSE/MAE/bias per method per split (Table 1).
  gan_comparison/spectra_all5.npz   per-variable mean radial power spectrum per method + WRF, the
                                    per-variable spectral error and KS statistic (Figure 8 / paragraph 64).

  python eval_table1_all5.py [--stride N] [--ks_px 1500] [--quad_fit 40]
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.stats import ks_2samp

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
from model import create_adaptive_model
from norm_bridge import NormBridge
from train_gan import UNetG
from corrdiff_dataset import pad_tensor, crop_tensor

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM10 = str(REPO / "processed_data_10_norm")
SW_TRAIN = str(REPO / "processed_data_sw/training_preprocessed")
SPLITS = ["test_typical", "test_extreme"]
GROUPS = {"T2": (40, 41), "TSK": (41, 42), "T3D": (0, 10), "RH": (30, 40), "U": (10, 20), "V": (20, 30)}
UNITS = {"T2": "K", "TSK": "K", "T3D": "K", "RH": "%", "U": "m/s", "V": "m/s"}
METHODS = ["Quadratic", "RF", "UNet-L1", "CASPER", "GAN"]

# output channel -> matched input channel (input: U0:10 V10:20 T20:30 RH30:40 ; output: T3D0:10 U10:20 V20:30 RH30:40 T2=40 TSK=41)
def out_to_in(oc):
    if 0 <= oc < 10:   return 20 + oc          # T3D <- T
    if 10 <= oc < 20:  return 0 + (oc - 10)     # U <- U
    if 20 <= oc < 30:  return 10 + (oc - 20)    # V <- V
    if 30 <= oc < 40:  return 30 + (oc - 30)    # RH <- RH
    return 20                                   # T2, TSK <- T at 970 hPa (level 0)


def files_of(split, stride):
    fs = sorted(f for f in glob.glob(f"{NORM10}/{split}_preprocessed/sample_*.npz") if "/._" not in f)
    return fs[::stride]


class Quad:
    """Per-output-channel quadratic downscaling fitted in the model's SW-NORMALIZED space, so it is
    applied through the same NormBridge as the networks. Fitting in a denormalized 'physical' space fails:
    the sw input/output normalization is on a different (compressed) scale than the 10_norm test
    denormalization, so a physical-space fit clamps every test pixel to a constant."""
    def __init__(self):
        self.coef = np.zeros((42, 3), np.float64); self.mu = np.zeros(42); self.sd = np.ones(42)

    def fit(self, nmax):
        allf = sorted(f for f in glob.glob(f"{SW_TRAIN}/sample_*.npz") if "/._" not in f)
        # span ALL months (sorted files start with Jan 1981; taking the first nmax fits winter-only
        # and predicts cold on summer tests)
        step = max(1, len(allf) // nmax)
        fs = allf[::step][:nmax]
        xs = [[] for _ in range(42)]; ys = [[] for _ in range(42)]
        for f in fs:
            z = np.load(f)
            for oc in range(42):
                xs[oc].append(z["input"][out_to_in(oc)].ravel()[::17].astype(np.float64))    # sw-normalized
                ys[oc].append(z["output"][oc].ravel()[::17].astype(np.float64))              # sw-normalized
        for oc in range(42):
            X = np.concatenate(xs[oc]); Y = np.concatenate(ys[oc])
            self.mu[oc] = X.mean(); self.sd[oc] = X.std() + 1e-6
            self.coef[oc] = np.polyfit((X - self.mu[oc]) / self.sd[oc], Y, 2)
        return self

    def predict_sw(self, xsw_np):                     # [53,H,W] sw-normalized -> [42,H,W] sw-normalized
        out = np.empty((42,) + xsw_np.shape[1:], np.float32)
        for oc in range(42):
            v = np.clip((xsw_np[out_to_in(oc)] - self.mu[oc]) / self.sd[oc], -6.0, 6.0)
            out[oc] = np.polyval(self.coef[oc], v)
        return out


def radial_power(field2d):
    F = np.fft.fftshift(np.fft.fft2(field2d))
    P = np.abs(F) ** 2
    cy, cx = np.array(P.shape) // 2
    yy, xx = np.indices(P.shape)
    r = np.round(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)).astype(int)
    tbin = np.bincount(r.ravel(), P.ravel()); nr = np.bincount(r.ravel())
    return tbin / np.maximum(nr, 1)


def group_spectrum(field42, c0, c1):
    specs = [radial_power(field42[c]) for c in range(c0, c1)]
    L = min(len(s) for s in specs)
    return np.mean([s[:L] for s in specs], axis=0)


def new_acc():
    return {v: dict(sq=0.0, ab=0.0, bias=0.0, cnt=0) for v in GROUPS}


def accumulate(acc, pred42, truth42):
    err = pred42 - truth42
    for v, (c0, c1) in GROUPS.items():
        e = err[c0:c1]
        acc[v]["sq"] += float((e ** 2).sum()); acc[v]["ab"] += float(np.abs(e).sum())
        acc[v]["bias"] += float(e.sum()); acc[v]["cnt"] += e.size


def finalize(acc):
    out = {}
    for v, a in acc.items():
        n = max(a["cnt"], 1)
        out[v] = dict(rmse=float(np.sqrt(a["sq"] / n)), mae=a["ab"] / n, bias=a["bias"] / n, unit=UNITS[v])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--ks_px", type=int, default=1500)      # pixels/sample kept per variable for KS
    ap.add_argument("--quad_fit", type=int, default=40)     # training samples for the quad fit
    ap.add_argument("--out_json", default=str(REPO / "gan_comparison/table1_all5.json"))
    ap.add_argument("--out_spec", default=str(REPO / "gan_comparison/spectra_all5.npz"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    SAVE_FIELDS = REPO / "gan_comparison/fields_all5.npz"   # representative test_typical sample fields
    field_cap = {}                                          # for the real create_power_spectra render

    br = NormBridge(DEV)
    ckC = torch.load(str(REPO / "experiments/databudget/b8_all/checkpoints/best_model.pt"), map_location="cpu", weights_only=False)
    casper = create_adaptive_model(ckC["config"], None).to(DEV); casper.load_state_dict(ckC["model_state_dict"], strict=False); casper.eval()
    # L1-WITHOUT-static baseline (interim = current training checkpoint; swap to final best_model.pt when done).
    # It ingests 51 dynamic channels only (static ch 51,52 stripped) -> forward uses xsw[:, :51].
    L1_CKPT = os.environ.get("L1_CKPT", str(REPO / "experiments/databudget/unet_l1_nostatic_b8/checkpoints/best_model.pt"))
    L1_NOSTATIC = True
    ckU = torch.load(L1_CKPT, map_location="cpu", weights_only=False)
    unet = create_adaptive_model(ckU["config"], None).to(DEV); unet.load_state_dict(ckU["model_state_dict"], strict=False); unet.eval()
    print(f"  L1 baseline: {L1_CKPT} (epoch {ckU.get('epoch')}, static={ckU['config']['model'].get('use_static_features')})", flush=True)
    cg = torch.load(str(REPO / "gan_comparison/gan_run/gan_ep100.pt"), map_location="cpu")
    gan = UNetG(cin=53, cout=42, base=104).to(DEV); gan.load_state_dict(cg["G"]); gan.eval()
    import pickle
    print("loading RF_b8.pkl ...", flush=True); t0 = time.time()
    rf = pickle.load(open(REPO / "RF_b8.pkl", "rb")); ncols = rf.estimators_[0].n_features_in_
    # parallelize RF prediction across the 42 outputs only (single-level; nesting outer+inner
    # n_jobs oversubscribes 32 cores and thrashes)
    try:
        rf.n_jobs = -1
        for est in rf.estimators_:
            est.n_jobs = 1
    except Exception as e:
        print(f"  (could not set n_jobs: {e})", flush=True)
    print(f"  RF loaded ({(time.time()-t0):.0f}s, n_features={ncols}, n_jobs set)", flush=True)
    quad = Quad().fit(args.quad_fit); print("quad fitted", flush=True)

    im10 = br.im10[0, :, 0, 0].cpu().numpy(); is10 = br.is10[0, :, 0, 0].cpu().numpy()

    results, spectra = {}, {}
    for split in SPLITS:
        files = files_of(split, args.stride)
        fidx = len(files) // 2 if split == "test_typical" else -1   # representative sample to snapshot
        acc = {m: new_acc() for m in METHODS}
        spec_sum = {m: {v: None for v in GROUPS} for m in METHODS + ["WRF"]}
        spec_n = 0
        ksbuf = {m: {v: [] for v in GROUPS} for m in METHODS + ["WRF"]}
        t0 = time.time()
        for i, f in enumerate(files):
            z = np.load(f)
            x10 = torch.from_numpy(z["input"][None].astype(np.float32)).to(DEV)
            y10 = torch.from_numpy(z["output"][None].astype(np.float32)).to(DEV)
            xsw = br.input_10_to_sw(x10)
            truth = br.output_10_to_raw(y10)[0].cpu().numpy()
            with torch.no_grad():
                preds = {
                    "CASPER":  br.output_sw_to_raw(casper(xsw))[0].cpu().numpy(),
                    "UNet-L1": br.output_sw_to_raw(unet(xsw[:, :51] if L1_NOSTATIC else xsw))[0].cpu().numpy(),
                    "GAN":     br.output_sw_to_raw(crop_tensor(gan(pad_tensor(xsw[0])[None])[0])[None])[0].cpu().numpy(),
                }
            feat = xsw[0].cpu().numpy()[:ncols].transpose(1, 2, 0).reshape(-1, ncols)
            H, W = z["input"].shape[1:]
            import joblib
            with joblib.parallel_backend("threading", n_jobs=-1):   # RF predict releases the GIL -> threads scale
                rf_sw = rf.predict(feat).reshape(H, W, 42).transpose(2, 0, 1).astype(np.float32)
            preds["RF"] = br.output_sw_to_raw(torch.from_numpy(rf_sw[None]).to(DEV))[0].cpu().numpy()
            qsw = quad.predict_sw(xsw[0].cpu().numpy())
            preds["Quadratic"] = br.output_sw_to_raw(torch.from_numpy(qsw[None]).to(DEV))[0].cpu().numpy()
            for m in METHODS:
                accumulate(acc[m], preds[m], truth)
            if i == fidx:                                   # snapshot one sample's fields for Fig 7
                field_cap = {"WRF": truth.astype(np.float32),
                             **{m: preds[m].astype(np.float32) for m in METHODS},
                             "_stamp": os.path.basename(f)}
            # spectra + KS accumulation (subsample pixels for KS)
            for v, (c0, c1) in GROUPS.items():
                sp_t = group_spectrum(truth, c0, c1)
                spec_sum["WRF"][v] = sp_t if spec_sum["WRF"][v] is None else spec_sum["WRF"][v] + sp_t
                sel = rng.integers(0, (c1 - c0) * H * W, size=min(args.ks_px, (c1 - c0) * H * W))
                ksbuf["WRF"][v].append(truth[c0:c1].ravel()[sel])
                for m in METHODS:
                    sp = group_spectrum(preds[m], c0, c1)
                    spec_sum[m][v] = sp if spec_sum[m][v] is None else spec_sum[m][v] + sp
                    ksbuf[m][v].append(preds[m][c0:c1].ravel()[sel])
            spec_n += 1
            if (i + 1) % 50 == 0:
                print(f"  {split}: {i+1}/{len(files)}  ({(time.time()-t0)/(i+1):.2f}s/samp)", flush=True)
        results[split] = {"n": len(files), **{m: finalize(acc[m]) for m in METHODS}}
        # finalize spectra + spectral error + KS
        sp_out = {}
        for series in METHODS + ["WRF"]:
            for v in GROUPS:
                L = min(len(spec_sum[series][v]), len(spec_sum["WRF"][v]))
                sp_out[f"{series}__{v}"] = (spec_sum[series][v] / spec_n)[:L]
        specerr, ks = {}, {}
        for m in METHODS:
            se, kv = {}, {}
            for v in GROUPS:
                lt = np.log10(np.maximum(sp_out[f"WRF__{v}"], 1e-30))
                lp = np.log10(np.maximum(sp_out[f"{m}__{v}"], 1e-30))
                L = min(len(lt), len(lp))
                se[v] = float(np.sqrt(np.mean((lp[:L] - lt[:L]) ** 2)) / (np.std(lt[:L]) + 1e-9))
                kv[v] = float(ks_2samp(np.concatenate(ksbuf[m][v]), np.concatenate(ksbuf["WRF"][v])).statistic)
            specerr[m] = se; ks[m] = kv
        results[split]["spectral_error"] = specerr; results[split]["ks"] = ks
        spectra[split] = sp_out
        print(f"[{split}] {len(files)} samples, {(time.time()-t0)/60:.1f} min", flush=True)

    json.dump(results, open(args.out_json, "w"), indent=2)
    np.savez_compressed(args.out_spec, **{f"{s}__{k}": v for s, d in spectra.items() for k, v in d.items()})
    if field_cap:
        np.savez_compressed(SAVE_FIELDS, stamp=field_cap.pop("_stamp", "?"), **field_cap)
        print(f"wrote {SAVE_FIELDS} (representative sample)", flush=True)

    print("\n==== TABLE 1 : per-variable RMSE (physical units) ====")
    for split in SPLITS:
        print(f"\n{split} (n={results[split]['n']})   " + "".join(f"{v:>9}" for v in GROUPS))
        for m in METHODS:
            print(f"  {m:<10}" + "".join(f"{results[split][m][v]['rmse']:>9.3f}" for v in GROUPS))
        print("  -- mean spectral error / mean KS across variables --")
        for m in METHODS:
            se = np.mean([results[split]['spectral_error'][m][v] for v in GROUPS])
            kv = np.mean([results[split]['ks'][m][v] for v in GROUPS])
            print(f"  {m:<10} spec_err {se:6.3f}   KS {kv:6.3f}")
    print(f"\nwrote {args.out_json}\nwrote {args.out_spec}")


if __name__ == "__main__":
    main()
