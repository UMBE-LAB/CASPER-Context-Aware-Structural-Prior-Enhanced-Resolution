"""
Regional adaptation: fine-tune a trained CASPER model on a small sample from a new target region.

  - The ENCODER path (input_proj, encoder, downsample, attention, bottleneck) is frozen, keeping the
    learned atmospheric features; only the DECODER path (decoder, upsample, decoder_attention,
    output_proj) adapts to the new terrain and coastline. Fewer trainable parameters suit the
    small sample counts involved.
  - Training runs through the normalization bridge (norm_bridge.py) so that the target region's own
    preprocessing can be used as is:
        pred = bridge.model->data( model( bridge.data->model(x) ) ),  loss = SmoothL1(pred, y)
    in the target data's normalized space (the bridges are differentiable affine maps).
  - Samples are drawn at random from --samples_dir (seeded), or given explicitly with --select_list
    (e.g. a guided list from guided_select.py). Early stopping on a validation split disjoint from
    the fine-tuning samples.

Saves {config, model_state_dict}: a drop-in checkpoint for inference.

Usage:
  python finetune_transfer.py --base_ckpt b8_all.pt --model_norm processed_data_sw/inference_info/normalization_params.json \
      --samples_dir processed_vancouver/vancouver_preprocessed \
      --data_norm processed_vancouver/inference_info/normalization_params.json --out ft_vancouver.pt
  python finetune_transfer.py ... --select_list guided_lists/vancouver_n128.txt --out ft_vancouver_g128.pt
"""
import argparse, glob, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from model import create_adaptive_model
from norm_bridge import NormBridge

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FREEZE = ("input_proj", "encoder", "downsample", "attention", "bottleneck")   # encoder path (+ pos/time embeds stay frozen)
TUNE = ("decoder", "upsample", "decoder_attention", "output_proj")            # decoder path adapts to new geography
T2, TSK = 40, 41


def load_samples(d, max_train, stride, seed, exclude_tail=0, select_list=None):
    if select_list:
        files = [l.strip() for l in open(select_list) if l.strip()]
        print(f"  using explicit selection list ({len(files)} files)", flush=True)
        max_train = len(files) + 1
    else:
        files = sorted(f for f in glob.glob(f"{d}/sample_*.npz") if "/._" not in f)[::stride]
        if exclude_tail > 0:
            files = files[:-exclude_tail]
    rng = np.random.default_rng(seed)
    if len(files) > max_train:
        files = list(rng.permutation(files)[:max_train])
    X, Y = [], []
    for i, f in enumerate(files):
        try:
            z = np.load(f)
            xi = z["input"].astype(np.float32); yi = z["output"].astype(np.float32)
        except Exception as e:
            print(f"  skip unreadable {f.split('/')[-1]}: {e}", flush=True); continue
        X.append(xi); Y.append(yi)
        if (i + 1) % 100 == 0:
            print(f"  loaded {i+1}/{len(files)}", flush=True)
    return np.stack(X), np.stack(Y)


def set_trainable(net):
    for p in net.parameters():
        p.requires_grad_(False)
    ntr = 0
    for name, p in net.named_parameters():
        if name.split(".")[0] in TUNE:
            p.requires_grad_(True); ntr += p.numel()
    ntot = sum(p.numel() for p in net.parameters())
    print(f"trainable {ntr/1e6:.1f}M / {ntot/1e6:.1f}M params ({100*ntr/ntot:.0f}%)", flush=True)
    return [p for p in net.parameters() if p.requires_grad]


def t2_mae_phys(br, pred, y):
    """physical-K T2 MAE for monitoring."""
    p = br.output_data_to_raw(pred)[:, T2]; t = br.output_data_to_raw(y)[:, T2]
    return (p - t).abs().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", required=True, help="trained CASPER checkpoint to adapt")
    ap.add_argument("--model_norm", required=True, help="normalization_params.json the checkpoint was trained with")
    ap.add_argument("--samples_dir", required=True, help="target region's preprocessed sample_*.npz directory")
    ap.add_argument("--data_norm", required=True, help="normalization_params.json of --samples_dir")
    ap.add_argument("--name", default="target", help="label for log lines")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val_frac", type=float, default=0.12)
    ap.add_argument("--max_train", type=int, default=600)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temporal_test_frac", type=float, default=0.0,
                    help="if >0, reserve the LAST fraction (by time) as a held-out test set never seen in "
                         "train/val, and use a temporal (not random) val split. For small single-window "
                         "regions (a few days of contiguous hours) this avoids train-on-test leakage.")
    ap.add_argument("--select_list", default=None,
                    help="path to a text file of sample_*.npz paths: fine-tune on EXACTLY these files "
                         "(overrides max_train/seed selection)")
    ap.add_argument("--pool_exclude_tail", type=int, default=0,
                    help="drop the LAST K files from the candidate pool before subsampling (keeps a "
                         "temporally held-out tail untouched for external evaluation)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = args.out

    print(f"[{args.name}] loading data ...", flush=True)
    X, Y = load_samples(args.samples_dir, args.max_train, args.stride, args.seed, args.pool_exclude_tail, args.select_list)
    n = len(X)
    rng = np.random.default_rng(args.seed)
    test_idx = np.array([], dtype=int)
    if args.temporal_test_frac > 0:
        # time-ordered data (single contiguous window): hold out the LAST fraction entirely,
        # and take the val split as the temporal tail of the remaining pool (never the test tail).
        ntest = max(1, int(round(n * args.temporal_test_frac)))
        pool_n = n - ntest
        nval = max(6, int(pool_n * args.val_frac))
        tr = np.arange(0, pool_n - nval)
        va = np.arange(pool_n - nval, pool_n)
        test_idx = np.arange(pool_n, n)
        print(f"[{args.name}] TEMPORAL split | train {len(tr)} val {len(va)} test/held-out {len(test_idx)} "
              f"(test = last {ntest} timesteps, unseen)", flush=True)
    else:
        nval = min(max(2, int(n * args.val_frac)), max(1, n // 4)) if n < 67 else max(8, int(n * args.val_frac))
        perm = rng.permutation(n)
        va, tr = perm[:nval], perm[nval:]
        print(f"[{args.name}] grid {X.shape[2:]} | train {len(tr)} val {len(va)}", flush=True)

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    net = create_adaptive_model(ck["config"], None).to(DEV)
    net.load_state_dict(ck["model_state_dict"], strict=False)
    params = set_trainable(net)
    br = NormBridge(args.data_norm, args.model_norm, DEV)
    opt = torch.optim.Adam(params, lr=args.lr)
    lossf = nn.SmoothL1Loss()

    Xt = torch.from_numpy(X); Yt = torch.from_numpy(Y)   # keep in CPU RAM, move per-sample

    def run_split(idx, train):
        net.train(train)
        tot = 0.0; mae = 0.0
        torch.set_grad_enabled(train)
        for j in idx:
            x = Xt[j:j+1].to(DEV); y = Yt[j:j+1].to(DEV)
            pred = br.output_model_to_data(net(br.input_data_to_model(x)))
            loss = lossf(pred, y)
            if train:
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); mae += t2_mae_phys(br, pred.detach(), y)
        torch.set_grad_enabled(True)
        return tot / len(idx), mae / len(idx)

    # zero-shot baseline on the val split (before any fine-tuning)
    with torch.no_grad():
        _, z_mae = run_split(va, False)
    print(f"[{args.name}] zero-shot val T2 MAE = {z_mae:.3f} K", flush=True)

    best = 1e9; best_state = None; bad = 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_mae = run_split(rng.permutation(tr), True)
        with torch.no_grad():
            va_loss, va_mae = run_split(va, False)
        print(f"[{args.name}] ep{ep:02d} train {tr_loss:.4f}/{tr_mae:.2f}K  val {va_loss:.4f}/{va_mae:.2f}K  "
              f"({time.time()-t0:.0f}s)  gpu={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
        if va_loss < best - 1e-4:
            best = va_loss; bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{args.name}] early stop @ep{ep}", flush=True); break

    net.load_state_dict(best_state)
    with torch.no_grad():
        _, f_mae = run_split(va, False)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": ck["config"], "model_state_dict": best_state,
                "temporal_test_frac": args.temporal_test_frac, "n_samples": n}, out)
    print(f"[{args.name}] DONE  val T2 MAE  zero-shot {z_mae:.3f}K -> fine-tuned {f_mae:.3f}K  "
          f"(saved {out})", flush=True)
    if len(test_idx):
        # held-out test: zero-shot (base model) vs fine-tuned, on timesteps never seen in train/val
        net.load_state_dict(ck["model_state_dict"], strict=False)
        with torch.no_grad():
            _, zt = run_split(test_idx, False)
        net.load_state_dict(best_state)
        with torch.no_grad():
            _, ft = run_split(test_idx, False)
        print(f"[{args.name}] HELD-OUT TEST T2 MAE  zero-shot {zt:.3f}K -> fine-tuned {ft:.3f}K  "
              f"({len(test_idx)} unseen timesteps)", flush=True)


if __name__ == "__main__":
    main()
