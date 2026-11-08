"""
Conditional GAN baseline for the matched-budget model comparison.

A pix2pix-style conditional GAN: a U-Net generator maps the 53-channel coarse input to the 42-channel
1 km field, and a PatchGAN discriminator judges (input, output) pairs. Loss = adversarial (LSGAN) +
lambda * L1, the standard conditional-GAN objective. Trained on the identical 8-month `sw` data as
CASPER, so the comparison isolates the modelling approach, not the data.

The generator is sized (base 48, 5 levels) to ~60M parameters, matching CorrDiff's scale and roughly a
tenth of CASPER, and is deliberately a plain U-Net so the comparison reflects the GENERATIVE OBJECTIVE
rather than architectural tricks. Reuses corrdiff_comparison's dataset wrapper (same 53->42, same
368x400 reflection padding) so all three baselines see byte-identical inputs.

Usage: python train_gan.py --data_path <processed_root> --epochs 100 --out_dir gan_run
"""
import argparse, sys, time
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corrdiff_dataset import CorrDiffWRFDataset

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def block(i, o, down=True):
    if down:
        return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.LeakyReLU(0.2, True))
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU(True))


class UNetG(nn.Module):
    """U-Net generator, base-48 / 5 levels -> ~60M params."""
    def __init__(self, cin=53, cout=42, base=96):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 8]
        self.inc = nn.Conv2d(cin, c[0], 3, 1, 1)
        self.d1, self.d2, self.d3, self.d4 = block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3]), block(c[3], c[4])
        self.mid = nn.Sequential(nn.Conv2d(c[4], c[4], 3, 1, 1), nn.GroupNorm(8, c[4]), nn.SiLU(True),
                                 nn.Conv2d(c[4], c[4], 3, 1, 1), nn.GroupNorm(8, c[4]), nn.SiLU(True))
        self.u4 = block(c[4], c[3], down=False); self.u3 = block(c[3] * 2, c[2], down=False)
        self.u2 = block(c[2] * 2, c[1], down=False); self.u1 = block(c[1] * 2, c[0], down=False)
        self.outc = nn.Conv2d(c[0] * 2, cout, 3, 1, 1)

    def forward(self, x):
        x0 = self.inc(x); x1 = self.d1(x0); x2 = self.d2(x1); x3 = self.d3(x2); x4 = self.d4(x3)
        y = self.mid(x4)
        y = self.u4(y); y = self.u3(torch.cat([y, x3], 1)); y = self.u2(torch.cat([y, x2], 1))
        y = self.u1(torch.cat([y, x1], 1)); return self.outc(torch.cat([y, x0], 1))


class PatchD(nn.Module):
    """PatchGAN discriminator on the (input, output) pair."""
    def __init__(self, cin=53 + 42, base=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            block(base, base * 2), block(base * 2, base * 4),
            nn.Conv2d(base * 4, 1, 4, 1, 1))

    def forward(self, inp, out):
        return self.net(torch.cat([inp, out], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True, help="root holding training_preprocessed/")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lambda_l1", type=float, default=100.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--base", type=int, default=104)
    ap.add_argument("--out_dir", default="gan_run")
    ap.add_argument("--max_minutes", type=float, default=None, help="wall-clock cap (matched-compute mode)")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    ds = CorrDiffWRFDataset(args.data_path, split="training", mode="all_levels")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                    pin_memory=True, drop_last=True, persistent_workers=True)
    G, D = UNetG(base=args.base).to(DEV), PatchD().to(DEV)
    print(f"G params {sum(p.numel() for p in G.parameters())/1e6:.1f}M  "
          f"D params {sum(p.numel() for p in D.parameters())/1e6:.1f}M  |  {len(ds)} samples", flush=True)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    mse, l1 = nn.MSELoss(), nn.L1Loss()

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); gl = dl_ = 0.0
        for i, (real, inp) in enumerate(dl):
            real, inp = real.to(DEV), inp.to(DEV)
            fake = G(inp)
            # D step
            optD.zero_grad(set_to_none=True)
            dr = D(inp, real); df = D(inp, fake.detach())
            lossD = 0.5 * (mse(dr, torch.ones_like(dr)) + mse(df, torch.zeros_like(df)))
            lossD.backward(); optD.step()
            # G step
            optG.zero_grad(set_to_none=True)
            df2 = D(inp, fake)
            lossG = mse(df2, torch.ones_like(df2)) + args.lambda_l1 * l1(fake, real)
            lossG.backward(); optG.step()
            gl += lossG.item(); dl_ += lossD.item()
            if i == 0:
                print(f"  ep{ep} step0 ok  G {lossG.item():.3f} D {lossD.item():.3f}  "
                      f"gpu {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
                print("  hit wall-clock cap", flush=True); break
        dt = (time.time() - t0) / 60
        print(f"[GAN] epoch {ep}: {dt:.2f} min  G {gl/(i+1):.3f} D {dl_/(i+1):.3f}", flush=True)
        torch.save({"epoch": ep, "G": G.state_dict(), "D": D.state_dict()},
                   f"{args.out_dir}/gan_ep{ep}.pt")
    print(f"[GAN] done, {(time.time()-t_start)/60:.2f} min total", flush=True)


if __name__ == "__main__":
    main()
