"""Train the FNO on the full periodic domain instead of on sub-boxes.

Reads the slab cache from scripts/build_slab_cache.py, holds out the tail of
the trajectory, fits normalization on the training pairs only, and reports
validation error against a persistence baseline every epoch.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from mhd_surrogate.data.slab_dataset import (
    SlabPairs,
    blocked_split,
    channel_stats,
    interleaved_split,
    time_split,
)
from mhd_surrogate.eval.metrics import relative_l2, skill
from mhd_surrogate.models import FNO3d
from mhd_surrogate.physics.divergence import divergence_metrics
from mhd_surrogate.utils.seed import set_global_seed


def _norm(x, mean, std):
    return (x - mean) / std


def _denorm(x, mean, std):
    return x * std + mean


def evaluate(model, pairs, indices, mu_u, sd_u, mu_d, sd_d, dx):
    model.eval()
    errs, pers, divs = [], [], []
    with torch.no_grad():
        for i in indices:
            x, y = pairs.get(int(i))
            x, y = x[None], y[None]
            pred_d = _denorm(model(_norm(x, mu_u, sd_u)), mu_d, sd_d)
            U_next_pred = x + pred_d
            U_next = x + y
            errs.append(relative_l2(U_next_pred, U_next))
            pers.append(relative_l2(x, U_next))
            divs.append(float(divergence_metrics(U_next_pred, dx, dx, dx)["mean_abs"]))
    model.train()
    e, p = float(np.mean(errs)), float(np.mean(pers))
    return {"rel_l2": e, "persistence": p, "skill": skill(e, p),
            "divB_mean_abs": float(np.mean(divs))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="outputs/cache/slabs.npz")
    ap.add_argument("--out", default="outputs/domain_run")
    ap.add_argument("--val_fraction", type=float, default=0.2)
    ap.add_argument("--split", choices=["time", "interleaved", "blocked"], default="blocked")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--modes_z", type=int, default=1)
    ap.add_argument("--modes_y", type=int, default=32)
    ap.add_argument("--modes_x", type=int, default=32)
    ap.add_argument("--proj_width", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--steps_per_epoch", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--div_lambda", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--dx", type=float, default=1.0 / 128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--eval_every", type=int, default=10)
    args = ap.parse_args()

    set_global_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")

    blob = np.load(args.cache, allow_pickle=True)
    pairs = SlabPairs(blob["U"], device=device)
    splitter = {"time": time_split, "interleaved": interleaved_split,
                "blocked": blocked_split}[args.split]
    split = splitter(pairs.n_pairs, args.val_fraction)
    print(f"device {device} | snapshots {pairs.U.shape} | "
          f"train pairs {len(split.train)} | val pairs {len(split.val)}")

    (mu_u, sd_u), (mu_d, sd_d) = channel_stats(pairs, split.train)
    # a channel that never varies would divide by zero. vel3 and Bcc3 are exactly
    # constant in this extruded run, so clamp before using the std as a divisor.
    def _t(a, clamp=False):
        v = torch.tensor(a, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        return v.clamp_min(1e-8) if clamp else v
    mu_u, sd_u = _t(mu_u), _t(sd_u, True)
    mu_d, sd_d = _t(mu_d), _t(sd_d, True)

    model = FNO3d(width=args.width, depth=args.depth,
                  modes1=args.modes_z, modes2=args.modes_y, modes3=args.modes_x,
                  proj_width=args.proj_width).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"model {nparam/1e6:.2f}M params | modes (z,y,x)="
          f"({args.modes_z},{args.modes_y},{args.modes_x}) width {args.width}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                pct_start=0.1)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    t0 = time.time()

    for epoch in range(args.epochs):
        run_loss = 0.0
        for _ in range(args.steps_per_epoch):
            idx = np.random.choice(split.train, size=args.batch, replace=True)
            x, y = pairs.batch(idx, generator=gen, augment=True)
            pred_n = model(_norm(x, mu_u, sd_u))
            loss = torch.nn.functional.mse_loss(pred_n, _norm(y, mu_d, sd_d))
            if args.div_lambda > 0:
                U_next = x + _denorm(pred_n, mu_d, sd_d)
                d = divergence_metrics(U_next, args.dx, args.dx, args.dx)
                loss = loss + args.div_lambda * (d["divB"] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            run_loss += float(loss)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            tr = evaluate(model, pairs, split.train, mu_u, sd_u, mu_d, sd_d, args.dx)
            va = evaluate(model, pairs, split.val, mu_u, sd_u, mu_d, sd_d, args.dx)
            rec = {"epoch": epoch + 1, "loss": run_loss / args.steps_per_epoch,
                   "train": tr, "val": va, "lr": sched.get_last_lr()[0],
                   "elapsed_s": time.time() - t0}
            history.append(rec)
            print(f"ep {epoch+1:4d} loss {rec['loss']:.4f} | "
                  f"train relL2 {tr['rel_l2']*100:5.2f}% skill {tr['skill']*100:6.2f}% | "
                  f"val relL2 {va['rel_l2']*100:5.2f}% (pers {va['persistence']*100:5.2f}%) "
                  f"skill {va['skill']*100:6.2f}% | {rec['elapsed_s']:.0f}s")
            if va["rel_l2"] < best:
                best = va["rel_l2"]
                torch.save({"model_state": model.state_dict(),
                            "model_config": model.config(),
                            "stats": {"mu_u": mu_u.cpu().numpy().ravel().tolist(),
                                      "sd_u": sd_u.cpu().numpy().ravel().tolist(),
                                      "mu_d": mu_d.cpu().numpy().ravel().tolist(),
                                      "sd_d": sd_d.cpu().numpy().ravel().tolist()},
                            "split": {"train": split.train, "val": split.val},
                            "args": vars(args), "val": va, "epoch": epoch + 1},
                           out_dir / "best.pt")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nbest val rel L2 {best*100:.2f}%  saved to {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
