"""Train on an ensemble of trajectories, holding out whole runs.

This is the protocol a surrogate should be judged on. The held-out runs share
no state with training and cover the same time range, so validation measures
generalization across initial conditions rather than memorization of one
trajectory.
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

from mhd_surrogate.data.ensemble import (
    EnsemblePairs,
    channel_stats,
    live_channels,
    load_ensemble,
    run_split,
)
from mhd_surrogate.eval.metrics import relative_l2, skill
from mhd_surrogate.models import FNO3d
from mhd_surrogate.physics.divergence import divergence_metrics
from mhd_surrogate.train.loss import spectral_mse
from mhd_surrogate.utils.seed import set_global_seed


def _norm(x, mean, std):
    return (x - mean) / std


def _denorm(x, mean, std):
    return x * std + mean


def evaluate(model, pairs, indices, st, dx):
    mu_u, sd_u, mu_d, sd_d = st
    model.eval()
    errs, pers = [], []
    with torch.no_grad():
        for i in indices:
            x, y = pairs.get(int(i))
            x, y = x[None], y[None]
            pred = x + _denorm(model(_norm(x, mu_u, sd_u)), mu_d, sd_d)
            nxt = x + y
            errs.append(relative_l2(pred, nxt))
            pers.append(relative_l2(x, nxt))
    model.train()
    e, p = float(np.mean(errs)), float(np.mean(pers))
    return {"rel_l2": e, "persistence": p, "skill": skill(e, p)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data_ensemble")
    ap.add_argument("--out", default="outputs/ensemble_run")
    ap.add_argument("--val_runs", type=int, default=2, help="how many runs to hold out")
    ap.add_argument("--val_names", default=None,
                    help="comma-separated run names to hold out instead of the last "
                         "--val_runs. Pin these to compare across dataset sizes")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--modes_z", type=int, default=1)
    ap.add_argument("--modes_y", type=int, default=24)
    ap.add_argument("--modes_x", type=int, default=24)
    ap.add_argument("--proj_width", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--steps_per_epoch", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--div_lambda", type=float, default=0.0)
    ap.add_argument("--sobolev_s", type=float, default=0.0,
                    help="wavenumber tilt of the loss. 0 is plain MSE")
    ap.add_argument("--drop_dead_channels", action="store_true",
                    help="exclude channels with no variance, e.g. vel3 and Bcc3 in 2D data")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--dx", type=float, default=1.0 / 128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--eval_every", type=int, default=10)
    args = ap.parse_args()

    set_global_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")

    runs, names = load_ensemble(args.root)
    keep = list(range(runs[0].shape[1]))
    if args.drop_dead_channels:
        keep = live_channels(runs)
        if len(keep) < runs[0].shape[1]:
            runs = [r[:, keep] for r in runs]
            print(f"keeping channels {keep}, dropped "
                  f"{[c for c in range(8) if c not in keep]}")
    pairs = EnsemblePairs(runs, device=device)
    if args.val_names:
        wanted = [n.strip() for n in args.val_names.split(",") if n.strip()]
        missing = [n for n in wanted if n not in names]
        if missing:
            raise SystemExit(f"--val_names not found in {args.root}: {missing}")
        val_ids = [names.index(n) for n in wanted]
    else:
        val_ids = list(range(pairs.n_runs - args.val_runs, pairs.n_runs))
    split = run_split(pairs, val_ids)
    print(f"device {device} | {pairs.n_runs} runs | state {tuple(pairs.runs[0].shape[1:])}")
    print(f"held out runs: {[names[i] for i in val_ids]}")
    print(f"train pairs {len(split.train)} | val pairs {len(split.val)}")

    (mu_u, sd_u), (mu_d, sd_d) = channel_stats(pairs, split.train)

    def _t(a, clamp=False):
        v = torch.tensor(a, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        return v.clamp_min(1e-8) if clamp else v
    st = (_t(mu_u), _t(sd_u, True), _t(mu_d), _t(sd_d, True))

    nch = len(keep)
    model = FNO3d(in_channels=nch, out_channels=nch,
                  width=args.width, depth=args.depth, modes1=args.modes_z,
                  modes2=args.modes_y, modes3=args.modes_x,
                  proj_width=args.proj_width).to(device)
    print(f"model {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * args.steps_per_epoch, pct_start=0.1)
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
            pred_n = model(_norm(x, st[0], st[1]))
            loss = spectral_mse(pred_n, _norm(y, st[2], st[3]), s=args.sobolev_s)
            if args.div_lambda > 0:
                nxt = x + _denorm(pred_n, st[2], st[3])
                loss = loss + args.div_lambda * (
                    divergence_metrics(nxt, args.dx, args.dx, args.dx)["divB"] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            run_loss += float(loss)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            tr = evaluate(model, pairs, split.train[::7], st, args.dx)
            va = evaluate(model, pairs, split.val, st, args.dx)
            rec = {"epoch": epoch + 1, "loss": run_loss / args.steps_per_epoch,
                   "train": tr, "val": va, "elapsed_s": time.time() - t0}
            history.append(rec)
            print(f"ep {epoch+1:4d} loss {rec['loss']:.4f} | "
                  f"train relL2 {tr['rel_l2']*100:5.2f}% | "
                  f"val relL2 {va['rel_l2']*100:5.2f}% (pers {va['persistence']*100:5.2f}%) "
                  f"skill {va['skill']*100:+6.2f}% | {rec['elapsed_s']:.0f}s", flush=True)
            if va["rel_l2"] < best:
                best = va["rel_l2"]
                torch.save({"model_state": model.state_dict(),
                            "model_config": model.config(),
                            "stats": {k: v.cpu().numpy().ravel().tolist()
                                      for k, v in zip(("mu_u", "sd_u", "mu_d", "sd_d"), st)},
                            "split": {"train": split.train, "val": split.val},
                            "channels": keep,
                            "val_runs": [names[i] for i in val_ids],
                            "args": vars(args), "val": va, "epoch": epoch + 1},
                           out_dir / "best.pt")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nbest val rel L2 {best*100:.2f}%  saved to {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
