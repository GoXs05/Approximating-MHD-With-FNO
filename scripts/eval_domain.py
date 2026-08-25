"""Score a domain-trained checkpoint and time it against the Athena++ reference.

Reports one-step error, autoregressive rollout error, and inference throughput.
Every error is printed next to a persistence baseline, because relative L2 on
its own does not say whether the model beat doing nothing.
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

from mhd_surrogate.eval.metrics import per_channel_relative_l2, relative_l2, skill
from mhd_surrogate.models import FNO3d

CHANNELS = ("rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz")


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FNO3d(**ck["model_config"]).to(device).eval()
    model.load_state_dict(ck["model_state"])
    s = ck["stats"]
    def to(k):
        return torch.tensor(s[k], dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
    return model, (to("mu_u"), to("sd_u"), to("mu_d"), to("sd_d")), ck


def step(model, x, st):
    mu_u, sd_u, mu_d, sd_d = st
    return x + (model((x - mu_u) / sd_u) * sd_d + mu_d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="outputs/domain_run/best.pt")
    ap.add_argument("--cache", default="outputs/cache/slabs.npz")
    ap.add_argument("--rollout_start", type=int, default=0)
    ap.add_argument("--rollout_steps", type=int, default=50)
    ap.add_argument("--time_depth", type=int, default=128,
                    help="z-depth to time inference at, matching the simulated volume")
    ap.add_argument("--athena_seconds", type=float, default=None,
                    help="reference Athena++ wall seconds for the same time span")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model, st, ck = load_model(args.checkpoint, device)
    U = torch.as_tensor(np.load(args.cache, allow_pickle=True)["U"], device=device)
    split = ck["split"]
    print(f"checkpoint epoch {ck['epoch']} | device {device} | "
          f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params")
    print(f"split: {len(split['train'])} train pairs, {len(split['val'])} val pairs "
          f"({ck['args'].get('split','time')})\n")

    # ---- one step ----
    report = {}
    for name, idxs in (("train", split["train"]), ("val", split["val"])):
        e, p = [], []
        with torch.no_grad():
            for i in idxs:
                x, nxt = U[i][None], U[i + 1][None]
                e.append(relative_l2(step(model, x, st), nxt))
                p.append(relative_l2(x, nxt))
        e, p = float(np.mean(e)), float(np.mean(p))
        report[f"one_step_{name}"] = {"rel_l2": e, "persistence": p, "skill": skill(e, p)}
        print(f"one-step {name:5s}: rel L2 {e*100:6.2f}%   persistence {p*100:6.2f}%   "
              f"skill {skill(e,p)*100:+6.2f}%")

    # ---- per channel on val ----
    with torch.no_grad():
        pc = torch.stack([per_channel_relative_l2(step(model, U[i][None], st), U[i+1][None])
                          for i in split["val"]]).mean(0)
    print("\nper-channel val rel L2:")
    for n, v in zip(CHANNELS, pc.tolist()):
        print(f"  {n:>4s} {v*100:8.3f}%" + ("   (identically zero in this run)" if v != v or n in ("vz","Bz") else ""))
    report["per_channel_val"] = dict(zip(CHANNELS, pc.tolist()))

    # ---- rollout ----
    s0, n = args.rollout_start, min(args.rollout_steps, U.shape[0] - 1 - args.rollout_start)
    x = U[s0][None].clone()
    roll, pers = [], []
    with torch.no_grad():
        for k in range(n):
            x = step(model, x, st)
            truth = U[s0 + k + 1][None]
            roll.append(relative_l2(x, truth))
            pers.append(relative_l2(U[s0][None], truth))
    print(f"\nrollout from snapshot {s0}, {n} steps:")
    for k in (0, 4, 9, 19, min(49, n - 1)):
        if k < n:
            print(f"  step {k+1:3d}: rel L2 {roll[k]*100:7.2f}%   persistence {pers[k]*100:7.2f}%")
    report["rollout"] = {"start": s0, "rel_l2": roll, "persistence": pers}

    # ---- timing at full simulated depth ----
    D = args.time_depth
    vol = U[s0][:, :1].expand(-1, D, -1, -1)[None].contiguous()
    print(f"\ninference timing at {tuple(vol.shape[1:])}:")
    timings = {}
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        d = torch.device(dev_name)
        m2, st2, _ = load_model(args.checkpoint, d)
        v = vol.to(d)
        with torch.no_grad():
            for _ in range(2):
                step(m2, v, st2)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            reps = 5
            for _ in range(reps):
                step(m2, v, st2)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            per_step = (time.perf_counter() - t0) / reps
        total = per_step * n
        timings[dev_name] = {"per_step_s": per_step, "rollout_s": total}
        line = f"  {dev_name:4s}: {per_step*1e3:8.1f} ms/step   {n} steps = {total:7.2f} s"
        if args.athena_seconds:
            line += f"   speedup {args.athena_seconds/total:8.1f}x"
            timings[dev_name]["speedup"] = args.athena_seconds / total
        print(line)
        del m2, v
        if dev_name == "cuda":
            torch.cuda.empty_cache()
    report["timing"] = timings
    if args.athena_seconds:
        report["athena_seconds"] = args.athena_seconds

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
