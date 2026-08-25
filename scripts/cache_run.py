"""Cache one Athena++ run directory to a small .npz of z-slabs.

Used by sim/make_ensemble.sh right after each trajectory finishes, so the raw
.athdf files can be deleted and peak disk stays bounded.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from mhd_surrogate.io.athena_reader import load_athdf_primitives


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="directory holding one run's .athdf files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nz", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-12,
                    help="max allowed |U(z) - U(0)| before refusing to cache")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dir, "*.athdf")))
    if not paths:
        raise SystemExit(f"no .athdf files in {args.dir}")

    slabs, times, cycles = [], [], []
    for p in paths:
        U, t, c = load_athdf_primitives(p)
        dev = float(np.abs(U - U[:, :1]).max())
        if dev > args.tol:
            raise SystemExit(f"{p} varies along z by {dev:.3e}, cache would lose information")
        slabs.append(U[:, :args.nz].copy())
        times.append(t)
        cycles.append(c)

    order = np.argsort(times)
    arr = np.stack(slabs)[order]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, U=arr, time=np.array(times)[order],
                        cycle=np.array(cycles)[order])
    print(f"cached {len(paths)} snapshots -> {args.out}  shape {arr.shape}")


if __name__ == "__main__":
    main()
