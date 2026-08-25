"""Cache a z-slab of every indexed snapshot as one .npz array.

Only valid when the run is invariant along z, which this dataset is because
Athena++'s orszag_tang generator is the 2D vortex extruded along the third
axis. The script verifies that invariance and refuses to write if it fails.

Caching turns 6.4 GB of HDF5 into about 27 MB, which fits in memory and makes
training iterate in seconds instead of minutes.
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from mhd_surrogate.io.athena_reader import load_athdf_primitives
from mhd_surrogate.io.pairs import load_index_jsonl, resolve_index_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data_index.jsonl")
    ap.add_argument("--out", default="outputs/cache/slabs.npz")
    ap.add_argument("--nz", type=int, default=1, help="z-slab thickness to keep")
    ap.add_argument("--tol", type=float, default=0.0,
                    help="max allowed |U(z) - U(0)| before refusing to cache")
    args = ap.parse_args()

    recs = load_index_jsonl(args.index)
    base = Path(args.index).resolve().parent
    recs.sort(key=lambda r: (r.get("time", 0.0), r.get("cycle", 0)))

    slabs, times, cycles, run_ids = [], [], [], []
    for i, r in enumerate(recs):
        U, t, c = load_athdf_primitives(resolve_index_path(r["path"], base))
        dev = float(np.abs(U - U[:, :1]).max())
        if dev > args.tol:
            raise SystemExit(
                f"{r['path']} varies along z by {dev:.3e} (tol {args.tol:.3e}).\n"
                "This cache is only valid for a z-invariant run."
            )
        slabs.append(U[:, :args.nz].copy())
        times.append(t)
        cycles.append(c)
        run_ids.append(r["run_id"])
        print(f"[{i+1}/{len(recs)}] t={t:.4f}  z-deviation {dev:.1e}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, U=np.stack(slabs), time=np.array(times),
                        cycle=np.array(cycles), run_id=np.array(run_ids))
    arr = np.stack(slabs)
    print(f"\nwrote {out}  shape {arr.shape}  {out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
