import argparse
import glob
import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

import h5py
import numpy as np


@dataclass
class FileRecord:
    run_id: str
    path: str
    time: float
    cycle: int
    shape: tuple  # (C, D, H, W) ideally, or (D,H,W) if stored differently
    num_vars: int


def infer_run_id(path: str) -> str:
    """Take everything before .outX.NNNNN as the run id.

    ot3d_128.out1.00012.athdf -> ot3d_128
    """
    base = os.path.basename(path)
    parts = base.split(".")
    if len(parts) >= 4 and parts[-1] == "athdf":
        return parts[0]
    # fall back to the parent folder name
    return os.path.basename(os.path.dirname(path)) or "run"


def read_athdf_metadata(path: str, base_dir: Optional[str] = None) -> FileRecord:
    with h5py.File(path, "r") as f:
        time = float(f.attrs.get("Time", np.nan))
        cycle = int(f.attrs.get("NumCycles", -1))

        # DatasetNames is an attr, e.g. ["prim","B"] or ["hydro"]
        dataset_names = []
        if "DatasetNames" in f.attrs:
            raw = f.attrs["DatasetNames"]
            dataset_names = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
                             for x in raw]

        # the cell-centered dataset is named after the output's variable= setting
        candidate = None
        for name in ["prim", "cons", "hydro"]:
            if name in f:
                candidate = name
                break
        if candidate is None and dataset_names:
            for name in dataset_names:
                if name in f:
                    candidate = name
                    break
        if candidate is None:
            raise RuntimeError(f"Could not find a cell dataset in {path}. Keys: {list(f.keys())}")

        dset = f[candidate]  # shape usually (num_vars, num_blocks, nx3, nx2, nx1)
        shape = tuple(dset.shape)
        num_vars = int(shape[0]) if len(shape) >= 1 else -1

    run_id = infer_run_id(path)

    # relative paths keep the index portable across machines
    # mhd_surrogate.io.pairs resolves them against the index location
    stored = os.path.abspath(path)
    if base_dir is not None:
        try:
            stored = os.path.relpath(stored, os.path.abspath(base_dir))
        except ValueError:
            # different Windows drive, so no relative path exists
            pass
    stored = stored.replace(os.sep, "/")

    return FileRecord(run_id=run_id, path=stored, time=time, cycle=cycle,
                      shape=shape, num_vars=num_vars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Folder to scan for *.athdf")
    ap.add_argument("--pattern", default="**/*.athdf", help="Glob pattern relative to root")
    ap.add_argument("--out", default="index.jsonl", help="Output index file (jsonl)")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    paths = glob.glob(os.path.join(root, args.pattern), recursive=True)
    paths = [p for p in paths if p.lower().endswith(".athdf")]
    paths.sort()

    print(f"Found {len(paths)} .athdf files under {root}")

    base_dir = os.path.dirname(os.path.abspath(args.out)) or os.getcwd()

    n_ok = 0
    with open(args.out, "w", encoding="utf-8") as w:
        for p in paths:
            try:
                rec = read_athdf_metadata(p, base_dir=base_dir)
                w.write(json.dumps(asdict(rec)) + "\n")
                n_ok += 1
            except Exception as e:
                print(f"[skip] {p}: {e}")

    print(f"Wrote {n_ok} records to {args.out}")


if __name__ == "__main__":
    main()
