"""Print metadata and per-channel statistics for one Athena++ snapshot.

Usage:
    python scripts/inspect_snapshot.py [path/to/file.athdf]

With no argument, reads the first .athdf found under data/.
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mhd_surrogate.io.athena_reader import load_athdf_primitives_with_meta, summarize_tensor

CHANNEL_ORDER = ("rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz")


def _default_athdf_path() -> Path:
    data_dir = REPO_ROOT / "data"
    candidates = sorted(data_dir.glob("*.athdf"))
    if not candidates:
        raise SystemExit(
            f"No .athdf files found under {data_dir}.\n"
            "Generate data with scripts/make_data.sh, or pass a path explicitly."
        )
    return candidates[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=None, help="Path to an .athdf file")
    args = ap.parse_args()

    path = Path(args.path) if args.path else _default_athdf_path()
    U, meta = load_athdf_primitives_with_meta(path, channel_order=CHANNEL_ORDER)

    print(f"file:        {path}")
    print(f"time:        {meta.time}")
    print(f"cycles:      {meta.num_cycles}")
    print(f"root grid:   {meta.root_grid_size}   meshblock: {meta.meshblock_size}"
          f"   blocks: {meta.num_meshblocks}")
    print(f"variables:   {meta.variable_names}")
    print(f"U shape:     {U.shape}  dtype: {U.dtype}")
    print()
    summarize_tensor(U, CHANNEL_ORDER)


if __name__ == "__main__":
    main()
