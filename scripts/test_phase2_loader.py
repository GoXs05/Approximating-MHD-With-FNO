import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import torch
from torch.utils.data import DataLoader

from mhd_surrogate.data.patch_dataset import AthenaPatchDeltaDataset, PatchConfig

# load_U must return (U, time, cycle) with U shaped (8, D, H, W)
from mhd_surrogate.io.athena_reader import load_athdf_primitives
from mhd_surrogate.io.pairs import build_consecutive_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Path to index.jsonl from build_index.py")
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patches_per_pair", type=int, default=50)
    args = ap.parse_args()

    pairs = build_consecutive_pairs(args.index)
    print(f"Pairs: {len(pairs)}")

    ds = AthenaPatchDeltaDataset(
        pairs=pairs,
        load_U=load_athdf_primitives,
        cfg=PatchConfig(P=args.P),
        patches_per_pair=args.patches_per_pair,
        seed=0,
    )

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)

    x, y = next(iter(dl))
    print("x:", tuple(x.shape), x.dtype, "finite:", torch.isfinite(x).all().item())
    print("y:", tuple(y.shape), y.dtype, "finite:", torch.isfinite(y).all().item())

    print("x mean/std:", x.mean().item(), x.std().item())
    print("y mean/std:", y.mean().item(), y.std().item())


if __name__ == "__main__":
    main()
