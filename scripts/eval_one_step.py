import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mhd_surrogate.eval.one_step import run_one_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Path to index.jsonl")
    ap.add_argument("--stats", required=True, help="Path to stats.json")
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint.pt")
    ap.add_argument("--out", default="outputs/one_step", help="Output folder")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pair_index", type=int, default=0)
    args = ap.parse_args()

    metrics = run_one_step(
        index_path=args.index,
        stats_path=args.stats,
        checkpoint_path=args.checkpoint,
        out_dir=args.out,
        device=args.device,
        pair_index=args.pair_index,
    )
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
