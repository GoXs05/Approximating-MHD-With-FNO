import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mhd_surrogate.eval.rollout import run_rollout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Path to index.jsonl")
    ap.add_argument("--stats", required=True, help="Path to stats.json")
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint.pt")
    ap.add_argument("--run_id", required=True, help="Run id to rollout")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", default="outputs/rollout", help="Output folder")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    metrics = run_rollout(
        index_path=args.index,
        stats_path=args.stats,
        checkpoint_path=args.checkpoint,
        out_dir=args.out,
        run_id=args.run_id,
        steps=args.steps,
        device=args.device,
    )
    print("rollout metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
