import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from mhd_surrogate.data.patch_dataset import AthenaPatchDeltaDataset, PatchConfig
from mhd_surrogate.io.athena_reader import load_athdf_primitives
from mhd_surrogate.io.normalization import load_stats
from mhd_surrogate.io.pairs import build_consecutive_pairs
from mhd_surrogate.models import FNO3d
from mhd_surrogate.train.loss import LossConfig
from mhd_surrogate.train.trainer import TrainConfig, train_model
from mhd_surrogate.utils.device import get_device
from mhd_surrogate.utils.seed import set_global_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Path to index.jsonl")
    ap.add_argument("--stats", required=True, help="Path to stats.json")
    ap.add_argument("--out", default="outputs/train", help="Output folder")
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--patches_per_pair", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--div_lambda", type=float, default=1e-4)
    ap.add_argument("--log_interval", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cpu or cuda")
    args = ap.parse_args()

    set_global_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()

    pairs = build_consecutive_pairs(args.index)
    ds = AthenaPatchDeltaDataset(
        pairs=pairs,
        load_U=load_athdf_primitives,
        cfg=PatchConfig(P=args.P),
        patches_per_pair=args.patches_per_pair,
        seed=args.seed,
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)

    stats_u, stats_du = load_stats(args.stats)
    model = FNO3d()
    train_cfg = TrainConfig(epochs=args.epochs, lr=args.lr, log_interval=args.log_interval)
    loss_cfg = LossConfig(div_lambda=args.div_lambda)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = train_model(model, dl, stats_u, stats_du, device, train_cfg, loss_cfg, log_dir=str(out_dir))

    ckpt = {
        "model_state": model.state_dict(),
        "metrics": metrics,
        "stats_path": str(Path(args.stats).resolve()),
    }
    torch.save(ckpt, out_dir / "checkpoint.pt")
    print(f"Saved checkpoint to {out_dir / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
