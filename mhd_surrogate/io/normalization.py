import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from mhd_surrogate.data.patch_dataset import AthenaPatchDeltaDataset, PatchConfig
from mhd_surrogate.io.athena_reader import load_athdf_primitives
from mhd_surrogate.io.pairs import build_consecutive_pairs


@dataclass
class ChannelStats:
    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> Dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, list]) -> "ChannelStats":
        return cls(mean=np.asarray(d["mean"], dtype=np.float64),
                   std=np.asarray(d["std"], dtype=np.float64))


def _accumulate_stats(sum_c: torch.Tensor, sumsq_c: torch.Tensor, count: int,
                      batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
    # batch: (B, C, D, H, W)
    b, c = batch.shape[:2]
    elems = batch.numel() // c
    flat = batch.reshape(b, c, -1).double()
    sum_c = sum_c + flat.sum(dim=(0, 2))
    sumsq_c = sumsq_c + (flat ** 2).sum(dim=(0, 2))
    count += elems * b
    return sum_c, sumsq_c, count


def compute_channel_stats(
    loader: DataLoader,
    max_batches: int = 200,
    log_interval: int = 10,
) -> Tuple[ChannelStats, ChannelStats]:
    sum_x = None
    sumsq_x = None
    sum_y = None
    sumsq_y = None
    count = 0

    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        if log_interval and (i % log_interval == 0):
            print(f"[stats] batch {i+1}/{max_batches}")
        if sum_x is None:
            sum_x = torch.zeros(x.shape[1], dtype=torch.double)
            sumsq_x = torch.zeros(x.shape[1], dtype=torch.double)
            sum_y = torch.zeros(y.shape[1], dtype=torch.double)
            sumsq_y = torch.zeros(y.shape[1], dtype=torch.double)

        sum_x, sumsq_x, count = _accumulate_stats(sum_x, sumsq_x, count, x)
        sum_y, sumsq_y, _ = _accumulate_stats(sum_y, sumsq_y, 0, y)

    mean_x_t = sum_x / count
    var_x_t = (sumsq_x / count) - mean_x_t ** 2
    std_x_t = torch.sqrt(var_x_t.clamp_min(0.0))

    mean_y_t = sum_y / count
    var_y_t = (sumsq_y / count) - mean_y_t ** 2
    std_y_t = torch.sqrt(var_y_t.clamp_min(0.0))

    mean_x = mean_x_t.cpu().numpy()
    std_x = std_x_t.cpu().numpy()
    mean_y = mean_y_t.cpu().numpy()
    std_y = std_y_t.cpu().numpy()

    return ChannelStats(mean_x, std_x), ChannelStats(mean_y, std_y)


def normalize(x: torch.Tensor, stats: ChannelStats) -> torch.Tensor:
    mean = torch.as_tensor(stats.mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    std = torch.as_tensor(stats.std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    return (x - mean) / (std + 1e-8)


def denormalize(x: torch.Tensor, stats: ChannelStats) -> torch.Tensor:
    mean = torch.as_tensor(stats.mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    std = torch.as_tensor(stats.std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    return x * (std + 1e-8) + mean


def save_stats(path: str | Path, stats_u: ChannelStats, stats_du: ChannelStats) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"stats_U": stats_u.to_dict(), "stats_dU": stats_du.to_dict()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_stats(path: str | Path) -> Tuple[ChannelStats, ChannelStats]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return ChannelStats.from_dict(payload["stats_U"]), ChannelStats.from_dict(payload["stats_dU"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Path to index.jsonl")
    ap.add_argument("--out", required=True, help="Output stats json")
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--patches_per_pair", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_batches", type=int, default=200)
    ap.add_argument("--log_interval", type=int, default=10)
    args = ap.parse_args()

    pairs = build_consecutive_pairs(args.index)
    ds = AthenaPatchDeltaDataset(
        pairs=pairs,
        load_U=load_athdf_primitives,
        cfg=PatchConfig(P=args.P),
        patches_per_pair=args.patches_per_pair,
        seed=0,
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)

    stats_u, stats_du = compute_channel_stats(
        dl,
        max_batches=args.max_batches,
        log_interval=args.log_interval,
    )
    save_stats(args.out, stats_u, stats_du)
    print(f"Saved stats to {args.out}")


if __name__ == "__main__":
    main()
