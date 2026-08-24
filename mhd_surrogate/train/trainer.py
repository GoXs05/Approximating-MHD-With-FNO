import time
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader

from mhd_surrogate.io.normalization import ChannelStats, normalize
from mhd_surrogate.train.loss import LossConfig, compute_loss
from mhd_surrogate.utils.logging import setup_logger


@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    log_interval: int = 20


def _to_device(batch: Tuple[torch.Tensor, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return x.to(device), y.to(device)


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    stats_u: ChannelStats,
    stats_du: ChannelStats,
    device: torch.device,
    train_cfg: TrainConfig,
    loss_cfg: LossConfig,
    log_dir: str | None = None,
) -> Dict[str, float]:
    logger = setup_logger("train", log_dir=log_dir)
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    global_step = 0
    last_metrics = {}
    for epoch in range(train_cfg.epochs):
        epoch_start = time.time()
        num_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader):
            x, y = _to_device(batch, device)
            x_norm = normalize(x, stats_u)
            y_norm = normalize(y, stats_du)

            pred_norm = model(x_norm)
            loss, metrics = compute_loss(pred_norm, y_norm, x, stats_u, stats_du, loss_cfg)

            opt.zero_grad()
            loss.backward()
            if train_cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            opt.step()

            global_step += 1
            last_metrics = {k: float(v.item()) for k, v in metrics.items()}
            if batch_idx % train_cfg.log_interval == 0:
                logger.info(
                    f"epoch={epoch} batch={batch_idx+1}/{num_batches} step={global_step} "
                    f"loss={last_metrics['loss']:.6e} "
                    f"mse={last_metrics['mse']:.6e} div={last_metrics['div_loss']:.6e}"
                )
        logger.info(f"epoch={epoch} done in {time.time() - epoch_start:.1f}s")

    return last_metrics
