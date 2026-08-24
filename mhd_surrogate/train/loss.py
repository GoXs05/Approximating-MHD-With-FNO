from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from mhd_surrogate.io.normalization import ChannelStats, denormalize
from mhd_surrogate.physics.divergence import divergence_metrics


@dataclass
class LossConfig:
    div_lambda: float = 1e-4


def compute_loss(
    dU_pred_norm: torch.Tensor,
    dU_true_norm: torch.Tensor,
    U_t: torch.Tensor,
    stats_u: ChannelStats,
    stats_du: ChannelStats,
    cfg: LossConfig,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    mse = F.mse_loss(dU_pred_norm, dU_true_norm)

    dU_pred = denormalize(dU_pred_norm, stats_du)
    U_next_pred = U_t + dU_pred
    div = divergence_metrics(U_next_pred)
    div_loss = (div["divB"] ** 2).mean()

    loss = mse + cfg.div_lambda * div_loss
    metrics = {
        "loss": loss.detach(),
        "mse": mse.detach(),
        "div_loss": div_loss.detach(),
        "divB_mean_abs": div["mean_abs"].detach(),
        "divB_max_abs": div["max_abs"].detach(),
        "divB_normalized": div["normalized"].detach(),
    }
    return loss, metrics
