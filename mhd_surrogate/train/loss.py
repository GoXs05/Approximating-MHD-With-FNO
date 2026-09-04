from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from mhd_surrogate.io.normalization import ChannelStats, denormalize
from mhd_surrogate.physics.divergence import divergence_metrics


@dataclass
class LossConfig:
    div_lambda: float = 1e-4


@lru_cache(maxsize=16)
def _sobolev_weights(h: int, w: int, s: float, device: str, dtype: torch.dtype):
    """Per-mode weight (1 + |k|^2)^s for an rfft2 spectrum, scaled to mean 1.

    rfft2 drops the redundant half of the x spectrum, so every column except DC
    and Nyquist stands for two modes. Carrying that multiplicity is what makes
    s=0 come out exactly equal to MSE.
    """
    dev = torch.device(device)
    ky = torch.fft.fftfreq(h, 1.0 / h, device=dev, dtype=dtype)
    kx = torch.fft.rfftfreq(w, 1.0 / w, device=dev, dtype=dtype)

    mult = torch.full((w // 2 + 1,), 2.0, device=dev, dtype=dtype)
    mult[0] = 1.0
    if w % 2 == 0:
        mult[-1] = 1.0

    weight = (1.0 + ky[:, None] ** 2 + kx[None, :] ** 2) ** s
    weight = weight * (mult.sum() * h / (mult[None, :] * weight).sum())
    return weight * mult[None, :]


def spectral_mse(pred: torch.Tensor, true: torch.Tensor, s: float = 0.0) -> torch.Tensor:
    """MSE reweighted by wavenumber, over the trailing two axes.

    Plain MSE weights every mode by its power, so the gradient is dominated by
    the few large scales that hold most of it. Raising s tilts the budget toward
    smaller scales. s=0 is MSE.
    """
    if s == 0.0:
        return F.mse_loss(pred, true)

    resid = pred - true
    h, w = resid.shape[-2], resid.shape[-1]
    weight = _sobolev_weights(h, w, float(s), str(resid.device), torch.float32)
    r_ft = torch.fft.rfft2(resid, dim=(-2, -1))
    return (weight * (r_ft.real ** 2 + r_ft.imag ** 2)).sum() / (
        resid.numel() * h * w)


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
