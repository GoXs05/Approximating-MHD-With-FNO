"""Error measures that compare the surrogate against a trivial baseline.

Relative L2 on its own says little. Persistence, meaning U_{t+1} = U_t, already
scores well when snapshots are closely spaced, so a surrogate is only useful
once it beats that. Skill reports the margin directly.
"""
from typing import Dict

import torch


def relative_l2(pred: torch.Tensor, true: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(pred - true) / torch.linalg.vector_norm(true))


def per_channel_relative_l2(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(pred.ndim))
    dims = dims[:1] + dims[2:]
    num = torch.sqrt(((pred - true) ** 2).sum(dims))
    den = torch.sqrt((true ** 2).sum(dims)).clamp_min(1e-30)
    return num / den


def skill(pred_err: float, baseline_err: float) -> float:
    """Fraction of the baseline error removed. 0 means no better than baseline."""
    if baseline_err <= 0:
        return float("nan")
    return 1.0 - pred_err / baseline_err


def one_step_report(pred: torch.Tensor, U_t: torch.Tensor,
                    U_next: torch.Tensor) -> Dict[str, float]:
    model_err = relative_l2(pred, U_next)
    pers_err = relative_l2(U_t, U_next)
    return {
        "rel_l2": model_err,
        "persistence_rel_l2": pers_err,
        "skill": skill(model_err, pers_err),
    }
