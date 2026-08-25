from typing import Dict

import torch


def _grad_1d(f: torch.Tensor, spacing: float, dim: int) -> torch.Tensor:
    g = torch.zeros_like(f)

    # a length-1 axis carries no gradient information, and the one-sided stencils
    # below would index past the end. the derivative along it is zero.
    if f.shape[dim] < 2:
        return g

    slc_center = [slice(None)] * f.ndim
    slc_prev = [slice(None)] * f.ndim
    slc_next = [slice(None)] * f.ndim

    slc_center[dim] = slice(1, -1)
    slc_prev[dim] = slice(0, -2)
    slc_next[dim] = slice(2, None)
    g[tuple(slc_center)] = (f[tuple(slc_next)] - f[tuple(slc_prev)]) / (2.0 * spacing)

    slc_first = [slice(None)] * f.ndim
    slc_second = [slice(None)] * f.ndim
    slc_first[dim] = 0
    slc_second[dim] = 1
    g[tuple(slc_first)] = (f[tuple(slc_second)] - f[tuple(slc_first)]) / spacing

    slc_last = [slice(None)] * f.ndim
    slc_before_last = [slice(None)] * f.ndim
    slc_last[dim] = -1
    slc_before_last[dim] = -2
    g[tuple(slc_last)] = (f[tuple(slc_last)] - f[tuple(slc_before_last)]) / spacing

    return g


def extract_B(state: torch.Tensor) -> torch.Tensor:
    # state can be (B,8,D,H,W) or (8,D,H,W) or (B,3,D,H,W) or (3,D,H,W)
    if state.ndim == 5:
        if state.shape[1] == 3:
            return state
        if state.shape[1] >= 8:
            return state[:, 5:8]
    if state.ndim == 4:
        if state.shape[0] == 3:
            return state.unsqueeze(0)
        if state.shape[0] >= 8:
            return state[5:8].unsqueeze(0)
    raise ValueError(f"Unsupported state shape for B extraction: {state.shape}")


def divergence_B(state: torch.Tensor, dx: float = 1.0, dy: float = 1.0, dz: float = 1.0) -> torch.Tensor:
    B = extract_B(state)
    Bx, By, Bz = B[:, 0], B[:, 1], B[:, 2]
    dBx_dx = _grad_1d(Bx, dx, dim=-1)
    dBy_dy = _grad_1d(By, dy, dim=-2)
    dBz_dz = _grad_1d(Bz, dz, dim=-3)
    return dBx_dx + dBy_dy + dBz_dz


def divergence_metrics(state: torch.Tensor, dx: float = 1.0, dy: float = 1.0, dz: float = 1.0) -> Dict[str, torch.Tensor]:
    divB = divergence_B(state, dx=dx, dy=dy, dz=dz)
    abs_div = divB.abs()
    mean_abs = abs_div.mean()
    max_abs = abs_div.max()
    B = extract_B(state)
    B_mag = torch.sqrt((B ** 2).sum(dim=1, keepdim=False))
    norm = (B_mag.mean() / max(dx, dy, dz)).clamp_min(1e-12)
    normalized = mean_abs / norm
    return {"divB": divB, "mean_abs": mean_abs, "max_abs": max_abs, "normalized": normalized}
