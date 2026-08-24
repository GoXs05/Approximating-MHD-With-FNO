from typing import Dict

import torch

from mhd_surrogate.physics.divergence import divergence_metrics


def mass(state: torch.Tensor) -> torch.Tensor:
    if state.ndim == 5:
        rho = state[:, 0]
    else:
        rho = state[0].unsqueeze(0)
    return rho.mean()


def kinetic_energy(state: torch.Tensor) -> torch.Tensor:
    if state.ndim == 5:
        rho = state[:, 0]
        vx, vy, vz = state[:, 1], state[:, 2], state[:, 3]
    else:
        rho = state[0].unsqueeze(0)
        vx, vy, vz = state[1].unsqueeze(0), state[2].unsqueeze(0), state[3].unsqueeze(0)
    ke = 0.5 * rho * (vx ** 2 + vy ** 2 + vz ** 2)
    return ke.mean()


def magnetic_energy(state: torch.Tensor) -> torch.Tensor:
    if state.ndim == 5:
        Bx, By, Bz = state[:, 5], state[:, 6], state[:, 7]
    else:
        Bx, By, Bz = state[5].unsqueeze(0), state[6].unsqueeze(0), state[7].unsqueeze(0)
    me = 0.5 * (Bx ** 2 + By ** 2 + Bz ** 2)
    return me.mean()


def thermal_energy_proxy(state: torch.Tensor, gamma: float = 5.0 / 3.0) -> torch.Tensor:
    if state.ndim == 5:
        p = state[:, 4]
    else:
        p = state[4].unsqueeze(0)
    return (p / (gamma - 1.0)).mean()


def basic_diagnostics(state: torch.Tensor, dx: float = 1.0, dy: float = 1.0, dz: float = 1.0,
                      gamma: float = 5.0 / 3.0) -> Dict[str, torch.Tensor]:
    div = divergence_metrics(state, dx=dx, dy=dy, dz=dz)
    return {
        "mass": mass(state),
        "kinetic_energy": kinetic_energy(state),
        "magnetic_energy": magnetic_energy(state),
        "thermal_energy_proxy": thermal_energy_proxy(state, gamma=gamma),
        "divB_mean_abs": div["mean_abs"],
        "divB_max_abs": div["max_abs"],
        "divB_normalized": div["normalized"],
    }
