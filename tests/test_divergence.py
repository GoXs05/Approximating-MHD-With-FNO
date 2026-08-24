"""Divergence operator checks against analytically known fields."""
import math

import pytest
import torch

from mhd_surrogate.physics.divergence import divergence_B, divergence_metrics, extract_B


def _grid(n: int, L: float = 2.0 * math.pi):
    """Coordinate grid and spacing, shaped (n, n, n) in (z, y, x) order."""
    dx = L / n
    ax = torch.arange(n, dtype=torch.float64) * dx
    z, y, x = torch.meshgrid(ax, ax, ax, indexing="ij")
    return x, y, z, dx


def _state_from_B(Bx, By, Bz):
    """Pack a B field into a full 8-channel state tensor (B, 8, D, H, W)."""
    state = torch.zeros((1, 8) + Bx.shape, dtype=Bx.dtype)
    state[0, 5], state[0, 6], state[0, 7] = Bx, By, Bz
    return state


def _interior(t: torch.Tensor) -> torch.Tensor:
    """Drop the one-sided boundary stencils, which are first-order accurate."""
    return t[..., 1:-1, 1:-1, 1:-1]


def test_uniform_field_is_divergence_free():
    Bx = torch.full((8, 8, 8), 3.0, dtype=torch.float64)
    state = _state_from_B(Bx, torch.zeros_like(Bx), torch.zeros_like(Bx))
    div = divergence_B(state, dx=0.1, dy=0.1, dz=0.1)
    assert torch.allclose(div, torch.zeros_like(div), atol=1e-12)


def test_solenoidal_field_is_divergence_free():
    """B = (sin y, sin z, sin x) has div B == 0 exactly."""
    n = 32
    x, y, z, dx = _grid(n)
    state = _state_from_B(torch.sin(y), torch.sin(z), torch.sin(x))
    div = divergence_B(state, dx=dx, dy=dx, dz=dx)
    assert _interior(div).abs().max() < 1e-12


def test_known_nonsolenoidal_divergence_matches_analytic():
    """B = (sin x, sin y, sin z)  =>  div B = cos x + cos y + cos z."""
    n = 64
    x, y, z, dx = _grid(n)
    state = _state_from_B(torch.sin(x), torch.sin(y), torch.sin(z))
    div = divergence_B(state, dx=dx, dy=dx, dz=dx)
    expected = torch.cos(x) + torch.cos(y) + torch.cos(z)
    err = (_interior(div) - _interior(expected.unsqueeze(0))).abs().max()
    # central differences are second order, so error goes as dx^2
    assert err < dx ** 2


def test_central_difference_is_second_order():
    """Halving the spacing should cut the error by roughly 4x."""
    errs = []
    for n in (32, 64):
        x, y, z, dx = _grid(n)
        state = _state_from_B(torch.sin(x), torch.sin(y), torch.sin(z))
        div = divergence_B(state, dx=dx, dy=dx, dz=dx)
        expected = torch.cos(x) + torch.cos(y) + torch.cos(z)
        errs.append((_interior(div) - _interior(expected.unsqueeze(0))).abs().max().item())
    assert errs[0] / errs[1] > 3.5


def test_spacing_scales_divergence():
    """divB scales as 1/dx. Guards against the dx=1.0 default going unnoticed."""
    n = 16
    x, y, z, _ = _grid(n)
    state = _state_from_B(torch.sin(x), torch.sin(y), torch.sin(z))
    d1 = divergence_B(state, dx=1.0, dy=1.0, dz=1.0)
    d2 = divergence_B(state, dx=0.5, dy=0.5, dz=0.5)
    assert torch.allclose(d2, 2.0 * d1, atol=1e-10)


@pytest.mark.parametrize("shape", [(1, 8, 6, 6, 6), (8, 6, 6, 6), (1, 3, 6, 6, 6), (3, 6, 6, 6)])
def test_extract_B_accepts_supported_shapes(shape):
    B = extract_B(torch.zeros(shape))
    assert B.ndim == 5 and B.shape[1] == 3


def test_extract_B_rejects_bad_shape():
    with pytest.raises(ValueError):
        extract_B(torch.zeros(1, 5, 6, 6, 6))


def test_divergence_metrics_keys_and_nonnegativity():
    n = 16
    x, y, z, dx = _grid(n)
    state = _state_from_B(torch.sin(x), torch.sin(y), torch.sin(z))
    m = divergence_metrics(state, dx=dx, dy=dx, dz=dx)
    assert set(m) == {"divB", "mean_abs", "max_abs", "normalized"}
    assert m["mean_abs"] >= 0 and m["max_abs"] >= m["mean_abs"]
    assert torch.isfinite(m["normalized"])
