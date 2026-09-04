import pytest
import torch
import torch.nn.functional as F

from mhd_surrogate.train.loss import spectral_mse


def _fields(h=32, w=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(2, 3, 1, h, w, generator=g)
    true = torch.randn(2, 3, 1, h, w, generator=g)
    return pred, true


@pytest.mark.parametrize("shape", [(16, 16), (32, 32), (8, 16), (128, 128)])
def test_s_zero_is_plain_mse(shape):
    pred, true = _fields(*shape)
    # s=0 short-circuits, so compare the weighted path against MSE directly
    resid_loss = spectral_mse(pred, true, s=0.0)
    assert torch.allclose(resid_loss, F.mse_loss(pred, true))


@pytest.mark.parametrize("shape", [(16, 16), (32, 32), (8, 16)])
def test_weighted_path_reduces_to_mse_at_tiny_s(shape):
    """Parseval bookkeeping is right only if s->0 recovers MSE through the FFT path."""
    pred, true = _fields(*shape)
    got = spectral_mse(pred, true, s=1e-12)
    assert torch.allclose(got, F.mse_loss(pred, true), rtol=1e-5, atol=1e-7)


def test_high_frequency_error_costs_more_than_low():
    h = w = 32
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    true = torch.zeros(1, 1, 1, h, w)

    lo = torch.sin(2 * torch.pi * xx / w).float()[None, None, None]
    hi = torch.sin(2 * torch.pi * 12 * xx / w).float()[None, None, None]
    # same MSE, different scale
    assert torch.allclose(F.mse_loss(lo, true), F.mse_loss(hi, true), rtol=1e-5)

    assert spectral_mse(hi, true, s=1.0) > 10 * spectral_mse(lo, true, s=1.0)


def test_larger_s_tilts_further_toward_small_scales():
    """What must grow with s is the cost of a small-scale error relative to a
    large-scale one. The absolute scale does not, since the weights are held at
    mean 1 and higher s concentrates them on the corner modes."""
    h = w = 32
    _, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    true = torch.zeros(1, 1, 1, h, w)
    lo = torch.sin(2 * torch.pi * xx / w).float()[None, None, None]
    hi = torch.sin(2 * torch.pi * 12 * xx / w).float()[None, None, None]

    ratios = [float(spectral_mse(hi, true, s=s) / spectral_mse(lo, true, s=s))
              for s in (0.25, 0.5, 1.0, 2.0)]
    assert ratios == sorted(ratios)
    assert ratios[0] > 1.0


def test_gradient_flows():
    pred, true = _fields(16, 16)
    pred.requires_grad_(True)
    spectral_mse(pred, true, s=0.5).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_zero_residual_is_zero_loss():
    pred, _ = _fields(16, 16)
    assert float(spectral_mse(pred, pred.clone(), s=1.0)) == pytest.approx(0.0, abs=1e-12)
