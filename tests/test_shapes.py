"""Shape and round-trip checks that run without simulation data."""
import numpy as np
import pytest
import torch

from mhd_surrogate.data.patch_dataset import AthenaPatchDeltaDataset, PatchConfig
from mhd_surrogate.io.athena_reader import _stitch_blocks
from mhd_surrogate.io.normalization import ChannelStats, denormalize, normalize
from mhd_surrogate.io.pairs import PairRecord
from mhd_surrogate.models import FNO3d

# ---- meshblock stitching ----

def _block_decompose(full, meshblock_size):
    """Inverse of _stitch_blocks. Splits (nvar, nx3, nx2, nx1) into blocks."""
    mb_nx1, mb_nx2, mb_nx3 = meshblock_size
    nvar, nx3, nx2, nx1 = full.shape
    blocks, locs = [], []
    for lx3 in range(nx3 // mb_nx3):
        for lx2 in range(nx2 // mb_nx2):
            for lx1 in range(nx1 // mb_nx1):
                blocks.append(full[:,
                                   lx3 * mb_nx3:(lx3 + 1) * mb_nx3,
                                   lx2 * mb_nx2:(lx2 + 1) * mb_nx2,
                                   lx1 * mb_nx1:(lx1 + 1) * mb_nx1])
                locs.append((lx1, lx2, lx3))
    return np.stack(blocks, axis=1), np.asarray(locs, dtype=np.int64)


def test_stitch_blocks_round_trip():
    """Decomposing a volume into meshblocks and restitching must be lossless."""
    rng = np.random.default_rng(0)
    root, mb = (8, 8, 8), (4, 4, 4)
    full = rng.standard_normal((5, root[2], root[1], root[0])).astype(np.float32)
    blocked, locs = _block_decompose(full, mb)
    assert blocked.shape == (5, 8, 4, 4, 4)  # (nvar, nblocks, mb_nx3, mb_nx2, mb_nx1)
    restitched = _stitch_blocks(blocked, locs, root, mb)
    assert restitched.shape == full.shape
    np.testing.assert_array_equal(restitched, full)


def test_stitch_blocks_places_blocks_by_logical_location():
    """A single distinctive block must land at the offset its LogicalLocation names."""
    root, mb = (4, 4, 4), (2, 2, 2)
    blocked = np.zeros((1, 8, 2, 2, 2), dtype=np.float32)
    _, locs = _block_decompose(np.zeros((1, 4, 4, 4), dtype=np.float32), mb)
    target = 5
    blocked[0, target] = 7.0
    full = _stitch_blocks(blocked, locs, root, mb)
    lx1, lx2, lx3 = locs[target]
    assert full[0, lx3 * 2:(lx3 + 1) * 2, lx2 * 2:(lx2 + 1) * 2, lx1 * 2:(lx1 + 1) * 2].min() == 7.0
    assert full.sum() == 7.0 * 8


def test_stitch_blocks_rejects_indivisible_grid():
    blocked = np.zeros((1, 1, 3, 3, 3), dtype=np.float32)
    locs = np.zeros((1, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="divisible"):
        _stitch_blocks(blocked, locs, (7, 7, 7), (3, 3, 3))


# ---- normalization ----

def test_normalize_denormalize_round_trip():
    rng = np.random.default_rng(1)
    stats = ChannelStats(mean=rng.standard_normal(8), std=rng.uniform(0.5, 2.0, 8))
    x = torch.randn(2, 8, 4, 4, 4, dtype=torch.float64)
    back = denormalize(normalize(x, stats), stats)
    assert torch.allclose(back, x, atol=1e-9)


def test_normalize_standardizes_channels():
    x = torch.randn(4, 8, 8, 8, 8, dtype=torch.float64) * 3.0 + 5.0
    mean = x.mean(dim=(0, 2, 3, 4)).numpy()
    std = x.std(dim=(0, 2, 3, 4), unbiased=False).numpy()
    xn = normalize(x, ChannelStats(mean=mean, std=std))
    assert xn.mean(dim=(0, 2, 3, 4)).abs().max() < 1e-6
    assert (xn.std(dim=(0, 2, 3, 4), unbiased=False) - 1.0).abs().max() < 1e-6


def test_normalize_survives_degenerate_channel():
    """Constant channels (vel3/Bcc3 in the extruded 2D run) must not produce NaN/inf."""
    stats = ChannelStats(mean=np.zeros(8), std=np.zeros(8))
    xn = normalize(torch.zeros(1, 8, 2, 2, 2, dtype=torch.float64), stats)
    assert torch.isfinite(xn).all()


def test_channel_stats_dict_round_trip():
    stats = ChannelStats(mean=np.arange(8.0), std=np.arange(1.0, 9.0))
    back = ChannelStats.from_dict(stats.to_dict())
    np.testing.assert_allclose(back.mean, stats.mean)
    np.testing.assert_allclose(back.std, stats.std)


# ---- model ----

def test_fno_preserves_spatial_shape():
    model = FNO3d(width=8, depth=2, modes1=4, modes2=4, modes3=4)
    x = torch.randn(2, 8, 16, 16, 16)
    assert model(x).shape == (2, 8, 16, 16, 16)


@pytest.mark.parametrize("n", [8, 12, 16])
def test_fno_accepts_multiple_resolutions(n):
    """Training uses patches and rollout uses full volumes, so both must work."""
    model = FNO3d(width=8, depth=1, modes1=4, modes2=4, modes3=4)
    assert model(torch.randn(1, 8, n, n, n)).shape == (1, 8, n, n, n)


def test_fno_truncates_modes_below_grid_size():
    """Modes larger than the grid clamp instead of indexing out of bounds."""
    model = FNO3d(width=4, depth=1, modes1=32, modes2=32, modes3=32)
    assert model(torch.randn(1, 8, 8, 8, 8)).shape == (1, 8, 8, 8, 8)


def test_fno_output_is_finite_and_differentiable():
    model = FNO3d(width=8, depth=2, modes1=4, modes2=4, modes3=4)
    out = model(torch.randn(1, 8, 8, 8, 8))
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


# ---- patch dataset ----

def _fake_pair(tmp_path):
    return PairRecord(run_id="fake", path_t=str(tmp_path / "a"), path_tp1=str(tmp_path / "b"),
                      time_t=0.0, time_tp1=0.1, cycle_t=0, cycle_tp1=1)


def _fake_loader(volumes):
    def load(path):
        return volumes[path], 0.0, 0
    return load


def test_patch_dataset_shapes_and_delta_target(tmp_path):
    rng = np.random.default_rng(2)
    pair = _fake_pair(tmp_path)
    U_t = rng.standard_normal((8, 16, 16, 16)).astype(np.float32)
    U_tp1 = rng.standard_normal((8, 16, 16, 16)).astype(np.float32)
    ds = AthenaPatchDeltaDataset(
        pairs=[pair], load_U=_fake_loader({pair.path_t: U_t, pair.path_tp1: U_tp1}),
        cfg=PatchConfig(P=8), patches_per_pair=5, seed=0,
    )
    assert len(ds) == 5
    x, y = ds[0]
    assert x.shape == (8, 8, 8, 8) and y.shape == (8, 8, 8, 8)
    assert x.dtype == torch.float32 and y.dtype == torch.float32
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    # y must be the delta at the same corner x was cut from
    delta = U_tp1 - U_t
    match = any(
        np.allclose(x.numpy(), U_t[:, z:z + 8, h:h + 8, w:w + 8])
        and np.allclose(y.numpy(), delta[:, z:z + 8, h:h + 8, w:w + 8])
        for z in range(9) for h in range(9) for w in range(9)
    )
    assert match, "patch x and target y were cut from different corners"


def test_patch_dataset_rejects_undersized_volume(tmp_path):
    pair = _fake_pair(tmp_path)
    small = np.zeros((8, 4, 4, 4), dtype=np.float32)
    ds = AthenaPatchDeltaDataset(
        pairs=[pair], load_U=_fake_loader({pair.path_t: small, pair.path_tp1: small}),
        cfg=PatchConfig(P=8), patches_per_pair=1, seed=0,
    )
    with pytest.raises(ValueError, match="too small"):
        _ = ds[0]


def test_patch_dataset_rejects_empty_pairs():
    with pytest.raises(ValueError, match="No pairs"):
        AthenaPatchDeltaDataset(pairs=[], load_U=lambda p: None, cfg=PatchConfig(P=8))
