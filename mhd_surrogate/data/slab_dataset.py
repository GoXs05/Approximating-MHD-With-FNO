"""Full-domain training pairs held in memory, with periodic roll augmentation.

The earlier patch dataset cut random 32^3 sub-boxes out of the volume. An FNO
is built on an FFT, so it assumes the input is periodic. The full 128^2 domain
is periodic. A sub-box is not, so patch training fed the operator boundaries
that contradict its own basis.

This dataset keeps the whole periodic domain and augments with random rolls
instead. A roll is an exact symmetry of a periodic box, so it adds real
training diversity without inventing data.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch


@dataclass
class Split:
    train: List[int]
    val: List[int]


def interleaved_split(n_pairs: int, val_fraction: float = 0.2) -> Split:
    """Hold out evenly spaced snapshots from across the whole trajectory.

    This measures interpolation between states the model has seen either side
    of, which is a weaker claim than time_split. Useful as a diagnostic to
    separate "cannot generalize at all" from "cannot extrapolate forward".
    """
    stride = max(2, int(round(1.0 / max(val_fraction, 1e-9))))
    val = list(range(stride // 2, n_pairs, stride))
    train = [i for i in range(n_pairs) if i not in set(val)]
    return Split(train=train, val=val)


def blocked_split(n_pairs: int, val_fraction: float = 0.2,
                  start_fraction: float = 0.5, gap: int = 1) -> Split:
    """Hold out a contiguous block of pairs, with a buffer so no state leaks.

    Pair i is built from states U[i] and U[i+1]. Neighbouring pairs therefore
    share a state, so an interleaved holdout still shows the model both
    endpoints of every validation pair through its neighbours. Dropping `gap`
    pairs on each side of the block removes that overlap, which makes this the
    honest single-trajectory protocol: the held-out states appear nowhere in
    training, while the block still sits inside the trajectory rather than only
    at the end.
    """
    n_val = max(1, int(round(n_pairs * val_fraction)))
    start = int(round((n_pairs - n_val) * start_fraction))
    val = list(range(start, start + n_val))
    blocked = set(range(start - gap, start + n_val + gap))
    train = [i for i in range(n_pairs) if i not in blocked]
    return Split(train=train, val=val)


def time_split(n_pairs: int, val_fraction: float = 0.2) -> Split:
    """Hold out the tail of the trajectory.

    A random split would let the model interpolate between neighbouring
    snapshots it has already seen. Holding out the tail asks the harder and more
    honest question of whether it can carry a state forward into time it has
    never been trained on.
    """
    n_val = max(1, int(round(n_pairs * val_fraction)))
    n_train = n_pairs - n_val
    return Split(train=list(range(n_train)), val=list(range(n_train, n_pairs)))


class SlabPairs:
    """Holds (U_t, dU) for every consecutive pair of a cached slab run."""

    def __init__(self, U: np.ndarray, device: torch.device = torch.device("cpu")):
        # U: (T, C, Z, Y, X)
        if U.ndim != 5:
            raise ValueError(f"expected (T, C, Z, Y, X), got {U.shape}")
        self.U = torch.as_tensor(np.asarray(U, dtype=np.float32), device=device)
        self.n_pairs = self.U.shape[0] - 1
        if self.n_pairs < 1:
            raise ValueError("need at least two snapshots to form a pair")

    def get(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.U[idx]
        y = self.U[idx + 1] - self.U[idx]
        return x, y

    def batch(self, indices, generator: torch.Generator = None,
              augment: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for i in indices:
            x, y = self.get(int(i))
            if augment:
                ny, nx = x.shape[-2], x.shape[-1]
                sy = int(torch.randint(ny, (1,), generator=generator, device=x.device))
                sx = int(torch.randint(nx, (1,), generator=generator, device=x.device))
                x = torch.roll(x, shifts=(sy, sx), dims=(-2, -1))
                y = torch.roll(y, shifts=(sy, sx), dims=(-2, -1))
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)


def channel_stats(pairs: SlabPairs, indices: List[int]):
    """Per-channel mean and std of U and dU over the given pairs only.

    Fitting on train indices alone is what keeps validation honest.
    """
    xs, ys = pairs.batch(indices, augment=False)
    dims = (0, 2, 3, 4)
    return (
        (xs.mean(dims).double().cpu().numpy(), xs.std(dims).double().cpu().numpy()),
        (ys.mean(dims).double().cpu().numpy(), ys.std(dims).double().cpu().numpy()),
    )
