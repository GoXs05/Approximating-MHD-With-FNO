"""Training pairs drawn from many trajectories, so whole runs can be held out.

With a single trajectory there is no clean holdout. Every state either sits
next to a training state, which leaks it through the shared endpoint, or lies
past the end of training time, which asks the model to extrapolate into
dynamics it has never seen. Neither measures what a surrogate is for.

Holding out entire trajectories removes both problems. The held-out run shares
no state with training, and it covers the same time range, so validation
measures generalization across initial conditions rather than across time.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch

from mhd_surrogate.data.slab_dataset import Split


@dataclass
class RunIndex:
    run: int
    t: int


class EnsemblePairs:
    """Consecutive (U_t, dU) pairs pooled across several runs."""

    def __init__(self, runs: Sequence[np.ndarray], device: torch.device = torch.device("cpu")):
        if len(runs) == 0:
            raise ValueError("need at least one run")
        self.runs = [torch.as_tensor(np.asarray(r, dtype=np.float32), device=device)
                     for r in runs]
        shapes = {tuple(r.shape[1:]) for r in self.runs}
        if len(shapes) != 1:
            raise ValueError(f"runs disagree on state shape: {shapes}")
        self.index: List[RunIndex] = [
            RunIndex(r, t) for r, run in enumerate(self.runs) for t in range(run.shape[0] - 1)
        ]

    @property
    def n_pairs(self) -> int:
        return len(self.index)

    @property
    def n_runs(self) -> int:
        return len(self.runs)

    def get(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ri = self.index[i]
        run = self.runs[ri.run]
        return run[ri.t], run[ri.t + 1] - run[ri.t]

    def batch(self, indices, generator: torch.Generator = None, augment: bool = False):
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


def run_split(pairs: EnsemblePairs, val_runs: Sequence[int]) -> Split:
    """Hold out every pair belonging to the named runs."""
    val_set = set(val_runs)
    if not val_set <= set(range(pairs.n_runs)):
        raise ValueError(f"val_runs {sorted(val_set)} outside 0..{pairs.n_runs-1}")
    train = [i for i, ri in enumerate(pairs.index) if ri.run not in val_set]
    val = [i for i, ri in enumerate(pairs.index) if ri.run in val_set]
    if not train or not val:
        raise ValueError("split left one side empty")
    return Split(train=train, val=val)


def live_channels(runs: Sequence[np.ndarray], tol: float = 1e-10) -> List[int]:
    """Channels that actually vary. The rest carry no signal to learn.

    The 2D vortex extruded on a 3D mesh leaves vel3 and Bcc3 at ~1e-16, so their
    normalization std is a clamp floor and the model spends width learning to
    emit noise. Detected rather than hardcoded, so a genuinely 3D run keeps all
    eight.
    """
    keep = []
    for c in range(runs[0].shape[1]):
        scale = max(float(np.abs(np.asarray(r[:, c])).max()) for r in runs)
        if scale > tol:
            keep.append(c)
    if not keep:
        raise ValueError("every channel looks constant, refusing to drop all of them")
    return keep


def load_ensemble(root: str, pattern: str = "seed*/slabs.npz") -> Tuple[List[np.ndarray], List[str]]:
    paths = sorted(Path(root).glob(pattern))
    if not paths:
        raise SystemExit(f"no cached runs matching {pattern} under {root}")
    runs, names = [], []
    for p in paths:
        runs.append(np.load(p)["U"])
        names.append(p.parent.name)
    return runs, names


def channel_stats(pairs: EnsemblePairs, indices: Sequence[int], chunk: int = 64):
    """Per-channel mean and std of U and dU over the given pairs only."""
    n = 0
    s_x = sq_x = s_y = sq_y = None
    for start in range(0, len(indices), chunk):
        xs, ys = pairs.batch(indices[start:start + chunk], augment=False)
        b = xs.shape[0] * xs.shape[2] * xs.shape[3] * xs.shape[4]
        fx = xs.double().sum((0, 2, 3, 4)), (xs.double() ** 2).sum((0, 2, 3, 4))
        fy = ys.double().sum((0, 2, 3, 4)), (ys.double() ** 2).sum((0, 2, 3, 4))
        if s_x is None:
            s_x, sq_x = fx
            s_y, sq_y = fy
        else:
            s_x, sq_x = s_x + fx[0], sq_x + fx[1]
            s_y, sq_y = s_y + fy[0], sq_y + fy[1]
        n += b
    def ms(s, sq):
        mean = s / n
        return mean.cpu().numpy(), torch.sqrt((sq / n - mean ** 2).clamp_min(0)).cpu().numpy()
    return ms(s_x, sq_x), ms(s_y, sq_y)
