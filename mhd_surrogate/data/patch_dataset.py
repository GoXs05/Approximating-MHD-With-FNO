import random
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from mhd_surrogate.io.pairs import PairRecord


@dataclass
class PatchConfig:
    P: int = 32
    channels: int = 8
    # corners are sampled inside the volume only, so no padding is needed


class AthenaPatchDeltaDataset(Dataset):
    """
    Returns:
      x: (8, P, P, P)
      y: (8, P, P, P) where y = U_{t+1} - U_t
    """

    def __init__(
        self,
        pairs: List[PairRecord],
        load_U: Callable[[str], Tuple[np.ndarray, float, int]],
        cfg: PatchConfig = PatchConfig(),
        patches_per_pair: int = 200,
        seed: int = 0,
        cache_size: int = 2,
    ):
        self.pairs = pairs
        self.load_U = load_U
        self.cfg = cfg
        self.patches_per_pair = patches_per_pair
        self.cache_size = max(0, cache_size)

        self.rng = random.Random(seed)

        self._len = len(self.pairs) * self.patches_per_pair
        self._cache = {}
        self._cache_order = []

        if len(self.pairs) == 0:
            raise ValueError("No pairs provided. Did build_consecutive_pairs() filter everything out?")

    def __len__(self):
        return self._len

    def _get_U(self, path: str):
        if self.cache_size <= 0:
            return self.load_U(path)
        if path in self._cache:
            return self._cache[path]
        U, time_t, cyc_t = self.load_U(path)
        self._cache[path] = (U, time_t, cyc_t)
        self._cache_order.append(path)
        if len(self._cache_order) > self.cache_size:
            old = self._cache_order.pop(0)
            self._cache.pop(old, None)
        return U, time_t, cyc_t

    def _sample_corner(self, D: int, H: int, W: int) -> Tuple[int, int, int]:
        P = self.cfg.P
        if D < P or H < P or W < P:
            raise ValueError(f"Volume too small for patch: vol=({D},{H},{W}) P={P}")

        z0 = self.rng.randrange(0, D - P + 1)
        y0 = self.rng.randrange(0, H - P + 1)
        x0 = self.rng.randrange(0, W - P + 1)
        return z0, y0, x0

    def __getitem__(self, idx: int):
        pair_idx = idx // self.patches_per_pair
        pair = self.pairs[pair_idx]

        U_t, time_t, cyc_t = self._get_U(pair.path_t)
        U_tp1, time_tp1, cyc_tp1 = self._get_U(pair.path_tp1)

        assert U_t.ndim == 4, f"Expected U_t ndim=4, got {U_t.shape}"
        assert U_t.shape[0] == self.cfg.channels, f"Expected C={self.cfg.channels}, got {U_t.shape[0]}"
        assert U_tp1.shape == U_t.shape, f"Shape mismatch: {U_t.shape} vs {U_tp1.shape}"

        C, D, H, W = U_t.shape
        z0, y0, x0 = self._sample_corner(D, H, W)
        P = self.cfg.P

        x = U_t[:, z0:z0+P, y0:y0+P, x0:x0+P]
        y = (U_tp1 - U_t)[:, z0:z0+P, y0:y0+P, x0:x0+P]

        x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        y = torch.from_numpy(np.asarray(y, dtype=np.float32))

        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Non-finite values found in sampled patch.")

        return x, y
