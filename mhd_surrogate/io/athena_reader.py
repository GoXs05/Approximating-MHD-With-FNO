from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


@dataclass(frozen=True)
class AthenaMeta:
    time: float
    num_cycles: int
    root_grid_size: Tuple[int, int, int]     # (nx1, nx2, nx3)
    meshblock_size: Tuple[int, int, int]     # (mb_nx1, mb_nx2, mb_nx3)
    num_meshblocks: int
    dataset_names: List[str]
    variable_names: List[str]
    num_variables_per_dataset: List[int]


def _decode_str_array(arr) -> List[str]:
    # HDF5 string attrs may come back as bytes
    out = []
    for x in arr:
        if isinstance(x, (bytes, np.bytes_)):
            out.append(x.decode("utf-8").strip("\x00"))
        else:
            out.append(str(x).strip("\x00"))
    return out


def read_meta(path: str | Path) -> AthenaMeta:
    path = Path(path)
    with h5py.File(path, "r") as f:
        dataset_names = _decode_str_array(f.attrs["DatasetNames"])
        variable_names = _decode_str_array(f.attrs["VariableNames"])
        num_vars = list(map(int, f.attrs["NumVariables"]))

        rgs = tuple(int(x) for x in f.attrs["RootGridSize"])      # (nx1,nx2,nx3)
        mbs = tuple(int(x) for x in f.attrs["MeshBlockSize"])     # (nx1,nx2,nx3)

        meta = AthenaMeta(
            time=float(f.attrs["Time"]),
            num_cycles=int(f.attrs["NumCycles"]),
            root_grid_size=rgs,
            meshblock_size=mbs,
            num_meshblocks=int(f.attrs["NumMeshBlocks"]),
            dataset_names=dataset_names,
            variable_names=variable_names,
            num_variables_per_dataset=num_vars,
        )
    return meta


def _stitch_blocks(var_blocked: np.ndarray, logical_locations: np.ndarray,
                  root_grid_size: Tuple[int, int, int],
                  meshblock_size: Tuple[int, int, int]) -> np.ndarray:
    """
    var_blocked: (nvar, nblocks, mb_nx3, mb_nx2, mb_nx1)
    returns: (nvar, nx3, nx2, nx1)
    """
    nx1, nx2, nx3 = root_grid_size
    mb_nx1, mb_nx2, mb_nx3 = meshblock_size

    if (nx1 % mb_nx1) or (nx2 % mb_nx2) or (nx3 % mb_nx3):
        raise ValueError("RootGridSize must be divisible by MeshBlockSize in each dimension.")

    nvar, nblocks, _, _, _ = var_blocked.shape
    full = np.empty((nvar, nx3, nx2, nx1), dtype=var_blocked.dtype)

    # LogicalLocations is (nblocks, 3) = (lx1, lx2, lx3) in block-index space
    for b in range(nblocks):
        lx1, lx2, lx3 = (int(logical_locations[b, 0]),
                         int(logical_locations[b, 1]),
                         int(logical_locations[b, 2]))

        i0, i1 = lx1 * mb_nx1, (lx1 + 1) * mb_nx1
        j0, j1 = lx2 * mb_nx2, (lx2 + 1) * mb_nx2
        k0, k1 = lx3 * mb_nx3, (lx3 + 1) * mb_nx3

        full[:, k0:k1, j0:j1, i0:i1] = var_blocked[:, b, :, :, :]

    return full


def _load_athdf_primitives_and_meta(
    path: str | Path,
    channel_order: Tuple[str, ...] = ("rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz"),
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, AthenaMeta]:
    """
    Loads an Athena++ .athdf file produced with variable=prim and returns:
      U: (8, D, H, W) = (8, nx3, nx2, nx1) float32
      meta: AthenaMeta
    """
    path = Path(path)
    meta = read_meta(path)

    with h5py.File(path, "r") as f:
        levels = np.asarray(f["Levels"][:], dtype=np.int32)
        if levels.min() != 0 or levels.max() != 0:
            raise NotImplementedError(
                "This loader assumes uniform grid (no AMR). Found Levels != 0."
            )

        loc = np.asarray(f["LogicalLocations"][:], dtype=np.int64)

        prim = np.asarray(f["prim"][:])  # (5, nblocks, mb_nx3, mb_nx2, mb_nx1)
        bcc  = np.asarray(f["B"][:])     # (3, nblocks, mb_nx3, mb_nx2, mb_nx1)

    prim_full = _stitch_blocks(prim, loc, meta.root_grid_size, meta.meshblock_size)
    bcc_full  = _stitch_blocks(bcc,  loc, meta.root_grid_size, meta.meshblock_size)

    # prim channel order comes from the file's VariableNames attr
    rho = prim_full[0]
    p   = prim_full[1]
    vx  = prim_full[2]
    vy  = prim_full[3]
    vz  = prim_full[4]

    # B holds Bcc1, Bcc2, Bcc3
    Bx = bcc_full[0]
    By = bcc_full[1]
    Bz = bcc_full[2]

    channels: Dict[str, np.ndarray] = {
        "rho": rho,
        "p": p, "press": p, "pressure": p,
        "vx": vx, "vel1": vx,
        "vy": vy, "vel2": vy,
        "vz": vz, "vel3": vz,
        "Bx": Bx, "Bcc1": Bx,
        "By": By, "Bcc2": By,
        "Bz": Bz, "Bcc3": Bz,
    }

    missing = [c for c in channel_order if c not in channels]
    if missing:
        raise KeyError(f"Requested channels not found: {missing}. Available: {sorted(channels.keys())}")

    U = np.stack([channels[c] for c in channel_order], axis=0).astype(dtype, copy=False)

    if not np.isfinite(U).all():
        bad = np.logical_not(np.isfinite(U))
        raise ValueError(f"Non-finite values found in U (count={bad.sum()}).")

    return U, meta


def load_athdf_primitives(
    path: str | Path,
    channel_order: Tuple[str, ...] = ("rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz"),
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, float, int]:
    """
    Loads an Athena++ .athdf file produced with variable=prim and returns:
      U: (8, D, H, W) = (8, nx3, nx2, nx1) float32
      time: float
      cycle: int
    """
    U, meta = _load_athdf_primitives_and_meta(path, channel_order=channel_order, dtype=dtype)
    return U, meta.time, meta.num_cycles


def load_athdf_primitives_with_meta(
    path: str | Path,
    channel_order: Tuple[str, ...] = ("rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz"),
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, AthenaMeta]:
    """
    Loads an Athena++ .athdf file produced with variable=prim and returns:
      U: (8, D, H, W) = (8, nx3, nx2, nx1) float32
      meta: AthenaMeta
    """
    return _load_athdf_primitives_and_meta(path, channel_order=channel_order, dtype=dtype)


def summarize_tensor(U: np.ndarray, names: Tuple[str, ...]) -> None:
    assert U.ndim == 4, f"Expected (C,D,H,W), got {U.shape}"
    for i, n in enumerate(names):
        x = U[i]
        print(f"{n:>4s}  min={x.min(): .6e}  max={x.max(): .6e}  mean={x.mean(): .6e}  std={x.std(): .6e}")
