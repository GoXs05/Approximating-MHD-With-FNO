"""Write small synthetic .athdf files using Athena++'s on-disk layout.

These are not physics. They let the pipeline run in CI and on a fresh clone
without the multi-gigabyte simulation output. The fields are smooth and vary
analytically in time. B is built divergence-free, so divB diagnostics still
mean something on the synthetic set.

For real data see sim/build_athena.sh and scripts/make_data.sh.
"""
import argparse
import os

import h5py
import numpy as np

VARIABLE_NAMES = ["rho", "press", "vel1", "vel2", "vel3", "Bcc1", "Bcc2", "Bcc3"]


def _cell_centers(n: int) -> np.ndarray:
    """Cell-centered coordinates on the unit interval, matching Athena++."""
    edges = np.linspace(0.0, 1.0, n + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def _fields(nx1: int, nx2: int, nx3: int, t: float):
    """Smooth, time-dependent, divergence-free-by-construction state."""
    x = _cell_centers(nx1)
    y = _cell_centers(nx2)
    z = _cell_centers(nx3)
    # (nx3, nx2, nx1) matches Athena++ index order
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    k = 2.0 * np.pi

    rho = 1.0 + 0.2 * np.sin(k * (X + 0.3 * t)) * np.cos(k * Y)
    press = 0.6 + 0.1 * np.cos(k * (Y - 0.2 * t)) * np.sin(k * Z)
    vel1 = 0.3 * np.sin(k * (Y + 0.1 * t))
    vel2 = 0.3 * np.sin(k * (Z + 0.1 * t))
    vel3 = 0.3 * np.sin(k * (X + 0.1 * t))

    # div B = d/dx sin(ky) + d/dy sin(kz) + d/dz sin(kx), which is 0 exactly
    phase = k * 0.15 * t
    Bcc1 = 0.5 * np.sin(k * Y + phase)
    Bcc2 = 0.5 * np.sin(k * Z + phase)
    Bcc3 = 0.5 * np.sin(k * X + phase)

    prim = np.stack([rho, press, vel1, vel2, vel3], axis=0)
    bcc = np.stack([Bcc1, Bcc2, Bcc3], axis=0)
    return prim, bcc


def _block_decompose(full, mb):
    """Split (nvar, nx3, nx2, nx1) into meshblocks plus their LogicalLocations."""
    mb1, mb2, mb3 = mb
    _, nx3, nx2, nx1 = full.shape
    blocks, locs = [], []
    for lx3 in range(nx3 // mb3):
        for lx2 in range(nx2 // mb2):
            for lx1 in range(nx1 // mb1):
                blocks.append(full[:, lx3 * mb3:(lx3 + 1) * mb3,
                                   lx2 * mb2:(lx2 + 1) * mb2,
                                   lx1 * mb1:(lx1 + 1) * mb1])
                locs.append((lx1, lx2, lx3))
    return np.stack(blocks, axis=1), np.asarray(locs, dtype=np.int64)


def _block_faces(n: int, mb: int, nblocks_along: int, locs_component: np.ndarray) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, n + 1)
    return np.stack([edges[i * mb:(i + 1) * mb + 1] for i in locs_component], axis=0)


def write_snapshot(path, nx1, nx2, nx3, mb1, mb2, mb3, t, cycle):
    prim, bcc = _fields(nx1, nx2, nx3, t)
    prim_b, locs = _block_decompose(prim, (mb1, mb2, mb3))
    bcc_b, _ = _block_decompose(bcc, (mb1, mb2, mb3))
    nblocks = prim_b.shape[1]

    with h5py.File(path, "w") as f:
        f.attrs["DatasetNames"] = np.array([b"prim", b"B"])
        f.attrs["VariableNames"] = np.array([n.encode() for n in VARIABLE_NAMES])
        f.attrs["NumVariables"] = np.array([5, 3], dtype=np.int32)
        f.attrs["RootGridSize"] = np.array([nx1, nx2, nx3], dtype=np.int32)
        f.attrs["MeshBlockSize"] = np.array([mb1, mb2, mb3], dtype=np.int32)
        f.attrs["NumMeshBlocks"] = np.int32(nblocks)
        f.attrs["MaxLevel"] = np.int32(0)
        f.attrs["Time"] = np.float64(t)
        f.attrs["NumCycles"] = np.int32(cycle)

        f.create_dataset("Levels", data=np.zeros(nblocks, dtype=np.int32))
        f.create_dataset("LogicalLocations", data=locs.astype(np.int64))
        f.create_dataset("prim", data=prim_b.astype(np.float64))
        f.create_dataset("B", data=bcc_b.astype(np.float64))
        f.create_dataset("x1f", data=_block_faces(nx1, mb1, nx1 // mb1, locs[:, 0]))
        f.create_dataset("x2f", data=_block_faces(nx2, mb2, nx2 // mb2, locs[:, 1]))
        f.create_dataset("x3f", data=_block_faces(nx3, mb3, nx3 // mb3, locs[:, 2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data_synthetic", help="Output directory")
    ap.add_argument("--run_id", default="smoke", help="Run id (becomes the filename prefix)")
    ap.add_argument("--n", type=int, default=6, help="Number of snapshots")
    ap.add_argument("--n1", type=int, default=16, help="Root grid cells per dimension")
    ap.add_argument("--mb", type=int, default=8, help="Meshblock cells per dimension")
    ap.add_argument("--dt", type=float, default=0.05, help="Time between snapshots")
    args = ap.parse_args()

    if args.n1 % args.mb:
        raise SystemExit(f"--n1 ({args.n1}) must be divisible by --mb ({args.mb})")

    os.makedirs(args.out, exist_ok=True)
    for i in range(args.n):
        path = os.path.join(args.out, f"{args.run_id}.out1.{i:05d}.athdf")
        write_snapshot(path, args.n1, args.n1, args.n1, args.mb, args.mb, args.mb,
                       t=i * args.dt, cycle=i * 10)
        print(f"wrote {path}")

    print(f"\n{args.n} snapshots at {args.n1}^3 in {args.out}/")


if __name__ == "__main__":
    main()
