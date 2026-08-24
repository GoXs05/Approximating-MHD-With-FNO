from pathlib import Path
from typing import Dict

import numpy as np
import torch

from mhd_surrogate.eval.plots import plot_triptych
from mhd_surrogate.io.athena_reader import load_athdf_primitives
from mhd_surrogate.io.normalization import denormalize, load_stats, normalize
from mhd_surrogate.io.pairs import build_consecutive_pairs
from mhd_surrogate.models import FNO3d
from mhd_surrogate.physics.divergence import divergence_metrics


def _derived_fields(U: np.ndarray) -> Dict[str, np.ndarray]:
    rho = U[0]
    vx, vy, vz = U[1], U[2], U[3]
    p = U[4]
    Bx, By, Bz = U[5], U[6], U[7]
    vmag = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    bmag = np.sqrt(Bx ** 2 + By ** 2 + Bz ** 2)
    return {"rho": rho, "vmag": vmag, "p": p, "bmag": bmag}


def run_one_step(
    index_path: str,
    stats_path: str,
    checkpoint_path: str,
    out_dir: str,
    device: str = "cpu",
    pair_index: int = 0,
) -> Dict[str, float]:
    pairs = build_consecutive_pairs(index_path)
    if not pairs:
        raise ValueError("No pairs found in index.")
    pair = pairs[pair_index % len(pairs)]

    U_t, _, _ = load_athdf_primitives(pair.path_t)
    U_tp1, _, _ = load_athdf_primitives(pair.path_tp1)

    stats_u, stats_du = load_stats(stats_path)
    x = torch.from_numpy(U_t[None]).float().to(device)

    model = FNO3d()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    with torch.no_grad():
        x_norm = normalize(x, stats_u)
        pred_norm = model(x_norm)
        dU_pred = denormalize(pred_norm, stats_du)
        U_next_pred = x + dU_pred

    U_next_pred_np = U_next_pred.cpu().numpy()[0]
    U_tp1_np = U_tp1

    rmse = np.sqrt(((U_next_pred_np - U_tp1_np) ** 2).mean(axis=(1, 2, 3)))
    metrics = {f"rmse_ch{i}": float(r) for i, r in enumerate(rmse)}

    div = divergence_metrics(torch.from_numpy(U_next_pred_np[None]))
    metrics["divB_mean_abs"] = float(div["mean_abs"].item())
    metrics["divB_max_abs"] = float(div["max_abs"].item())
    metrics["divB_normalized"] = float(div["normalized"].item())

    derived_true = _derived_fields(U_tp1_np)
    derived_pred = _derived_fields(U_next_pred_np)
    for key in ["rho", "vmag", "p", "bmag"]:
        plot_triptych(derived_true[key], derived_pred[key],
                      title=key, out_path=str(Path(out_dir) / f"{key}.png"))

    return metrics
