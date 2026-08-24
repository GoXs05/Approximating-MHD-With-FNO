from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch

from mhd_surrogate.io.athena_reader import load_athdf_primitives
from mhd_surrogate.io.normalization import denormalize, load_stats, normalize
from mhd_surrogate.io.pairs import load_index_jsonl, resolve_index_path
from mhd_surrogate.models import FNO3d
from mhd_surrogate.physics.diagnostics import basic_diagnostics


def _group_by_run(index_path: str) -> Dict[str, List[dict]]:
    recs = load_index_jsonl(index_path)
    base_dir = Path(index_path).resolve().parent
    runs: Dict[str, List[dict]] = {}
    for r in recs:
        # resolve the same way build_consecutive_pairs does
        r = {**r, "path": resolve_index_path(r["path"], base_dir)}
        runs.setdefault(r["run_id"], []).append(r)
    for run_id in runs:
        runs[run_id].sort(key=lambda x: (x.get("time", 0.0), x.get("cycle", 0)))
    return runs


def run_rollout(
    index_path: str,
    stats_path: str,
    checkpoint_path: str,
    out_dir: str,
    run_id: str,
    steps: int = 10,
    device: str = "cpu",
) -> Dict[str, list]:
    runs = _group_by_run(index_path)
    if run_id not in runs:
        raise ValueError(f"run_id {run_id} not found in index.")
    seq = runs[run_id]
    if len(seq) < steps + 1:
        raise ValueError(f"Need at least {steps+1} states for rollout.")

    stats_u, stats_du = load_stats(stats_path)
    model = FNO3d()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    U0, _, _ = load_athdf_primitives(seq[0]["path"])
    U = torch.from_numpy(U0[None]).float().to(device)

    metrics = {"rmse": [], "divB_mean_abs": [], "divB_max_abs": [], "divB_normalized": [],
               "mass": [], "kinetic_energy": [], "magnetic_energy": [], "thermal_energy_proxy": []}

    for k in range(steps):
        true_next, _, _ = load_athdf_primitives(seq[k + 1]["path"])
        true_next_t = torch.from_numpy(true_next[None]).float().to(device)

        with torch.no_grad():
            U_norm = normalize(U, stats_u)
            dU_pred_norm = model(U_norm)
            dU_pred = denormalize(dU_pred_norm, stats_du)
            U = U + dU_pred

        rmse = torch.sqrt(((U - true_next_t) ** 2).mean()).item()
        diag = basic_diagnostics(U)
        metrics["rmse"].append(rmse)
        metrics["divB_mean_abs"].append(diag["divB_mean_abs"].item())
        metrics["divB_max_abs"].append(diag["divB_max_abs"].item())
        metrics["divB_normalized"].append(diag["divB_normalized"].item())
        metrics["mass"].append(diag["mass"].item())
        metrics["kinetic_energy"].append(diag["kinetic_energy"].item())
        metrics["magnetic_energy"].append(diag["magnetic_energy"].item())
        metrics["thermal_energy_proxy"].append(diag["thermal_energy_proxy"].item())

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(metrics["rmse"], marker="o")
    plt.title("RMSE vs step")
    plt.xlabel("step")
    plt.ylabel("rmse")
    plt.tight_layout()
    plt.savefig(out_dir_path / "rmse.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(metrics["divB_mean_abs"], label="mean")
    plt.plot(metrics["divB_max_abs"], label="max")
    plt.plot(metrics["divB_normalized"], label="normalized")
    plt.legend()
    plt.title("divB vs step")
    plt.tight_layout()
    plt.savefig(out_dir_path / "divB.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(metrics["mass"], label="mass")
    plt.plot(metrics["kinetic_energy"], label="kinetic")
    plt.plot(metrics["magnetic_energy"], label="magnetic")
    plt.plot(metrics["thermal_energy_proxy"], label="thermal_proxy")
    plt.legend()
    plt.title("Energies vs step")
    plt.tight_layout()
    plt.savefig(out_dir_path / "energies.png", dpi=150)
    plt.close()

    return metrics
