from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np


def _central_slices(arr: np.ndarray) -> Dict[str, np.ndarray]:
    # arr: (D, H, W)
    d, h, w = arr.shape
    return {
        "xy": arr[d // 2, :, :],
        "xz": arr[:, h // 2, :],
        "yz": arr[:, :, w // 2],
    }


def plot_triptych(true: np.ndarray, pred: np.ndarray, title: str, out_path: str) -> None:
    err = pred - true
    slices_true = _central_slices(true)
    slices_pred = _central_slices(pred)
    slices_err = _central_slices(err)

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for col, key in enumerate(["xy", "xz", "yz"]):
        axes[0, col].imshow(slices_true[key], origin="lower")
        axes[0, col].set_title(f"{title} true {key}")
        axes[1, col].imshow(slices_pred[key], origin="lower")
        axes[1, col].set_title(f"{title} pred {key}")
        axes[2, col].imshow(slices_err[key], origin="lower")
        axes[2, col].set_title(f"{title} err {key}")
        for row in range(3):
            axes[row, col].axis("off")

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
