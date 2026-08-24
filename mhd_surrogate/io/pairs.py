import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Dict, List


@dataclass(frozen=True)
class PairRecord:
    run_id: str
    path_t: str
    path_tp1: str
    time_t: float
    time_tp1: float
    cycle_t: int
    cycle_tp1: int


def load_index_jsonl(index_path: str) -> List[dict]:
    records = []
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _is_wsl() -> bool:
    if os.name != "posix":
        return False
    return bool(os.environ.get("WSL_DISTRO_NAME")) or ("microsoft" in platform.release().lower())


def resolve_index_path(path: str, base_dir: str | Path) -> str:
    """Resolve an index record path to an absolute local path.

    Records store paths relative to the index file, which keeps the index
    portable. Absolute paths pass through unchanged. Windows drive paths map to
    /mnt/<drive> under WSL.
    """
    return _normalize_path(path, Path(base_dir))


def _normalize_path(path: str, base_dir: Path) -> str:
    if not path:
        return path

    if _is_wsl() and len(path) >= 3 and path[1] == ":":
        win = PureWindowsPath(path)
        drive = win.drive.rstrip(":").lower()
        path = str(Path("/mnt") / drive / Path(*win.parts[1:]))

    p = Path(path)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


def build_consecutive_pairs(index_path: str) -> List[PairRecord]:
    recs = load_index_jsonl(index_path)
    base_dir = Path(index_path).resolve().parent

    by_run: Dict[str, List[dict]] = {}
    for r in recs:
        by_run.setdefault(r["run_id"], []).append(r)

    pairs: List[PairRecord] = []
    for run_id, lst in by_run.items():
        # cycle breaks ties when two snapshots share a time
        lst.sort(key=lambda x: (x.get("time", 0.0), x.get("cycle", 0)))

        for a, b in zip(lst[:-1], lst[1:]):
            # a shape change means a different grid, so never pair across it
            if a.get("shape") != b.get("shape"):
                continue
            path_t = _normalize_path(a["path"], base_dir)
            path_tp1 = _normalize_path(b["path"], base_dir)
            pairs.append(PairRecord(
                run_id=run_id,
                path_t=path_t,
                path_tp1=path_tp1,
                time_t=float(a["time"]),
                time_tp1=float(b["time"]),
                cycle_t=int(a["cycle"]),
                cycle_tp1=int(b["cycle"]),
            ))

    return pairs
