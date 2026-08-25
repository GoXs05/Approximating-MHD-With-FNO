#!/usr/bin/env bash
# Generate an ensemble of perturbed Orszag-Tang trajectories.
#
# One trajectory cannot teach a surrogate to generalize, since every held-out
# state either neighbours a training state or lies past the end of training
# time. This produces many trajectories that differ only by <problem>/pert_seed,
# so whole runs can be held out.
#
# Runs use nx3=8 rather than nx3=128. The dynamics are invariant along z, and a
# thin run was verified to reproduce the 128^3 reference to output precision
# while writing 16x less. Each finished run is cached to a small .npz and its
# raw .athdf files are deleted, so peak disk stays near the concurrency limit
# times ~430 MB.
#
# Usage: sim/make_ensemble.sh <n_runs> <n_concurrent> <athena_bin> <out_dir>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
N=${1:-12}
CONC=${2:-6}
BIN=${3:-$REPO_ROOT/athena++/bin/athena}
OUT=${4:-$REPO_ROOT/data_ensemble}
INPUT="$REPO_ROOT/sim/inputs/ot_ensemble.athinput"

[ -x "$BIN" ] || { echo "athena binary not found or not executable: $BIN" >&2; exit 1; }
mkdir -p "$OUT"

one_run () {
  seed=$1
  d="$OUT/seed$(printf '%03d' "$seed")"
  if [ -f "$d/slabs.npz" ]; then echo "seed $seed already cached"; return; fi
  rm -rf "$d"; mkdir -p "$d"
  "$BIN" -i "$INPUT" -d "$d" problem/pert_seed="$seed" job/problem_id="ot_s${seed}" \
      > "$d/athena.log" 2>&1
  python3 "$REPO_ROOT/scripts/cache_run.py" --dir "$d" --out "$d/slabs.npz" --nz 1 \
      >> "$d/athena.log" 2>&1
  rm -f "$d"/*.athdf
  echo "seed $seed done -> $d/slabs.npz"
}

pids=()
for s in $(seq 0 $((N - 1))); do
  one_run "$s" &
  pids+=($!)
  while [ "$(jobs -rp | wc -l)" -ge "$CONC" ]; do wait -n; done
done
wait
echo "ensemble complete: $OUT"
