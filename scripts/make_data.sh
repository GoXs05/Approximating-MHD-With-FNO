#!/usr/bin/env bash
# Regenerate the training dataset. Runs Athena++, then rebuilds the index.
#
# Needs sim/build_athena.sh to have produced athena++/bin/athena.
#
# Output: data/ot3d_128.out1.NNNNN.athdf plus data_index.jsonl
# Size:   about 130 MB per snapshot at 128^3 double precision.
#
# Usage: scripts/make_data.sh [athinput] [outdir]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ATHINPUT="${1:-$REPO_ROOT/sim/inputs/ot3d_128.athinput}"
OUTDIR="${2:-$REPO_ROOT/data}"
ATHENA_BIN="${ATHENA_BIN:-$REPO_ROOT/athena++/bin/athena}"

if [ ! -x "$ATHENA_BIN" ]; then
  echo "error: athena binary not found at $ATHENA_BIN" >&2
  echo "       run sim/build_athena.sh first, or set ATHENA_BIN." >&2
  exit 1
fi

mkdir -p "$OUTDIR"

echo ">> running Athena++"
echo "   input:  $ATHINPUT"
echo "   outdir: $OUTDIR"
( cd "$OUTDIR" && "$ATHENA_BIN" -i "$ATHINPUT" )

echo ">> building index"
python "$REPO_ROOT/scripts/build_index.py" \
  --root "$OUTDIR" \
  --pattern "*.athdf" \
  --out "$REPO_ROOT/data_index.jsonl"

echo
echo "Done. Next: compute normalization stats"
echo "  python -m mhd_surrogate.io.normalization --index data_index.jsonl --out outputs/stats.json"
