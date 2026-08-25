#!/usr/bin/env bash
# Rebuild the Athena++ binary that produced this project's training data.
#
# The source tree is not vendored here. It gets reconstructed from tracked
# artifacts.
#   sim/UPSTREAM_COMMIT              pinned upstream revision
#   sim/patches/*.patch              local source modifications
#   configure flags below            recovered from the original configure.log
#
# Needs git, g++, GNU make, and serial HDF5 headers.
#   Debian/Ubuntu: sudo apt install build-essential libhdf5-serial-dev
#
# Usage: sim/build_athena.sh [dest_dir] [problem]
#   dest_dir  default ./athena++
#   problem   default orszag_tang. Use orszag_tang_pert for ensemble runs.

set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SIM_DIR/.." && pwd)"
DEST="${1:-$REPO_ROOT/athena++}"
PROB="${2:-orszag_tang}"

UPSTREAM_URL="https://github.com/PrincetonUniversity/athena.git"
UPSTREAM_COMMIT="$(tr -d '[:space:]' < "$SIM_DIR/UPSTREAM_COMMIT")"

# HDF5 include and lib paths. Override for non-Debian layouts, e.g.
#   HDF5_INCLUDE=/opt/homebrew/include HDF5_LIB=/opt/homebrew/lib sim/build_athena.sh
HDF5_INCLUDE="${HDF5_INCLUDE:-/usr/include/hdf5/serial}"
HDF5_LIB="${HDF5_LIB:-/usr/lib/x86_64-linux-gnu/hdf5/serial}"

if [ -e "$DEST" ]; then
  echo "error: $DEST already exists. Remove it or pass a different destination." >&2
  exit 1
fi

echo ">> cloning Athena++ @ $UPSTREAM_COMMIT"
git clone --filter=blob:none "$UPSTREAM_URL" "$DEST"
git -C "$DEST" checkout --detach "$UPSTREAM_COMMIT"

echo ">> applying local patches"
for patch in "$SIM_DIR"/patches/*.patch; do
  [ -e "$patch" ] || continue
  echo "   - $(basename "$patch")"
  git -C "$DEST" apply --verbose "$patch"
done

echo ">> installing problem inputs"
cp "$SIM_DIR"/inputs/*.athinput "$DEST/inputs/"

echo ">> installing local problem generators"
# Additive, so upstream pgen files stay untouched. orszag_tang_pert exposes the
# base state and a seeded perturbation, which is what makes an ensemble possible.
for pgen in "$SIM_DIR"/pgen/*.cpp; do
  [ -e "$pgen" ] || continue
  echo "   - $(basename "$pgen")"
  cp "$pgen" "$DEST/src/pgen/"
done

echo ">> configuring"
# Recovered from the original build. See sim/configure.log.reference.
#   prob=orszag_tang  coord=cartesian  eos=adiabatic  flux=hlld  MHD=on
#   nghost=2  Real=double  HDF5=on (double)  compiler=g++
(
  cd "$DEST"
  python3 configure.py \
    --prob="$PROB" \
    --flux=hlld \
    -b \
    -hdf5 \
    -h5double \
    --include="$HDF5_INCLUDE" \
    --lib_path="$HDF5_LIB"
)

echo ">> building (this takes a few minutes)"
make -C "$DEST" -j"$(nproc 2>/dev/null || echo 4)"

echo
echo "Built: $DEST/bin/athena  (problem: $PROB)"
if [ "$PROB" = "orszag_tang_pert" ]; then
  echo "Next:  sim/make_ensemble.sh"
else
  echo "Next:  scripts/make_data.sh"
fi
