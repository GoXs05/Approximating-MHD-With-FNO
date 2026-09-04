# Simulation provenance

The Athena++ source tree is **not** tracked in this repository. Vendoring it would
add a 32 MB nested `.git` alongside build artifacts and a compiled binary, none of
it ours and none of it reviewable. The tree is reconstructed instead from four
tracked artifacts.

| File | Purpose |
| --- | --- |
| `UPSTREAM_COMMIT` | Pinned upstream revision (`3bda2567`, PrincetonUniversity/athena) |
| `patches/athena-fp16-hdf5.patch` | Our local source modifications (3 files) |
| `pgen/orszag_tang_pert.cpp` | Local problem generator, seeded perturbation |
| `inputs/ot3d_128.athinput` | Input deck for the single run in `data/` |
| `inputs/ot_ensemble.athinput` | Input deck for ensemble runs |
| `configure.log.reference` | Original build configuration, for verification |

## Rebuild

```bash
# ensemble path
sim/build_athena.sh ~/athena_pert orszag_tang_pert
sim/make_ensemble.sh 32 5 ~/athena_pert/bin/athena ~/data_ensemble

# single-trajectory path
sim/build_athena.sh        # clone at pinned SHA, apply patch, configure, make
scripts/make_data.sh       # run the simulation, rebuild data_index.jsonl
```

Needs a C++ toolchain and serial HDF5 headers. On Debian or Ubuntu that is
`sudo apt install build-essential libhdf5-serial-dev`. Elsewhere, override
`HDF5_INCLUDE` and `HDF5_LIB`.

## What the patch does

Upstream gates FP16 support on `#ifdef fp16_t`, but `fp16_t` is defined via
`#define`, and the HDF5 output templates are instantiated for it unconditionally.
On toolchains with no usable 16-bit float type and no `H5T_NATIVE_FLOAT16`, this
fails to compile. The patch does two things.

- Rewrites FP16 detection in `src/athena.hpp`. It prefers `_Float16`, falls back
  to `__fp16` on ARM, and defines `ATHENA_NO_FP16` when neither is available.
- Guards the FP16 paths in the HDF5 output code. The explicit
  `ATHDF5Output<fp16_t>` instantiation in `src/outputs/athena_hdf5.cpp` now checks
  both `ATHENA_NO_FP16` and `H5T_NATIVE_FLOAT16`, and `mesh_t` in
  `src/outputs/outputs.hpp` gains a non-FP16 branch.

This is a build-portability fix. It does not change the solver or any output
values.

## Configuration

```
--prob=orszag_tang --flux=hlld -b -hdf5 -h5double
--include=<hdf5 headers> --lib_path=<hdf5 libs>
```

Defaults supply cartesian coordinates, adiabatic EOS, 2 ghost cells,
double-precision `Real`, `g++`, and no MPI, OpenMP, or FFT.

## Dataset provenance and caveats

Two things a reader should know before trusting `data/`.

1. **`data/` holds one complete run. An earlier partial run was discarded.**
   `ot3d_128.athinput` sets `tlim = 2.5` with `dt = 0.05`, yielding 51
   snapshots. `data/` now holds that full sequence (*t* ∈ [0, 2.5], indices
   00000-00050, contiguous and time-monotonic).

   A separate earlier run of the same problem reached only *t* = 1.0, giving 21
   snapshots. It was **not** the same trajectory. The two agreed at *t* = 0 but
   diverged by *t* = 1.0, with max |Δprim| ≈ 2e-3. That run has been discarded as
   void, and nothing in the repository refers to it.

2. **The run is 2D physics on a 3D grid.** Athena++'s `orszag_tang` problem
   generator is the *2D* Orszag–Tang vortex. On a 128³ periodic mesh it is
   extruded along *z*, so `vel3` and `Bcc3` are identically zero (verified at
   |max| ~ 1e-16) and all *z*-derivatives vanish. Two of the surrogate's eight
   channels therefore carry no signal. The training path drops them via
   `--drop_dead_channels`. Fixing it properly means running a genuinely 3D
   problem, and until then the model is a 2D surrogate.

## The ensemble generator

`pgen/orszag_tang_pert.cpp` derives from upstream `orszag_tang.cpp`, which
hardcodes every constant and can only ever produce one trajectory. It exposes
the base state to the input file and adds a perturbation selected by
`<problem>/pert_seed`. With the perturbation amplitudes at zero it reproduces
upstream **bit for bit**.

Both perturbations are built to be divergence-free. The magnetic one is applied
to the vector potential `az`, and `b` is taken as its discrete curl, so the
face-centered field constrained transport evolves is solenoidal by construction.
The velocity one comes from a stream function.

### Parameters must be read once, not per MeshBlock

`ProblemGenerator` runs once per MeshBlock. `ParameterInput::GetOrAddReal` writes
a missing default back into the parameter table as a `std::stringstream` string
at default precision, which is 6 significant digits. The first MeshBlock to ask
gets the exact double returned; every later one takes the `DoesParameterExist`
branch and `atof`s the truncated text.

Reading `d0 = 25/(36*PI)` that way gave block 0 the exact value and blocks 1-15
`0.221049`, a ~5e-7 seam at every block boundary in `rho`, `p`, and `B`.
`v0 = 1.0` round-trips through 6 digits cleanly, which is why velocity was the
one channel that stayed correct and made the pattern legible.

Parameters are now read once in `Mesh::InitUserMeshData` into file-scope copies,
which is the standard Athena++ idiom. Anything added later must follow it.

### nx3 = 8 is exact, not approximate

Ensemble runs use `nx3 = 8` rather than 128. The dynamics carry no information
along *z*, so this is a pure disk saving with no accuracy cost:

| | before the parameter fix | after |
| --- | --- | --- |
| rel L2 vs 128³ reference at *t* = 0 | 4.76e-07 | 0.0 |
| rel L2 vs 128³ reference at *t* = 2.5 | 9.23e-03 | 2.40e-32 |
| distinct `rho` values at *t* = 0 | 2 | 1 |

Cycle counts match the reference exactly at all 51 outputs (263, 538, ... 2880)
both before and after, so `nx3` never affected the timestep. Deviation along *z*
is exactly 0.

Verify at float64. `load_athdf_primitives` defaults to float32, which caps any
such check at ~1e-7 and would have hidden the parameter bug entirely.
