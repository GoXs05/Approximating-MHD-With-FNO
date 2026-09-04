# Approximating Magnetohydrodynamics With Fourier Neural Operators

A **Fourier Neural Operator** surrogate for ideal MHD, trained on
[Athena++](https://github.com/PrincetonUniversity/athena) simulation output.

The model learns the single-step state increment
$\Delta U = U_{t+1} - U_t$ over the primitive variables
$(\rho, v_x, v_y, p, B_x, B_y)$ on a uniform periodic grid, trained on the full
periodic domain with roll augmentation. Rollout runs autoregressively.
Training data is an ensemble of perturbed trajectories, so whole runs can be
held out and validation measures generalization across initial conditions.

> **Status: in progress.** One-step accuracy is well ahead of the trivial
> baselines. Autoregressive rollout is not yet usable past ~15 steps. Read
> [Results](#results) and [Known limitations](#known-limitations) before drawing
> conclusions from anything in `outputs/`.

## Results

Held-out runs `seed012`-`seed015`, never seen in training. 200 one-step pairs.
Trained on 28 trajectories.

| | one-step rel L2 |
| --- | --- |
| **FNO** | **17.92%** |
| persistence, $U_{t+1} = U_t$ | 41.23% |
| linear extrapolation, $2U_t - U_{t-1}$ | 56.38% |

Skill, the fraction of baseline error removed, is **+56.5%** against persistence
and +68.2% against linear extrapolation. Equivalently the model captures about
53% of each step: its RMSE is 47% of the size of the increment it predicts.

Per channel, error is 1.8-2.7% of each field's range:

| channel | RMSE | MAE | field range |
| --- | --- | --- | --- |
| $\rho$ | 0.0227 | 0.0141 | [0.02, 0.86] |
| $v_x$ | 0.1182 | 0.0755 | [-2.30, 2.60] |
| $v_y$ | 0.1176 | 0.0738 | [-2.69, 3.04] |
| $p$ | 0.0320 | 0.0193 | [0.00, 1.78] |
| $B_x$ | 0.0492 | 0.0304 | [-1.16, 1.21] |
| $B_y$ | 0.0465 | 0.0288 | [-1.00, 1.01] |

Autoregressive rollout beats persistence at every horizon but crosses 100%
relative error at step 17, after which it has lost the trajectory:

| step | FNO | persistence |
| --- | --- | --- |
| 1 | 24.6% | 59.7% |
| 5 | 66.1% | 109.6% |
| 10 | 90.1% | 136.1% |
| 20 | 102.4% | 171.0% |
| 50 | 119.9% | 212.2% |

### Cost

Athena++ sustains 874k zone-cycles/s single-core on this machine, so one
$\Delta t = 0.05$ step costs 8.64 s on the $128^2 \times 8$ grid, or 1.08 s
scaled to the single slab the surrogate predicts. One FNO step takes 12.95 ms on
an RTX 3070 and 99.6 ms on CPU, so roughly **83x** and 11x against a matched
slab. The GPU figure compares a GPU surrogate against a single-core CPU solver
and should be read as such.

### Data scaling

Doubling the ensemble is the largest single improvement measured so far. Held-out
set pinned across both runs.

| trajectories | train runs | train rel L2 | val rel L2 |
| --- | --- | --- | --- |
| 16 | 12 | 7.95% | 22.78% |
| 32 | 28 | 11.46% | **17.92%** |

Fitting these two points gives error $\propto N^{-0.28}$, which extrapolates to
roughly 14% at 64 trajectories and 12% at 128. Two points is a thin basis, so
treat the exponent as indicative. Validation was still falling at epoch 200 in
the 32-run fit, so that number is not converged either.

## Repository layout

```
mhd_surrogate/          the package
├── io/                 HDF5 reader, index handling, normalization, path resolution
├── data/               ensemble and patch datasets, slab caching
├── models/             3D FNO (spectral conv + pointwise, lift/project)
├── physics/            div(B) operator and conservation diagnostics
├── train/              training loop, MSE and wavenumber-weighted loss
└── eval/               one-step and autoregressive rollout evaluation
scripts/                command-line entry points
sim/                    pinned upstream SHA, patch, problem generator, input decks
tests/                  hermetic unit tests (no simulation data required)
data/                   single-trajectory .athdf snapshots  (untracked)
data_ensemble/          cached ensemble trajectories        (untracked)
outputs/                checkpoints, stats, figures         (untracked)
```

`athena++/`, `data/`, `data_ensemble/`, and `outputs/` are **not tracked**.
Everything needed to regenerate them lives in `sim/` and `scripts/`.

## Install

```bash
python -m pip install -e ".[dev]"
```

For CUDA, install torch from [pytorch.org](https://pytorch.org) first. The
versions this project was developed against are pinned in `requirements.txt`.

## Quick start (no simulation required)

Runs the single-trajectory pipeline on synthetic data in about a minute.

```bash
python scripts/make_synthetic_data.py --out data_synthetic --n 6 --n1 16
python scripts/build_index.py --root data_synthetic --pattern "*.athdf" --out synth_index.jsonl
python -m mhd_surrogate.io.normalization --index synth_index.jsonl --out outputs/synth/stats.json \
    --P 8 --patches_per_pair 4 --batch 2 --max_batches 4
python scripts/train.py --index synth_index.jsonl --stats outputs/synth/stats.json \
    --out outputs/synth --P 8 --patches_per_pair 4 --batch 2 --epochs 1 --device cpu
```

The synthetic fields are analytic and divergence-free by construction. They are
plumbing checks, not physics.

## Full reproduction

Needs Linux or WSL, a C++ toolchain, and serial HDF5 headers.

**1. Build Athena++ with the ensemble problem generator**

```bash
sim/build_athena.sh ~/athena_pert orszag_tang_pert
```

Clones at the pinned SHA, applies the local patch, installs
`sim/pgen/orszag_tang_pert.cpp`, configures, and builds.
[sim/README.md](sim/README.md) covers the pinned revision and the exact flags.

**2. Generate the ensemble**

```bash
sim/make_ensemble.sh 32 5 ~/athena_pert/bin/athena ~/data_ensemble
```

Arguments are run count, concurrency, binary, output directory. Each finished
run is cached to a small `.npz` and its raw `.athdf` files are deleted, so peak
disk stays near the concurrency limit times ~430 MB. Already-cached seeds are
skipped, so raising the run count resumes rather than restarts.

Roughly 40 minutes per 16 runs. Concurrency above ~5 does not help on a laptop:
memory bandwidth saturates well before core count does, and 9 concurrent
measured slower than 5.

**3. Train**

```bash
python scripts/train_ensemble.py \
    --root data_ensemble --out outputs/ensemble_run \
    --val_names seed012,seed013,seed014,seed015 \
    --drop_dead_channels \
    --epochs 200 --steps_per_epoch 40 --batch 8 --lr 2e-3 --device cuda
```

`--val_names` pins the held-out runs, which is what makes results comparable
across dataset sizes. Without it the last `--val_runs` runs are held out, and
those change as the ensemble grows.

Checkpoints record their own architecture, normalization statistics, kept
channels, and split, so evaluation never has to guess.

### Single-trajectory path

`scripts/make_data.sh`, `scripts/train.py`, and `scripts/eval_*.py` still drive
the original one-run pipeline against `data/` and `data_index.jsonl`. It is kept
for reference. It cannot produce a clean holdout, which is why the ensemble
exists. See [Known limitations](#known-limitations).

## Dataset

| | |
| --- | --- |
| Problem | Orszag-Tang vortex, seeded perturbation (`orszag_tang_pert`) |
| Grid | $128 \times 128 \times 8$, periodic, unit box |
| Solver | HLLD, adiabatic ($\gamma = 5/3$), double precision |
| Output | `variable = prim`, $\Delta t = 0.05$, 51 snapshots per run, $t \in [0, 2.5]$ |
| Ensemble | 32 trajectories, differing only by `<problem>/pert_seed` |
| Cached | `(51, 8, 1, 128, 128)` float32 per run, ~24 MB |

The perturbation is applied to the vector potential $a_z$ and to a velocity
stream function, so both perturbed fields are divergence-free by construction.
Only `pert_seed` changes between runs.

### Why nx3=8

The dynamics are invariant along $z$, so the run carries no information there.
A thin run reproduces the $128^3$ reference **bit for bit**: relative L2 of
2.4e-32 at $t = 2.5$, with cycle counts matching exactly at all 51 outputs, and
z-deviation of exactly 0. It writes 16x less. Runs are cached to a single slab.

## Known limitations

Read these before trusting any number above.

1. **The physics is 2D.** The Orszag-Tang vortex is the 2D problem. `vel3` and
   `Bcc3` are identically zero and are dropped by `--drop_dead_channels`. Six of
   eight channels carry signal. Calling this a 3D MHD surrogate would be wrong.
2. **Rollout is not usable.** Error crosses 100% at step 17. The model is trained
   on one-step increments with no rollout objective, and errors compound. Rollout
   also did **not** improve when one-step accuracy improved, so the two are not
   tracking each other.
3. **Rollout numbers have no error bars.** Every rollout curve here comes from a
   single training run. The one-step noise floor is about 0.4pp, measured by
   repeating a configuration; no equivalent estimate exists for rollout, and the
   step-to-100% figure moved between runs by more than the trend it was meant to
   show.
4. **`div(B)` is not a meaningful constraint as measured.** Constrained transport
   holds the *face-centered* field solenoidal to machine zero, but the output
   stores cell-centered `Bcc`, and a cell-centered difference of it is a
   different quantity. Ground-truth cell-centered $\nabla \cdot B$ is already
   ~0.2 once the flow steepens, so a penalty computed this way cannot drive the
   model below the data's own level. `div_lambda` defaults to 0.
5. **The `div(B)` operator has two known bugs.** `_grad_1d` uses one-sided
   stencils at the array edges on a periodic domain, which inflates `max_abs` by
   ~21x from the boundary planes alone. `divergence_metrics` normalizes by
   `max(dx, dy, dz)`, which picks the coarsest direction and is 16x wrong on the
   thin runs. Neither is fixed.
6. **Only one problem, one resolution.** Every trajectory is an Orszag-Tang
   vortex at $128^2$ differing by perturbation seed. Nothing here shows transfer
   to another problem, another resolution, or another parameter regime.
7. **The reader defaults to float32.** `load_athdf_primitives` caps any
   provenance check at ~1e-7. Pass `dtype=np.float64` when verifying simulation
   output against a reference.

### Approaches that did not work

Recorded so they are not retried.

- **Wavenumber-weighted loss.** `spectral_mse(..., s)` tilts the loss toward
  small scales and demonstrably does so: at $s = 1$, error above $k = 24$ drops
  from ~102% to ~83%. It costs more than it buys, because $k < 8$ holds 67% of
  the increment's power and error there rises from 33% to 53%. Net val rel L2
  goes from 22.4% to 25.1%. Plain MSE already optimizes the reported metric, so
  reweighting can only trade away from it. `s` defaults to 0.
- **More Fourier modes.** Only 2.0% of the target increment's power lies above
  the 24 modes kept, and the model's error is already ~100% at $k = 20$, well
  inside what it represents. The truncation is not the binding constraint.

## Testing

```bash
pytest tests/       # 47 tests, no simulation data needed
ruff check .
```

Tests cover meshblock stitching round-trips, `div(B)` against analytically known
fields including a second-order convergence check, normalization round-trips,
FNO shape and resolution invariance, patch and target corner alignment, index
path resolution, and the wavenumber-weighted loss reducing exactly to MSE at
$s = 0$.

## License

BSD 3-Clause. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Athena++ is
BSD 3-Clause, © 2016 Princeton University.
