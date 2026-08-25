# Approximating Magnetohydrodynamics With Fourier Neural Operators

A physics-informed **Fourier Neural Operator** surrogate for ideal MHD, trained on
[Athena++](https://github.com/PrincetonUniversity/athena) simulation output.

The model learns the single-step state increment
$\Delta U = U_{t+1} - U_t$ over the eight primitive variables
$(\rho, v_x, v_y, v_z, p, B_x, B_y, B_z)$ on a uniform periodic grid. Training
samples random 3D sub-volumes. Rollout runs autoregressively at full resolution.
The loss adds a $\|\nabla\cdot B\|^2$ penalty on top of MSE.

> **Status: in progress.** The pipeline runs end to end and the model trains. The
> results are not publishable yet. Read [Known limitations](#known-limitations)
> before drawing conclusions from anything in `outputs/`.

## Repository layout

```
mhd_surrogate/          the package
├── io/                 HDF5 reader, index handling, normalization, path resolution
├── data/               patch dataset (random sub-volumes, delta targets)
├── models/             3D FNO (spectral conv + pointwise, lift/project)
├── physics/            div(B) operator and conservation diagnostics
├── train/              training loop and composite loss
└── eval/               one-step and autoregressive rollout evaluation
scripts/                command-line entry points
sim/                    pinned upstream SHA, local patch, input deck, build log
tests/                  hermetic unit tests (no simulation data required)
data/                   .athdf snapshots            (untracked, regenerate)
outputs/                checkpoints, stats, figures (untracked)
```

`athena++/`, `data/`, and `outputs/` are **not tracked**. That is roughly 7 GB
between them. Everything needed to regenerate them lives in `sim/` and
`scripts/`.

## Install

```bash
python -m pip install -e ".[dev]"
```

For CUDA, install torch from [pytorch.org](https://pytorch.org) first. The
versions this project was developed against are pinned in `requirements.txt`.

## Quick start (no simulation required)

Runs the whole pipeline in about a minute on synthetic data.

```bash
python scripts/make_synthetic_data.py --out data_synthetic --n 6 --n1 16
python scripts/build_index.py --root data_synthetic --pattern "*.athdf" --out synth_index.jsonl
python -m mhd_surrogate.io.normalization --index synth_index.jsonl --out outputs/synth/stats.json \
    --P 8 --patches_per_pair 4 --batch 2 --max_batches 4
python scripts/train.py --index synth_index.jsonl --stats outputs/synth/stats.json \
    --out outputs/synth --P 8 --patches_per_pair 4 --batch 2 --epochs 1 --device cpu
python scripts/eval_one_step.py --index synth_index.jsonl --stats outputs/synth/stats.json \
    --checkpoint outputs/synth/checkpoint.pt --out outputs/synth/one_step
```

The synthetic fields are analytic and divergence-free by construction. They are
plumbing checks, not physics.

## Full reproduction

**1. Build Athena++ and generate data** (Linux or WSL, needs a C++ toolchain and
serial HDF5 headers)

```bash
sim/build_athena.sh        # clone at pinned SHA, apply patch, configure, make
scripts/make_data.sh       # run the simulation, write data/, rebuild data_index.jsonl
```

[sim/README.md](sim/README.md) covers the pinned revision, what the local patch
does, and the exact configure flags.

**2. Compute normalization statistics**

```bash
python -m mhd_surrogate.io.normalization \
    --index data_index.jsonl --out outputs/stats.json \
    --P 32 --patches_per_pair 50 --batch 4 --max_batches 200
```

**3. Train**

```bash
python scripts/train.py \
    --index data_index.jsonl --stats outputs/stats.json --out outputs/train_run \
    --P 32 --patches_per_pair 50 --batch 4 --epochs 3 --lr 1e-3 --div_lambda 1e-4
```

**4. Evaluate**

```bash
python scripts/eval_one_step.py --index data_index.jsonl --stats outputs/stats.json \
    --checkpoint outputs/train_run/checkpoint.pt --out outputs/one_step

python scripts/eval_rollout.py --index data_index.jsonl --stats outputs/stats.json \
    --checkpoint outputs/train_run/checkpoint.pt --out outputs/rollout \
    --run_id ot3d_128 --steps 10
```

`--steps` may go up to 50, the number of consecutive pairs in the run.

One-step evaluation writes true, predicted, and error slices for
$\rho$, $|v|$, $p$, $|B|$. Rollout writes RMSE, $\nabla\cdot B$, and energy
traces against step count.

## Dataset

| | |
| --- | --- |
| Problem | Orszag–Tang vortex (Athena++ `orszag_tang`) |
| Grid | 128³, periodic, unit box, 32³ meshblocks |
| Solver | HLLD, adiabatic ($\gamma = 5/3$), double precision |
| Output | `variable = prim`, $\Delta t = 0.05$ |
| Indexed | 51 snapshots, *t* ∈ [0, 2.5] (50 consecutive pairs) |

The reader stitches the 64 meshblocks into full `(8, 128, 128, 128)` volumes.
`data_index.jsonl` stores paths **relative to itself**, which keeps the index
portable across machines. `mhd_surrogate.io.pairs` resolves them and maps
Windows drive paths under WSL.

## Known limitations

These are load-bearing. Read them before trusting any number in `outputs/`.

1. **The physics is 2D.** Athena++'s `orszag_tang` generator is the *2D* vortex.
   Extruded on a 128³ mesh, `vel3` and `Bcc3` are identically zero (|max| ~ 1e-16)
   and all *z*-derivatives vanish. Two of eight channels carry no signal, and
   their normalization statistics are numerically degenerate.
2. **A single trajectory.** 51 snapshots, all from one initial condition, with no
   held-out run. Normalization statistics are computed over every pair, including
   the ones evaluation scores on, so current metrics are leakage-contaminated. A
   real split needs additional runs, or at minimum a time-based holdout of this
   run's tail.
3. **The `div(B)` penalty is inert.** With `div_lambda = 1e-4` against a
   divergence term of order 1e-4 and an MSE of order 1, the physics constraint
   contributes about 1e-8 of the loss. As trained, this is a plain MSE regressor.
4. **`div(B)` uses the wrong grid spacing.** The operator defaults to
   `dx = dy = dz = 1.0` while the true spacing is 1/128, so reported divergence
   is off by a factor of 128. It also takes a cell-centered central difference,
   which is not the face-centered quantity Athena++'s constrained transport holds
   at machine zero.
5. **Train and eval resolutions disagree.** Training uses 32³ patches with 12
   Fourier modes. Rollout applies the model to 128³ volumes, where those same 12
   modes span entirely different physical wavelengths.
6. **No baselines.** Rollout RMSE has no reference point. Persistence
   ($U_{t+1} = U_t$) and linear extrapolation are the cheap ones. A
   parameter-matched CNN would be the informative one.
7. **Checkpoints are not self-describing.** `train.py` saves weights and nothing
   else. Both eval paths rebuild `FNO3d()` from defaults, so changing a default
   silently invalidates every existing checkpoint.

## Testing

```bash
pytest tests/       # 36 tests, no simulation data needed
ruff check .
```

Tests cover meshblock stitching round-trips, `div(B)` against analytically known
fields (including a second-order convergence check), normalization round-trips,
FNO shape and resolution invariance, patch and target corner alignment, and index
path resolution.

## License

BSD 3-Clause. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Athena++ is
BSD 3-Clause, © 2016 Princeton University.
