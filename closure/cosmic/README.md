# Cosmic-muon SCE calibration: closure test

The library is `calib/` (docs: *Differentiable & reco > SCE calibration*). This directory runs it on a
synthetic truth: one 200 x 400 x 500 cm wire volume (`common.py`), the textbook space-charge density
solved exactly (`calib.truth`), cosmic muons with the CSDA energy loss and scattering of a
log-normal momentum spectrum (`calib.muon`). `common.py` defines the closure's physics inputs once
(nominal field `E0`, temperature `T_K` and the velocity computed from them, the momentum spectrum
`SPECTRUM`, the Landau ruler `KAPPA`, the frame `FRAME` from the config's geometry); the scripts pass
them to the generators and both stages.

| file | role |
|---|---|
| `run_stage1.py` | generate muons through the truth, render their images with noise, fit each (`calib.stage1`) |
| `run_stage2.py` | fit the field and the globals from stage-1 outputs (`calib.stage2`), compare with the truth, bake a map |
| `iterate.py` | the Slurm driver: stage 1 array, stage 2, then stage 1 re-linearised at the fitted simulator globals, until those globals stop moving and stage 2 converged |
| `summaries.py` | stage-1 outputs to stage-2 inputs, cached next to each file (`<stem>.sum9.npy`) |
| `muons.py` | the true muon paths (chord, momentum, scattering), shared by `run_stage1.py` and `gen_ideal.py` |
| `gen_ideal.py` | ideal stage-2 inputs straight from the generator (no image, no stage 1; used by the stage-2 tests) |

```bash
cd closure/cosmic
# truth field (once): E on a 1.25 cm grid
python3 -c "import common as C; from calib.truth import make_field; make_field('truth.npz', box=C.BOX, E0=C.E0)"
# stage 1 (20 muons per array task) at --start-scale, stage 2, re-linearised stage 1, ... until converged
python3 iterate.py --name it --start-s1 --n-muons 1000 --s1-args '--truth truth.npz' --s2-args '--truth truth.npz' \
    --s1-res '<sbatch resources>' --s2-res '<sbatch resources>' [--sif <container>] --out-dir out/it --log-dir out/logs
# one pass (stage 1 + one stage 2, no re-linearisation): add --max-outer 0; bake the map: --s2-args '... --bake out/map.npz'
# existing stage-1 outputs instead of --start-s1: --start-data 'out/s1_*.npy' [--start-scale <their --fit-scale>]
```

`SIF_BIND` (singularity `-B` list) and `JAX_COMPILATION_CACHE_DIR` are read from the environment.

## Defaults

- Stage 1: 12960 deposits per muon (`--nseg`), 24 per charge group (`--group`), nodes coarse to fine
  20, 7.5, 2.5 cm (`--coarse-cm`, `--node-cm`), 30 LM iterations at the last level (`--iters-final`);
  the generator recombines by the config's Modified Box at the local field. Start at the true apparent curve with
  1 mm jitter (`--start truth`) or truth-free from the image hits (`--start hits`; a 1D image-chi2
  scan of the ends adds a second start, `--no-end-scan` to skip it).
- Stage 2: potential degree 16 (K = 969); the globals lifetime, velocity, both diffusions, gain,
  alpha, beta (`--globals`); each muon's momentum from its scattering, Laplace posterior updated
  after every accepted field step; a data-only cut of
  stage-1 fits whose image chi2 exceeds the noise expectation by more than 7 sd (`--excess-sd`);
  after the fit, muons with chi2/dof > 3 dropped and the fit redone (`--chi2-cut`). The fit reports
  `[converged] yes` only if it stopped on a Newton decrement below `--gn-tol` and the globals are determined
  given the field (their Schur complement in the Jacobi-scaled normal matrix, not rescaled, has its smallest
  eigenvalue >= the step's floor `EIG_FLOOR`, 1e-6). Field-only directions below the floor are a warning,
  not a failure: the step does not move them, and their sign is float32 noise. Saved in the `--save` file as `converged`, `conv_reason`,
  `conv_warning`, `newton_dec`, `schur_min_eig`, `n_floor_field`.
- Stage 1 at a fit velocity other than the generator's (`--fit-scale velocity_cm_us=s`): the start
  (and truth) curve is placed in the fit model's apparent frame (x stretched by s) and the volume mask
  margin (`--mask-margin`, 5 cm) widened by max(s - 1, 0) x the drift length.
- `iterate.py`: converged when lifetime, velocity and both diffusions (the globals fed back into stage 1)
  each moved < `--tol` (1/3) sd and that stage 2 converged; gain, alpha, beta are not tested (they jitter
  by ~1 sd between outer iterations with the stage-1 re-runs). A stage-1 global stage 2 does not fit keeps
  its `--start-scale`. Outer iterations are numbered 0 .. `--max-outer`, so `--max-outer N` runs at most
  N + 1 stage 2s. Each stage-1 job writes its own `part_s1it<k>_<task>.<jobid>.npy`, resumes from the
  task's earlier part files (`run_stage1.py --resume`: fitted muons are kept, not refitted) and is renamed
  to `s1it<k>_<task>.npy` on a clean exit; tasks without output are resubmitted (`--s1-retries`, 3).
  The muon ids, `--per-task` and `--s1-args` are stored in `state.json`; a rerun with others is refused.
  A rerun of a finished run does not repeat its history entry.

## Known limitations

- One drift volume; CRT ends known to 4 cm; noise and response as simulated (no mis-modelling).
- Stage 1 started at the truth still ends in a local minimum (image chi2 above the true deposits')
  for some muons; these bias the momentum estimate. The charges are tied to the deposit index between
  the ends, so an end that slides along the track drags every charge with it, a move the fit's local
  steps do not make.
- The truth-free start misses the truth-start minimum more often, mostly at the ends.
