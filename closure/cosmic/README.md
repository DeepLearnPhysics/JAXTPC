# Cosmic-muon SCE calibration: closure test

The library is `calib/` (docs: *Differentiable & reco > SCE calibration*). This directory runs it on a
synthetic truth: one 200 x 400 x 500 cm wire volume (`common.py`), the textbook space-charge density
solved exactly (`calib.truth`), cosmic muons with the CSDA energy loss and scattering of a
log-normal momentum spectrum (`calib.muon`).

| file | role |
|---|---|
| `run_stage1.py` | generate muons through the truth, render their images with noise, fit each (`calib.stage1`) |
| `run_stage2.py` | fit the field and the globals from stage-1 outputs (`calib.stage2`), compare with the truth, bake a map |
| `iterate.py` | outer loop: stage 2, then stage 1 re-linearised at the fitted simulator globals, until those globals stop moving and stage 2 converged |
| `s1.sh`, `s2.sh` | Slurm wrappers of the two stages |
| `summaries.py` | stage-1 outputs to stage-2 inputs, cached next to each file (`<file>.sum7.npy`) |
| `gen_ideal.py` | ideal stage-2 inputs straight from the generator (no image, no stage 1) |
| `make_truths.py` | harder truths (non-textbook density, field-cage fault) |
| `check_E.py`, `compare_halves.py`, `compare_seeds.py` | field-model and noise-vs-bias checks of saved fits |

```bash
cd closure/cosmic
# truth field (once): E on a 1.25 cm grid
python3 -c "from calib.truth import make_field; make_field('truth.npz')"
# stage 1: 20 muons per array task (SIF: optional container)
[SIF=<container>] sbatch --array 0-49 <GPU resources> s1.sh out/s1 --truth truth.npz [--start hits]
# stage 2 + bake (one GPU)
[SIF=<container>] sbatch <GPU resources> s2.sh out/s1 out/s2.npz --truth truth.npz [--bake out/map.npz]
# outer iteration on the globals
python3 iterate.py --name it --start-data 'out/s1_*.npy' --s1-args '--truth truth.npz' --s2-args '--truth truth.npz' \
    --s1-res '<sbatch resources>' --s2-res '<sbatch resources>' [--sif <container>] --out-dir out/it --log-dir out/logs
```

`SIF_BIND` (singularity `-B` list) and `JAX_COMPILATION_CACHE_DIR` are read from the environment. `run_stage2.py --gen N`
fits ideal inputs straight from the generator (no stage 1, so only `--globals gain,alpha,beta`).

## Defaults

- Stage 1: 12960 deposits per muon (`--nseg`), 24 per charge group (`--group`), nodes coarse to fine
  20, 7.5, 2.5 cm (`--coarse-cm`, `--node-cm`), 30 LM iterations at the last level (`--iters-final`);
  the generator recombines by Modified Box at the local field. Start at the true apparent curve with
  1 mm jitter (`--start truth`) or truth-free from the image hits (`--start hits`; a 1D image-chi2
  scan of the ends adds a second start, `--no-end-scan` to skip it).
- Stage 2: potential degree 16 (K = 969); the globals lifetime, velocity, both diffusions, gain,
  alpha, beta (`--globals`); each muon's momentum from its scattering, Laplace posterior updated
  after every accepted field step; a data-only cut of
  stage-1 fits whose image chi2 exceeds the noise expectation by more than 7 sd (`--excess-sd`);
  after the fit, muons with chi2/dof > 3 dropped and the fit redone (`--chi2-cut`). The fit reports
  `[converged] yes` only if it stopped on a Newton decrement below `--gn-tol` with F + prior positive
  definite (saved as `converged`, `conv_reason` in the `--save` file).
- `iterate.py`: converged when lifetime, velocity and both diffusions (the globals fed back into stage 1)
  each moved < `--tol` (1/3) sd and that stage 2 converged; gain, alpha, beta are not tested (they jitter
  by ~1 sd between outer iterations with the stage-1 re-runs). Stage-1 tasks write `part_` files renamed
  on a clean exit; tasks without output are resubmitted (`--s1-retries`, 3). `--start-s1` runs the
  iteration-0 stage 1 at `--start-scale` instead of reading `--start-data`.
- Not default, still under study: several coarse-to-fine ladders per muon, keeping the lowest image
  chi2 (`--ladders "20,7.5;7.5;"`); for near-isochronous muons, a second hit start on the
  charge-matched curve (`--start hits --qstart-ux 0.2`); an end registration scan after each node level
  (`--reg-scan 2`: each end moved along the track over +-2 charge groups with the curve and charges kept
  in place, charges re-solved, lowest image chi2 + charge prior kept; refit after the last level if an end moved).

## Known limitations

- One drift volume; CRT ends known to 4 cm; noise and response as simulated (no mis-modelling).
- Stage 1 started at the truth still ends in a local minimum (image chi2 above the true deposits')
  for some muons; these bias the momentum estimate. `--ladders` repairs most of them at a higher
  stage-1 cost. The charges are tied to the deposit index between the ends, so an end that slides
  along the track drags every charge with it; `--reg-scan 2` makes that move (on the s2-fast branch it
  left 45 of 116 failed fits failed vs 99 without it, 0 of 100 controls broken, at 3-4x the stage-1 time).
- The truth-free start misses the truth-start minimum more often, mostly at the ends.
