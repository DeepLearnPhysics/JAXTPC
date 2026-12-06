# SCE calibration from cosmic muons

`calib/` measures the space-charge field from the wire images of through-going cosmic muons and
bakes it into a simulator [SCE map](../physics/sce.md). It uses the
[Gauss-Newton hooks](gauss-newton.md) of the differentiable path. The closure test on a
synthetic truth lives in `closure/cosmic/` (its `README.md` has the commands).

## Pipeline

Frame F (cm): `x` = distance from the anode, `y` centred, `z` from the volume's low `z` edge, in
`[0, LZ]`; one drift volume. `calib.frame.Frame` builds it from the volume's `geometry` in the detector
config (`ranges`, `drift_direction`), so no placement is assumed.

Physics inputs are passed explicitly, never defaulted: the recombination parameters
(`calib.charge.recomb_params(cfg, model)`, the simulator's `create_sim_params`), the nominal field `E0`
(`PotModel`, `Truth`, `summarize`), the momentum spectrum at the box entry (`Stage2(spectrum=...)`; its
log-momentum grid is `calib.muon.l_grid(spectrum)`), the Landau ruler variance `kappa` (`Stage1`,
`Stage2`, the generators) and the noise kernel truncation (`Noise(taps_tol)`). The closure defines them
once in `closure/cosmic/common.py`. The collected charge is one formula everywhere,
`calib.charge.collected` (the simulator's `compute_quanta`); `deposit_for_charge` is its closed-form
Modified Box inverse, used by the generator to ask the simulator for a charge.

| step | module | what it does |
|---|---|---|
| stage 1 | `calib.stage1` | per muon, no field: Levenberg-Marquardt fit of the apparent curve (a natural spline: ends + transverse node offsets) and of the charge per group of deposits to the three wire images, on the exact chi2 of the correlated noise (`calib.banded_gn`). `summarize` turns a fit into points with covariance, a cumulative-charge ruler and the sensitivities to the simulator globals |
| hit start | `calib.hitinit` | a truth-free stage-1 start: affine wire/tick maps probed from the simulator, thresholded hits, a robust polyline |
| stage 2 | `calib.stage2` | all muons: Gauss-Newton over the potential coefficients (`calib.potential`, zero on the six faces, drift lines traced by `calib.trace`), with per-muon track, ruler and multiple-scattering nuisances, the Laplace marginal over the scattering, each muon's momentum from its scattering (`Stage2.momentum_update`, `calib.mcs`: Laplace posterior updated inside the fit), and the globals (lifetime, velocity, diffusions, gain, recombination) |
| bake | `calib.bake` | the fitted field to the simulator's HDF5 SCE map (one `shared` local-frame map: `efield_map` = E, `drift_correction_map` = [Dx/v0, Dy, Dz]), plus the inverse map `calib/Dinv` for reconstruction. Where drift lines do not reach the anode D is non-finite; bake warns, and the simulator refuses such a map |

`calib.truth` makes the closure's truth (Poisson field of a space-charge density, traced to the
anode); `calib.muon` holds the momentum grid of a spectrum, CSDA energy loss, scattering and the
Moyal ruler factor;
`calib.drift.drift_velocity(E, T)` is LArSoft's drift velocity (below).

## Numerics

- **Stage-1 pixel table.** `Stage1(cap_patches=135)` sizes the compact pixel table of the band
  loss per plane as `cap_patches` response patches. It does not depend on the deposit count; a fit
  that overflows it logs a warning.
- **Stage-2 Newton step.** The step is solved Jacobi-scaled (field-prior and global curvatures span
  ~1e19), along the scaled eigenvectors with eigenvalue >= `1e-6` only. Directions below that floor
  (which float32 accumulation can leave indefinite) are determined by neither the data nor the prior, so
  they are not stepped: a step of b / floor there grew their coefficients without bound, and the float32
  cancellation in E = E0 + G c then put about ±0.1-1 of noise on the objective, enough to stall the line
  search (measured on the 50-muon closure: 8.4 of a 9.3 decrement was in those directions). A non-positive
  Newton decrement stops the fit as a failure.
- **Trust region.** The charge model's own globals (gain, recombination) move at most
  `glob_step` (0.1, logarithmic) per step: Levenberg-Marquardt damping on their block.
- **Lifetime.** Stage 1's free group charges absorb its image information (`NO_IMAGE`): on the
  50-muon closure set the profiled-to-unprofiled ratio S_ll/Hpp_ll is 3.3e-6 summed (float64 Gram
  sensitivity) and does not grow with the track's drift extent; stage 2 takes it from the charge rows only.
- **Trace guards.** `calib.trace` holds `Ex >= 0.2 E0` in the slope and clips `|E|` to
  `[0.2, 10] E0` for the velocity (`EX_MIN`, `EM_MIN`, `EM_MAX`): only unconstrained corners or lines
  ending on the field cage reach them.
- **Precision.** The closure scripts call `common.full_precision()` (float32 matmuls, not TF32):
  TF32 corrupts the stage-2 normal matrix in its weak directions. `calib` itself sets no global
  JAX configuration.

## Drift velocity

`calib.drift.drift_velocity(E_Vcm, T)` follows LArSoft `DetectorPropertiesStandard::DriftVelocity`
(Walkowiak form, ICARUS parameters): linear `E * uFit(T)` below `xFit(T)` (84 V/cm at 89 K), the
ICARUS fit above. `T` is required. LArSoft's blend to the Walkowiak parameters above 619 V/cm is not
implemented (the ICARUS fit is used there). The closure uses `T = 89 K` and configures the velocity
as `drift_velocity(500, 89)` (0.154426 cm/us).

## Closure defaults

`run_stage1.py`: 12960 deposits per muon, 24 per charge group, coarse-to-fine nodes 20, 7.5,
2.5 cm with 30 iterations at the last level, the config's Modified Box recombination at the local
field in the generator. `run_stage2.py`: the seven globals above, momentum by Laplace inside the fit
(updated after every accepted field step), muons dropped whose stage-1 image chi2 exceeds the noise
expectation by more than 7 sd (`--excess-sd`, data only) and, after the fit, those with chi2/dof
above 3. A stage-2 fit counts as converged (`Stage2.gn_status`, `calib.stage2.gn_check`) only if it stopped on a
Newton decrement below `gn_tol` (measured over the directions the step moves) and the globals are determined given the
field: their Schur complement S in the Jacobi-scaled F + prior (field block floored at `1e-6`) has its smallest
eigenvalue at or above `1e-6`. In that system S_jj = 1 - R_j^2, the fraction of global j's curvature the field does not
explain, so a global degenerate with the field fails the test as well as one degenerate with other globals.
Field-only directions below the floor (eigenvalues of the scaled field block) give a warning, not a failure: the
step does not move them, and their sign is float32 noise. A non-finite or
non-positive decrement stops the fit as `no descent`. `iterate.py` alternates stage 2 and a re-linearised stage 1
until the stage-1 globals (lifetime, velocity, diffusions) each move by less than 1/3 sd and that stage 2
converged; `--max-outer N` runs at most N + 1 stage 2s.

Stage 1 at a fit velocity `v_fit` other than the generator's: the start (and truth) curve is placed in the fit
model's apparent frame (x stretched by `s = v_fit / v_gen`) and the volume mask margin (`segment_mask_margin_cm`,
`--mask-margin` 5 cm) widened by `max(s - 1, 0)` x the drift length.
