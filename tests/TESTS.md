# JAXTPC Test Suite

Tests covering software correctness and physics validation across all simulation modules. All tests run on CPU with synthetic data; none needs a file outside the repo. The per-module tables below highlight representative checks; the test counts in each heading are the authoritative totals.

## Running Tests

```bash
# Fast tests only (~2.5 min on CPU)
JAX_PLATFORM_NAME=cpu python3 -m pytest tests/ -v -m "not slow"

# All tests including integration (~13 min on CPU)
JAX_PLATFORM_NAME=cpu python3 -m pytest tests/ -v

# With coverage report
JAX_PLATFORM_NAME=cpu python3 -m pytest tests/ -v --cov=tools --cov-report=term-missing
```

## Test Modules

### test_examples.py (5 tests)

Smoke tests for `examples/`. `test_mcs_forward_model` (MCS forward-model physics
checks, no detector) runs by default; the end-to-end example runs (muon fit and
event display, MCS globals fit, small segments run) need `JAXTPC_SLOW_TESTS=1`.

### test_drift_shift.py (5 tests)

The drift shift: where the simulator's drift put each deposit's charge minus where the nominal drift would (`VolumeIntermediates.drift_shift_cm`, `DepositData.drift_shift`, `step_deposit/drift_shift`).

| Test | What it checks |
|------|----------------|
| No SCE | Exactly 0 (not merely small) |
| Constant map | (v_map * delta t, dy, dz) in the local frame at runtime velocities 0.16 and 0.12 cm/us |
| Clamp | A drift time made negative is clamped: a deposit 1 cm from the anode is read out at the anode |
| Global axes | process_event: x shift -drift_direction * v_map * delta t in both volumes; a simulator without SCE gives exactly 0 |

### test_recombination.py (11 tests)

Charge/light partition (`tools/recombination.py`), Modified Box and EMB.

| Test | What it checks |
|------|----------------|
| MIP survival fraction | dE/dx = 2.1 MeV/cm gives R ~ 0.705 (analytical) |
| Higher dE/dx lower survival | dE/dx = 10 produces lower R than dE/dx = 2.1 |
| dx = 0 returns zero | No valid step gives zero charge and light |
| Negative de returns zero | Unphysical input gives zero charge and light |
| Vectorized correctness | Batch matches element-wise loop |
| Survival fraction bounds | R stays in [0, 1] for all physical inputs |
| Q + L = total quanta | Q + L = ΔE / W_ph for Modified Box and EMB |
| Charge/light anticorrelation | Higher E-field gives more charge, fewer photons; light never negative |
| EMB angle | Tracks parallel to the field (φ → 0) recombine more |

### test_drift.py (15 tests)

Electron drift (`tools/drift.py`).

| Test | What it checks |
|------|----------------|
| Drift direction | Anode at x_min (−1) or x_max (+1); zero drift at the anode |
| Plane offset | A plane further from the anode has a shorter drift |
| Positivity | Drift distances are non-negative inside the volume |
| y/z passthrough, symmetry | y/z unchanged; mirrored east/west deposits drift equally |
| Plane correction | Reduces the distance, identity at zero, clamps at zero |
| Drift-time / y-z corrections | Zero deltas are the identity; +Δt lengthens, large −Δt clamps to zero; Δyz shifts y/z |
| JIT | Every drift function runs under `jax.jit` |

### test_wires.py (15 tests)

Wire geometry and accumulation (`tools/wires.py`).

| Test | What it checks |
|------|----------------|
| Pixel position digitization | Pixel index is the floor; offsets stay in range |
| Y-plane wire index | Angle 0: index depends only on z; 2 spacings → offset + 2; half spacing → distance = spacing / 2; negative z below the offset |
| U/V symmetry | ±60° give the same index at the origin |
| Vectorized | Many deposits processed at once |
| Accumulation | Single deposit sums to the kernel; linear in intensity; additive; zero intensity adds nothing; out-of-bounds parts dropped |
| Dense == bucketed | Bucketed accumulation reconstructed to dense matches dense |

### test_kernels_dct.py (9 tests)

Diffusion kernel tables (`tools/kernels.py`). Uses synthetic DKernel arrays.

| Test | What it checks |
|------|----------------|
| Table shape | `(num_s, H, W)` |
| s = 0 matches base | Zero diffusion reproduces the base kernel |
| Sum preserved | Gaussian convolution keeps the total |
| Peak decreases | Peak falls monotonically with diffusion |
| Zero sigma | All s-levels equal the base kernel |
| Interpolation | Shape `(num_wires, kernel_height - 1)`; finite at s = 0 and 1; batch == sequential; JIT |

### test_geometry.py (10 tests)

Detector geometry parsing (`tools/geometry.py`).

| Test | What it checks |
|------|----------------|
| Velocity unit conversion | 1.6 mm/us converts to 0.16 cm/us |
| Time parameters | `num_time_steps` analytically |
| Volume and plane geometry | Volume ranges, plane distances, furthest plane |
| Wire counts | Y-plane count for a 40 cm detector; U/V equal in symmetric geometry |
| Diffusion sigma | Analytical sigma values match |
| YAML loading | Full config loads; missing or incomplete YAML raises |

### test_noise.py (11 tests)

Noise generation (`tools/noise.py`, `tools/coherent_noise.py`).

| Test | What it checks |
|------|----------------|
| Generated noise | RMS within 15% of target; shape `(num_wires, num_ticks)` |
| Shaped spectrum | Power at 100 kHz > power at 900 kHz |
| White-only noise is flat | series_rms = 0 gives flat spectrum |
| Reproducibility | Same PRNG key gives identical output |
| `add_noise` | Correct shapes for all planes; changes the signal; incoherent path deterministic for a key |
| Coherent noise | Shared within a wire group; dict-level applier matches per-plane generation; `coherent=True` tag |

### test_simulation.py (13 tests)

Integration tests and physics validation (`tools/simulation.py`). Tests marked `slow` require response kernel files.

**Software tests:**

| Test | What it checks |
|------|----------------|
| Volume splitting | Deposits spanning both volumes give the right per-volume counts |
| Padded data preserves entries | Original values intact after padding |
| Zero charge zero output | de = 0 produces all-zero signals |
| Single deposit localization | Signal peaks near expected location |
| Recombination applied | Signal ratio differs from energy ratio |
| Edge cases | Determinism; all-east event leaves west empty; a deposit at x = 0 goes west; U/V integrals much smaller than Y |

**Physics validation:**

| Test | What it checks |
|------|----------------|
| More drift more attenuation | Farther charge has weaker signal |
| Linear charge scaling | Signal scales with recombined charge ratio |
| Y-plane signal polarity | Collection plane has net positive signal |
| Diffusion broadens with distance | Longer drift gives wider signal spread |

### test_fit_hooks.py (9 tests)

Fitting hooks (`docs/differentiable/gauss-newton.md`) on small `test_sce.sce_cfg` detectors, N = 64 segments.

| Test | What it checks |
|------|----------------|
| Mask margin | deposits 0.5 cm past the anode / cathode are dropped with margin 0 and kept with margin 1 cm; in-range signals identical; past-anode deposits render as at the anode, both drift directions (2); margin < 0 or > 0 with two volumes → `ValueError` |
| Factorised forward == `forward_segments` | `accumulate_response_signals` of `intensity × response_patch` reproduces every plane, value and JVP (track end points + uniform SCE displacement); every (volume, plane) on a two-volume detector |
| Refusals | EMB, and a simulator without `differentiable=True, n_segments` → `ValueError` |
| EMB on `forward_segments` | warns once per simulator (segments carry no direction) |

### calib (SCE calibration, `docs/differentiable/sce-calibration.md`)

| Module | Tests | What it checks |
|------|---|----------------|
| test_calib.py | 17 | `calib.drift.drift_velocity` against a float64 transcription of LArSoft's `DriftVelocity` (linear branch below xFit, 87 and 89 K), zero at E <= 0, gradient vs finite differences; `calib.banded_gn` loss and normal equations == the dense K-weighted residual with autodiff (3 kernel/path variants); `Stage2.newton_step`: the Newton step inside the trust region on badly scaled curvature, the trust region on the charge globals (a descent step at the bound), floored negative curvature; `calib.charge.recomb_params` == `create_sim_params`'s (a missing parameter raises); the EMB charge model's finite gradients for a track along the field; `calib.charge.collected` == the Modified Box formula with the config's parameters, `deposit_for_charge` inverts it, `collected_slope` its derivative, EMB without the angle raises, Birks == the simulator's survival; `calib.bake.write_map`/`read_map` round trip, and the simulator's loader on a baked map gives drift time (x + Dx)/v, the landing shift (Dy, Dz) and the field in global components; `calib.frame.Frame` from a volume's geometry (both drift directions: round trip, anode distance, `mm_scale`, box corners, local z); `calib.muon.l_grid` follows the spectrum and `l_prior` is normalised on it; `Stage2`/`Stage1`/`Noise` without their physics inputs raise, `Truth` refuses another nominal field or box |
| test_stage2_mcs.py | 3 | the scattering factor reproduces `muon.mcs_cov`; (slow) the Laplace momentum posterior (`ev_newton`) vs the dense posterior of the same evidence; the one-trace evidence == the full system, and its derivatives |
| test_stage2_marginal.py | 1 | (slow) the field gradient of the Laplace marginal's log det vs finite differences |
| test_stage2_convergence.py | 11 | `Stage2.gn` convergence status (`gn_check`) on synthetic quadratics: a PD system converges; a near-null field mode (either sign) converges with a warning; a global below the floor (either sign), a near-collinear globals pair (Schur block below the floor) or a global correlated 1 - 1e-14 with the field is NOT converged (0.9 converges); the iteration limit is not converged; the momentum-hook path stops only when the means are stable; `gn_check` directly |
| test_iterate.py | 12 | `closure/cosmic/iterate.py --dry` on hand-made stage-2 outputs: converged only when the four stage-1 globals moved < 1/3 sd and stage 2 converged (charge globals ignored; a missing status is not converged); per-job `part_` files, resume from the task's earlier ones, rename on exit; unfitted stage-1 globals keep their start scale; a pending stage 1 resubmits only missing tasks without repeating history; a finished rerun keeps one history entry; a rerun with other ids / `--per-task` / `--s1-args` is refused; `--start-s1` |
| test_closure_smoke.py | 2 | (slow) closure end to end on CPU: a coarse truth, stage 1 on two muons (sensitivity Gram matrix PSD, 0 <= S_jj <= Hpp_jj, `--resume` keeps fitted muons), stage 2 with the seven globals (convergence status saved), the bake; stage 1 at a fit velocity x 1.03 (apparent-frame stretch, mask margin) |

### Pipeline fixtures

`tests/conftest.py` provides `compact_detector` (cubic_wireplane with the full 216 cm drift but
a 60 x 60 cm readout, optional per-plane pitch), `synthetic_tracks` (80 deterministic deposits,
three tracks, both volumes) and `count_compiles`. `tests/gradient_checks.py` holds the
AD-vs-finite-difference helpers.

### Additional modules

The modules above are documented test-by-test; the remaining suites are listed here with their totals and focus. Run `pytest <file> -v` for the per-test breakdown.

| Module | Tests | Focus |
|--------|-------|-------|
| test_deposit_data.py | 21 | `DepositData`/`VolumeDeposits` construction, volume splitting, padding, group/track lookups |
| test_efield_distortions.py | 45 | Space charge effects (`tools/efield_distortions.py`): SCE maps, trilinear interpolation, E-field + spatial displacement |
| test_sce_multivolume.py | 39 | SCE on multi-volume detectors: each volume gets its own map through the volume scan/vmap (unit level and through `process_event_light`), map grids offset from the anode for drift_direction ±1, coverage warning, map/volume count mismatch, producer `compute_drift_corrections` with explicit drift_direction (anode sign opposite to the old inference), drift_direction = +1 producer → HDF5 → loader → simulator round trip vs the analytic drift time of a linear field, field vs track angle in one frame, `check_delta_t_map` (NaN, velocity unit, \|Δt\| bound, absolute time on an offset grid); shared maps stored once (U distinct, not V copies: `shared` group, `map_index`, identical content across drift directions) with the same corrections as per-volume copies; `interpolate_maps` == `interpolate_map_3d`; SCE simulator compiles once over several events and a same-shape map swap via `SimParams.sce_models` (scan and vmap), refusing `sce_models=None` on an SCE simulator; `jax.grad` of the charge w.r.t. the map values is finite and nonzero |
| test_sce_velocity_slow.py | 1 | SCE Δt rescaled to the runtime drift velocity through `process_event` (marked `slow`) |
| test_sce.py | 3 | Position gradient of the SCE lookup vs float64 finite differences (central in a cell, a subgradient on nodes and faces, 0 outside); EMB track-field angle and its gradients finite for a track parallel to E and at E = 0; `track_field_angle` == arccos \|cos\| |
| test_sce_sim.py | 8 | Through the simulator (marked `slow`): a constant-displacement map == no SCE with the deposits moved by D, both drift directions (scan, vmap); map-value gradients through `forward_segments` vs finite differences (5 channels); `forward` / `forward_segments` == `process_event` with a map |
| test_electronics.py | 23 | RC⊗RC electronics shaping (`tools/electronics.py`) and ADC digitization |
| test_output.py | 10 | Output format conversion (`tools/output.py`): dense ↔ sparse ↔ bucketed, threshold application |
| test_pipeline.py | 23 | Production path (`process_event`) on a compact detector: output layout, track-hit charge per track = attenuated charge, `qs_fractions`, `in_window` bits, a drift shift of exactly 0 without SCE, velocity response, default SimParams, compile-cache counts, mirror symmetry of the volumes, dense == bucketed; plus hand-placed deposits on the full detector |
| test_pipeline_forward.py | 22 | Differentiable path: relative L2 against production per plane at uniform pitch, at uniform and mixed pitch; `forward_segments` == `forward`; XLA compile counts; every EMB SimParams gradient vs float64 finite differences |
| test_birks.py | 23 | Birks recombination: hand-computed R, light by energy conservation, dQ/dA_B, dQ/dk_B, dQ/dE vs finite differences; `birks` through `process_event` (wire and a 64 x 64 pixel detector) and `forward`, forward == production, Birks gradients through `forward` vs float64 finite differences; agreement with larnd-sim-jax's Birks to float32 (marked `requires_larndsim`, skipped when `larndsim` cannot be imported) |
| test_pipeline_forward_slow.py | 4 | EMB / Modified Box signal ratio = survival ratio, Modified Box gradients, gradients through deposit positions (marked `slow`) |
| test_pixel_post_response_truth.py | 16 | Pixel readout post-response truth (`tools/track_hits.py` pixel path) |
| test_pixel_kernel_grid.py | 2 | Pixel kernel lookup on the bin-centre grid: total charge over output pixels equals the pad-sum at every sub-pixel offset |
| test_pixel_kernel_timing.py | 7 | Pixel kernel sub-tick timing (`tools/kernels.py`): placed output equals the tick-averaged response at the true arrival time, centroid linearity, d/d(arrival) vs finite differences |
| test_pixel_response_bin.py | 8 | Pixel table applied at each preset's pitch (`response_pixel_bin`): full charge collected, bin = pitch / 10; cubic pixel and wire share the readout window; the loader refuses a pitch that is not the table's (cubic pitch without `response_pixel_bin`, 12 bins per pixel) |
| test_production_io.py | 7 | Production sensor file and config (`production/save.py`, `production/load.py`): delta-encoded wire/digitized/pixel round-trips, empty planes as zero-length datasets, config attributes, uint16 group-size guard |
| test_box_track_hits.py | 9 | Box (group-as-bucket) track-hits path; `CapacityOverflow` with reason `maxg_overflow`, `max_keys_overflow` (box and merge), `max_buckets_overflow` |
| test_qs_fractions.py | 5 | Per-deposit charge-share fractions (`qs_fractions`) |
| test_pixel_kernel_window.py | 3 | Pixel kernel output window is centred on the deposit pixel: mirror symmetry under u → −u |
| test_production_format.py | 19 | Production format 4 (`tools/loader.py`, `production/save.py`, `production/load.py`): edep-sim step files read through mctruth in Geant4 and file order, format 3 refused, the step order and its ties, volume split; files that do not depend on track numbering; step_deposit rows in step-file order with groups numbered by first row and their drift shift, the steps' readout positions in the nominal frame (`load_event_steps` `apparent_mm`); plane-local hits and corr (block order a function of the hits, independent of the simulator's numbering; round trip through corr for wire and pixel); merged inputs and group tracks; `select_hits` (pixel gating on the stored sensor cells, largest entry per cell, negative charges and ties; wire cut), stored charge unit; `CapacityOverflow('total_pad_overflow')` from the loader, the exception's reason check and pickling |
| test_run_batch.py | 6 | `production/run_batch.py` as a subprocess with a timeout (marked `slow`): a `total_pad` overflow skips the event (entry gap, `skipped/` rows in all four files, summary counts, exit 0), an empty `skipped/` when nothing is skipped, and a plain `RuntimeError` in the simulation, a failing save (threaded and serial) or a failing read exit non-zero |
| test_input_files.py | 1 | `production/save.py:input_file_record` / `write_input_files`: path and sha256 of each simulator input file in the output config |
| test_response_invariants.py | 10 | Response invariants: charge independent of sub-pitch offset, wire-tiling repair of the collection kernel, sub-tick phase does not change width, index conventions of deposit preparation and bucket mapping agree |
