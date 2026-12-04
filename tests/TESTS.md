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

### test_examples.py

Smoke tests for `examples/`. `test_mcs_forward_model` (MCS forward-model physics
checks, no detector) runs by default; the end-to-end example runs (muon fit and
event display, MCS globals fit, small segments run) need `JAXTPC_SLOW_TESTS=1`.

### test_recombination.py (11 tests)

Modified Box model charge recombination (`tools/recombination.py`).

| Test | What it checks |
|------|----------------|
| MIP survival fraction | dE/dx = 2.1 MeV/cm gives R ~ 0.705 (analytical) |
| Higher dE/dx lower survival | dE/dx = 10 produces lower R than dE/dx = 2.1 |
| dE/dx clamping | Very low dE/dx clamps to 1.0 MeV/cm |
| dx = 0 returns zero | No valid step gives zero charge |
| Negative de returns zero | Unphysical input gives zero charge |
| Vectorized correctness | 1000-element batch matches element-wise loop |
| Survival fraction bounds | R stays in [0, 1] for all physical inputs |

### test_drift.py (15 tests)

Electron drift physics (`tools/drift.py`).

| Test | What it checks |
|------|----------------|
| Drift time analytical | Known position gives correct drift distance and time |
| East/West symmetry | Symmetric charges have equal drift distances |
| Charge at anode | Zero drift distance at anode position |
| Plane correction values | Distance subtraction for closer planes |
| Correction clamps | No negative distances after correction |
| Lifetime attenuation formula | exp(-t/lifetime) matches analytical value |
| Zero drift no attenuation | Factor = 1.0 at zero drift |
| Attenuation bounds | Factor in (0, 1] for all distances |

### test_wires.py (15 tests)

Wire geometry and signal calculations (`tools/wires.py`).

| Test | What it checks |
|------|----------------|
| Y-plane closest wire | Correct wire index for angle = 0 |
| Wire distance sign | Half-spacing distance between wires |
| U-plane 60 deg projection | Angled plane wire coordinate projection |
| K-nearest count and order | Shape (n, K) with center wire closest |
| Out-of-bounds wires | OOB indices = -1, distances = NaN |
| Angular scaling at 45 deg | 1/(cos * sin) = 2.0 |
| Angular clipping | theta_y = 0 clips to 5 deg, stays finite |
| Angular symmetry | scaling(-theta) == scaling(theta) |
| Deposit-wire angles | Known geometry gives expected angles |
| Gaussian diffusion normalization | 2D Gaussian integrates to 1.0 |
| Diffusion broadens with drift | Longer drift gives lower peak |
| Signal accumulation | Scatter-add produces correct array values |
| Response drops OOB | Out-of-bounds kernel elements silently dropped |

### test_kernels_dct.py (9 tests)

Response kernel system (`tools/kernels.py`). Uses synthetic DKernel arrays.

| Test | What it checks |
|------|----------------|
| Gaussian kernel normalization | Kernel sums to 1.0 |
| Gaussian kernel symmetry | Point-symmetric: k[i,j] == k[H-1-i, W-1-j] |
| Convolution preserves signal | Total signal preserved for centered kernels |
| Wire count calculation | width = 127, spacing = 0.1 gives 12 wires |
| Interpolation at s = 0 | Returns original kernel shape |
| Interpolation at s = 1 | Returns maximally diffused kernel |
| Batch matches single | vmap result matches individual calls |
| Output shape | Batch returns (N, num_wires, num_time) |

### test_geometry.py (10 tests)

Detector geometry parsing (`tools/geometry.py`).

| Test | What it checks |
|------|----------------|
| Dimensions parsing | YAML gives x = y = z = 432 cm |
| Velocity unit conversion | 1.6 mm/us converts to 0.16 cm/us |
| Time parameter calculation | Correct num_time_steps from drift and sampling |
| Y-plane wire count | Reasonable count for detector size |
| U/V plane symmetry | Same wire count for symmetric geometry |
| Diffusion sigma calculation | Analytical sigma values match |
| Missing YAML returns None | Non-existent file handled gracefully |
| Incomplete YAML returns None | Missing required keys handled gracefully |

### test_noise.py (11 tests)

Noise generation and threshold analysis (`tools/noise.py`).

| Test | What it checks |
|------|----------------|
| RMS formula matches MicroBooNE | sqrt(x^2 + (y + z*L)^2) |
| RMS increases with wire length | Monotonic increase |
| Generated noise correct RMS | Measured RMS within 15% of target |
| Shaped spectrum | Power at 100 kHz > power at 900 kHz |
| White-only noise is flat | series_rms = 0 gives flat spectrum |
| Reproducibility | Same PRNG key gives identical output |
| Y-plane uniform wire length | All wires equal length for angle = 0 |
| U/V varying wire length | Angled planes have varying lengths |
| Threshold analysis correctness | Correct active count and sparsity |
| Zero threshold full density | All entries active when threshold = 0 |

### test_simulation.py (13 tests)

Integration tests and physics validation (`tools/simulation.py`). Tests marked `slow` require response kernel files.

**Software tests:**

| Test | What it checks |
|------|----------------|
| Padding tier selection | Correct tier for various input sizes |
| Exceeds all tiers | Returns largest tier with truncation |
| East/West splitting | Valid mask sums match side counts |
| Padded data preserves entries | Original values intact after padding |
| Zero charge zero output | de = 0 produces all-zero signals |
| Single deposit localization | Signal peaks near expected location |
| Recombination applied | Signal ratio differs from energy ratio |

**Physics validation:**

| Test | What it checks |
|------|----------------|
| More drift more attenuation | Farther charge has weaker signal |
| Linear charge scaling | Signal scales with recombined charge ratio |
| Y-plane signal polarity | Collection plane has net positive signal |
| Diffusion broadens with distance | Longer drift gives wider signal spread |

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
| test_efield_distortions.py | 40 | Space charge effects (`tools/efield_distortions.py`): SCE maps, trilinear interpolation, E-field + spatial displacement |
| test_sce_multivolume.py | 39 | SCE on multi-volume detectors: each volume gets its own map through the volume scan/vmap (unit level and through `process_event_light`), map grids offset from the anode for drift_direction ±1, coverage warning, map/volume count mismatch, producer `compute_drift_corrections` with explicit drift_direction (anode sign opposite to the old inference), drift_direction = +1 producer → HDF5 → loader → simulator round trip vs the analytic drift time of a linear field, field vs track angle in one frame, `check_delta_t_map` (NaN, velocity unit, \|Δt\| bound, absolute time on an offset grid); shared maps stored once (U distinct, not V copies: `shared` group, `map_index`, identical content across drift directions) with the same corrections as per-volume copies; `interpolate_maps` == `interpolate_map_3d`; SCE simulator compiles once over several events and a same-shape map swap via `SimParams.sce_models` (scan and vmap), refusing `sce_models=None` on an SCE simulator; `jax.grad` of the charge w.r.t. the map values is finite and nonzero |
| test_sce_velocity_slow.py | 1 | SCE Δt rescaled to the runtime drift velocity through `process_event` (marked `slow`) |
| test_electronics.py | 21 | RC⊗RC electronics shaping (`tools/electronics.py`) and ADC digitization |
| test_output.py | 8 | Output format conversion (`tools/output.py`): dense ↔ sparse ↔ bucketed, threshold application |
| test_pipeline.py | 20 | Production path (`process_event`) on a compact detector: output layout, track-hit charge per track = attenuated charge, `qs_fractions`, velocity response, default SimParams, compile-cache counts, mirror symmetry of the volumes, dense == bucketed; plus hand-placed deposits on the full detector |
| test_pipeline_forward.py | 22 | Differentiable path: relative L2 against production per plane at uniform pitch, at uniform and mixed pitch; `forward_segments` == `forward`; XLA compile counts; every EMB SimParams gradient vs float64 finite differences |
| test_birks.py | 23 | Birks recombination: hand-computed R, light by energy conservation, dQ/dA_B, dQ/dk_B, dQ/dE vs finite differences; `birks` through `process_event` (wire and a 64 x 64 pixel detector) and `forward`, forward == production, Birks gradients through `forward` vs float64 finite differences; agreement with larnd-sim-jax's Birks to float32 (marked `requires_larndsim`, skipped when `larndsim` cannot be imported) |
| test_pipeline_forward_slow.py | 4 | EMB / Modified Box signal ratio = survival ratio, Modified Box gradients, gradients through deposit positions (marked `slow`) |
| test_pixel_post_response_truth.py | 16 | Pixel readout post-response truth (`tools/track_hits.py` pixel path) |
| test_pixel_kernel_grid.py | 2 | Pixel kernel lookup on the bin-centre grid: total charge over output pixels equals the pad-sum at every sub-pixel offset |
| test_pixel_kernel_timing.py | 7 | Pixel kernel sub-tick timing (`tools/kernels.py`): placed output equals the tick-averaged response at the true arrival time, centroid linearity, d/d(arrival) vs finite differences |
| test_pixel_response_bin.py | 8 | Pixel table applied at each preset's pitch (`response_pixel_bin`): full charge collected, bin = pitch / 10; cubic pixel and wire share the readout window; the loader refuses a pitch that is not the table's (cubic pitch without `response_pixel_bin`, 12 bins per pixel) |
| test_production_io.py | 7 | Production sensor file and config (`production/save.py`, `production/load.py`): delta-encoded wire/digitized/pixel round-trips, empty planes as zero-length datasets, config attributes, uint16 group-size guard |
| test_box_track_hits.py | 4 | Box (group-as-bucket) track-hits path |
| test_qs_fractions.py | 5 | Per-deposit charge-share fractions (`qs_fractions`) |
| test_pixel_kernel_window.py | 3 | Pixel kernel output window is centred on the deposit pixel: mirror symmetry under u → −u |
| test_format3.py | 13 | Format 3 files (`production/save.py`, `tools/loader.py`): step file round-trip and volume split, groups as consecutive runs per volume, hits encode/decode for wire and pixel, `select_hits` (pixel gating on the stored sensor cells, largest entry per cell, negative charges and ties; wire cut), stored charge unit, step_deposit |
