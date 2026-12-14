# Space Charge Effects (SCE)

In a liquid-argon TPC, slow-moving positive argon ions build up a space-charge
density that distorts the drift field. Electrons no longer drift straight along a
uniform field: their arrival **time** shifts and their transverse position
**displaces**. JAXTPC models this per volume as an SCE map queried at each
deposit's position and applied in the drift step. Code lives in
`tools/efield_distortions.py` (maps + interpolation) and `tools/drift.py`
(application).

## The SCE maps

SCE is off unless the simulator is built with `include_electric_dist=True` and an
`electric_dist_path` (`--sce PATH` in `production/run_batch.py`). **JAXTPC ships no
SCE map**: the default path `config/sce_jaxtpc.h5` does not exist, and the
simulator raises `FileNotFoundError` if no path is given. Files are written with
`tools.utils.save_sce_data` in one of two forms:

- **per volume**: exactly one `volume_0`, `volume_1`, … group per detector volume
  (a different count is an error), in global coordinates. A group may instead
  hold only an attribute `map_index = j` to reuse volume `j`'s map (as placed in
  volume `j`'s local frame) without storing it again;
- **shared**: a single `shared` group, in the volume-local frame (below), used by
  every volume (`save_sce_data(path, shared={...})`).

Each stored map carries two 3-D grids:

- an **E-field map** `(Nx, Ny, Nz, 3)` — the distorted field `[Ex, Ey, Ez]` in
  V/cm, and
- a **drift-correction map** `(Nx, Ny, Nz, 3)` — the per-grid-point corrections.

!!! danger "Channel 0 of the correction map is a drift TIME (µs), not a distance"
    In the drift-correction map, **channel 0 is a drift-*time* delta in µs**
    (`total_time − nominal_time`), and channels 1–2 are the transverse spatial
    displacements `[Δy, Δz]` in cm. **Time is the primary quantity; the corrected
    drift distance is derived from it** (`distance = time × velocity`, in
    `drift.apply_drift_corrections`). This is a genuine footgun: it is easy to
    assume channel 0 is a Δx distance like channels 1–2. It is not. Nor is it an
    absolute drift time. On load, `check_delta_t_map` raises if the map has
    non-finite values, if channel 0 grows like `x / v` along the drift, if
    `|Δt|` exceeds half the longest nominal drift time on the grid, or if
    `drift_velocity_cm_us` is outside 0.02–0.5 cm/µs (a velocity in mm/µs).

### The map's drift velocity

Δt is computed at the drift velocity `v_map` (at the nominal field) given to
`compute_drift_corrections`; store it with the map as the per-volume attribute
`drift_velocity_cm_us` (`save_sce_data(..., [{..., 'drift_velocity_cm_us': v}])`).
At run time the simulator rescales Δt to its `SimParams.velocity_cm_us` = v
(`drift_time_correction`):

```python
drift_time_corr_us = delta_t * v_map / v      # t = x / v + delta_t v_map / v = (x + v_map delta_t) / v
```

so the runtime velocity is a global mobility scale: every drift time scales as
1 / v, and with v = v_map the drift time is exactly the map's. A map without the
attribute is assumed to have been computed at the configured velocity.

### Per-volume maps and the local frame

`load_sce_maps_local` expresses every volume's map in that volume's **local
frame** (`x_local = drift_direction · (x_anode − x_global)`, y/z centered):

- For a `drift_direction == +1` volume the local x axis is reversed, so the
  x-grid is flipped.
- The grid origin comes from the map's own edge: the local origin is
  `drift_direction · (x_anode − x_edge)`, where `x_edge` is the global x of the
  grid's first plane in local order (its lowest x for `drift_direction = −1`,
  its highest for `+1`). A map may start before or after the anode; one that
  does not cover its volume triggers a warning (queries outside the grid take
  the edge value).
- The **E-field x component is stored along `x_local`**
  (`E_local_x = −drift_direction · E_global_x`, so the nominal field is `+E0`
  for every volume). This lets volumes of opposite drift direction share one
  map. At query time `make_sce_fn` converts the field back to **global
  components** (`E_global_x = x_sign · E_local_x`, `x_sign = −drift_direction`),
  because recombination compares it with the deposit angles `theta`/`phi`, which
  are global.
- The correction map's **channel 0 (Δt) is a scalar** and channels 1–2 (Δy, Δz)
  are along y/z, which are not flipped, so none changes sign.

### Distinct maps are kept once

`stack_sce_maps` builds `SCEMaps`, which the simulator puts in
`SimParams.sce_models`:

- `maps` — `(U, Nx, Ny, Nz, 6)`, only the **U distinct** maps (channels
  `[Ex, Ey, Ez, Δt, Δy, Δz]`, local frame), edge-padded to a common grid.
  Volumes that use the same map (a `shared` group, `map_index` references, or
  identical content found at load, also across drift directions) share one
  entry.
- `volumes` — a small per-volume record (`SCEVolumes`: `map_index`, local
  `origin_cm`, `spacing_cm`, the map's `velocity_cm_us`, `x_sign`).

Inside the JIT, only the per-volume record is scanned (or vmapped) with the
deposits. `maps` is a loop-invariant operand: `interpolate_maps` gathers the 8
trilinear corners of volume `i`'s map `maps[map_index[i]]` directly, so a map is
never copied per volume (also under `vmap`). A detector whose volumes all share
one map holds one copy on the device.

Because the maps live in `SimParams` (a JIT argument), a different set of maps
**of the same shapes** can be passed per call without recompiling:

```python
params = sim.default_sim_params._replace(sce_models=other_maps)
sim.process_event(deposits, sim_params=params)
```

A simulator built with SCE **raises** `ValueError` if called with
`sce_models=None` (e.g. `SimParams` from `create_sim_params`, which carries no
maps), so SCE is never dropped silently; start from `sim.default_sim_params`.
Running without SCE needs a simulator built without it
(`include_electric_dist=False`).

### Producing a map

`compute_drift_corrections(efield_map, origin_cm, spacing_cm, anode_x_cm, ...,
drift_direction=dd)` integrates electron paths in global coordinates. Pass the
volume's `drift_direction`: the anode's sign does not give it (28 of the 70
DUNE ND-LAr volumes and one DUNE FD1 volume have an anode on the "wrong" side
of `x = 0`). If omitted it is inferred from which half of the grid holds the
anode. Grid points behind the anode get zero correction.

## Interpolation

Both maps are queried with **trilinear interpolation** (`interpolate_map_3d`,
built on `jax.scipy.ndimage.map_coordinates`, `order=1`, `mode='nearest'`),
vmapped over the three field components. `create_single_interpolation_fn` closes
over one volume's map + grid metadata (`origin_cm`, `spacing_cm`) and returns a
JIT-compatible `fn(positions_cm) → (N, 3)`. In the simulator, `make_sce_fn`
builds each volume's closure from `SCEMaps.maps` and that volume's slice of
`SCEMaps.volumes`, interpolating with `interpolate_maps` (same values as
`interpolate_map_3d`, gathered from the stacked maps). `load_sce_per_volume`
returns one `(efield_fn, corr_fn, map_velocity_cm_us)` triple per volume for use
outside the simulator.

## Application in the drift step

For each deposit, the SCE closure interpolates the correction map at the deposit
position, then `drift.apply_drift_corrections` folds it in:

```python
corrected_time     = max(drift_time_us + delta_t_us, 0.0)   # time is primary
corrected_distance = corrected_time * velocity_cm_us        # distance derived
corrected_yz       = positions_yz_cm + delta_yz_cm          # transverse displacement
```

So SCE enters the pipeline as **(a) an E-field distortion** — the interpolated
field feeds the recombination / drift physics — **and (b) a spatial + temporal
displacement** of where and when the charge arrives. The corrected drift distance
then flows on into the diffusion level `s` (see [response kernels](response-kernels.md))
and the corrected `(y, z)` into wire/pixel projection.

The displacement each deposit actually got is kept: `VolumeIntermediates.drift_shift_cm`
= `(velocity_cm_us * (corrected_time - drift_time_us), corrected_yz - positions_yz_cm)`,
exactly 0 without SCE, written per step to the production `step_deposit` file as
`drift_shift` (mm, global axes). Labels that must sit on the hits (particle end points,
vertices) take it from there rather than evaluating the map again; see
[data formats](../production/data-formats.md#step-deposit).

## Gradients

The interpolation is built from JAX primitives and is linear in the map values,
and `SimParams.sce_models` is a JIT argument of the differentiable path too, so
gradients flow with respect to deposit **positions** and to the **map values**
(`sce_models.maps`; tested through `process_event_light`, where the charge
depends on the field, and against finite differences through `forward_segments`
in `tests/test_sce_sim.py`). The position gradient is constant within a grid cell;
on a cell boundary it is a subgradient (exactly on a grid face the clamp splits
the tie: half the inside derivative; `tests/test_sce.py`). `map_index` is stored
as float32 so that `jax.grad` over a whole `SimParams` is allowed; its gradient
is meaningless. No optimizable or learned SCE model beyond these grids exists.

The track–field angle of EMB recombination is `tools.physics.track_field_angle`,
`atan2(|t × E|, |t · E|)` with a safe norm: its gradient is finite for a track
parallel to the field and at `E = 0` (angle 0 there; recombination is total). The
`arccos` of `|cos|` gives NaN gradients in both cases.

## Toy / utility generators

For testing and map authoring (no real detector map required),
`tools/efield_distortions.py` provides:

- `generate_toy_efield_map` — an analytic space-charge-like field with a linear
  longitudinal distortion plus transverse edge effects, returned as **separate
  east/west side maps** (again, to avoid the cathode discontinuity).
- `compute_drift_corrections` — numerically integrates electron drift paths
  through a single-side E-field map (vectorized Euler integration to the anode),
  producing the correction map in the same layout as the loaded maps: **channel 0
  = Δt (µs)**, channels 1–2 = Δy, Δz (cm). Pass the volume's `drift_direction`.

These are utilities/toy generators, not part of the default forward pass; the
production path loads real maps via `load_sce_per_volume`.
