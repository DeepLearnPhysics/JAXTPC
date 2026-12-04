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
simulator raises `FileNotFoundError` if no path is given. The file holds exactly
one `volume_0`, `volume_1`, … group per detector volume (a different count is an
error), written with `tools.utils.save_sce_data`. Each volume carries two 3-D
grids, in global coordinates:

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

Every volume has its own map (stored per TPC side, which also avoids the field
sign discontinuity at a cathode). `load_sce_maps_local` converts each map into
its volume's **local frame** (`x_local = drift_direction · (x_anode − x_global)`,
y/z centered), and `stack_sce_maps` stacks them, edge-padded to a common grid,
into one `SCEMaps`. The simulator passes `SCEMaps` to its JIT functions as an
argument and scans (or vmaps) it together with the deposits, so volume `i` is
always corrected with map `i`.

- For a `drift_direction == +1` volume the local x axis is reversed, so the
  x-grid is flipped.
- The grid origin comes from the map's own edge: the local origin is
  `drift_direction · (x_anode − x_edge)`, where `x_edge` is the global x of the
  grid's first plane in local order (its lowest x for `drift_direction = −1`,
  its highest for `+1`). A map may start before or
  after the anode; one that does not cover its volume triggers a warning
  (queries outside the grid take the edge value).
- The **E-field vector keeps its global components**; only the grid is
  re-indexed. The field is used only through `|E|` and the angle between the
  track and the field in recombination, and the deposit angles `theta`/`phi`
  are global, so both are in the same frame.
- The correction map's **channel 0 (Δt) is a scalar** and channels 1–2 (Δy, Δz)
  are along y/z, which are not flipped, so none changes sign.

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
builds each volume's closure from its slice of `SCEMaps`. `load_sce_per_volume`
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

## SCE is not a differentiable parameter

The interpolation is built from JAX primitives, so gradients flow through it
with respect to deposit **positions**. The maps themselves are not parameters:
they are loaded at construction and passed to the JIT functions as fixed
arrays. `SimParams.sce_models` exists but is **not read** by the simulator; there
is no learned or optimizable SCE field in the forward pass.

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
