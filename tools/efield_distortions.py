"""
Electric field distortion physics for LArTPC simulation.

Provides tools for generating, loading, and applying electric field
distortions and drift corrections from space charge effects (SCE).

Main components
---------------
- ``generate_toy_efield_map`` : Analytic toy E-field with space-charge-like
  distortions (linear longitudinal + transverse edge effects).
  Returns **separate maps per TPC side** to avoid cathode discontinuity.
- ``compute_drift_corrections`` : Numerical Euler integration of electron
  drift paths through a single-side E-field map, producing per-grid-point
  corrections (channel 0 = drift-TIME delta in μs, channels 1-2 = transverse
  Δy, Δz in cm).
- ``interpolate_map_3d`` : JIT-compatible trilinear interpolation for
  querying a 3D vector field at arbitrary deposit positions.
- ``create_single_interpolation_fn`` : Builds a JIT-compatible interpolation
  function for one volume's SCE map.
- ``load_sce_maps_local`` / ``stack_sce_maps`` : Load an SCE map file,
  express each volume's map in its local frame, and keep each distinct map once
  (``SCEMaps``, the simulator's ``SimParams.sce_models``).
- ``interpolate_maps`` / ``make_sce_fn`` : per-volume query of the stacked maps
  inside the simulator's volume scan.
- ``load_sce_per_volume`` : Same loading, returned as per-volume closures.

Data layout
-----------
E-field maps : (Nx, Ny, Nz, 3) float32, channels [Ex, Ey, Ez] in V/cm
Drift corrections : (Nx, Ny, Nz, 3) float32, channels [Δt (μs), Δy (cm), Δz (cm)]
  — NOTE channel 0 is a drift-TIME correction in μs (not a distance): the actual
  drift time minus the nominal x / v_map, at the drift velocity v_map (nominal
  field) the map was computed with. The simulator rescales it to its runtime
  velocity v (``drift_time_correction``), so the drift time is
  (x + v_map Δt) / v: the runtime velocity acts as a global mobility scale.
  Save v_map with the map ('drift_velocity_cm_us', tools.utils.save_sce_data).
Grid metadata : origin_cm (3,), spacing_cm (3,)

Each map covers a single volume (e.g., volume 0: x ∈ [-L, 0], volume 1: x ∈ [0, +L]),
in global coordinates; its grid need not start at the anode (the local origin is
taken from the grid edge). A file holds one ``volume_<i>`` group per detector
volume (a group may reference another volume's map with a ``map_index``
attribute) or one ``shared`` local-frame map used by every volume.

Frames: in the volume-local frame x_local = drift_direction * (x_anode - x_global),
so the x axis is reversed for drift_direction = +1. The loader re-indexes the grid
and stores the E-field x component along x_local, so one map can serve volumes of
either drift direction; ``make_sce_fn`` converts the field back to GLOBAL
components at query time, the frame of the deposits' theta/phi, which
recombination compares it with.
"""

import os
import warnings
from typing import Any, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp


# =========================================================================
# JIT-compatible interpolation
# =========================================================================

def interpolate_map_3d(positions_cm, field_map, origin_cm, spacing_cm):
    """
    Trilinear interpolation of a 3D vector field at arbitrary positions.

    Uses ``jax.scipy.ndimage.map_coordinates`` with vmap over the three
    vector components.  Fully JIT-compatible.

    Parameters
    ----------
    positions_cm : jnp.ndarray, shape (N, 3)
        Query positions in cm.
    field_map : jnp.ndarray, shape (3, Nx, Ny, Nz)
        Vector field in **channel-first** layout.
    origin_cm : jnp.ndarray, shape (3,)
        Physical coordinates of the grid origin corner ``[0, 0, 0]``.
    spacing_cm : jnp.ndarray, shape (3,)
        Grid spacing in each dimension (cm).

    Returns
    -------
    jnp.ndarray, shape (N, 3)
        Interpolated vector values at each query position.
    """
    # Physical → fractional grid coordinates
    coords = ((positions_cm - origin_cm) / spacing_cm).T  # (3, N)

    def _interp_one(field_3d):
        return jax.scipy.ndimage.map_coordinates(
            field_3d, coords, order=1, mode='nearest'
        )

    # vmap over the 3 channels (leading axis of field_map)
    return jax.vmap(_interp_one)(field_map).T  # (N, 3)


def create_single_interpolation_fn(field_map, origin_cm, spacing_cm):
    """
    Build a JIT-compatible interpolation function for one volume's SCE map.

    Parameters
    ----------
    field_map : jnp.ndarray, shape (3, Nx, Ny, Nz)
        Channel-first vector field map.
    origin_cm : jnp.ndarray, shape (3,)
    spacing_cm : jnp.ndarray, shape (3,)

    Returns
    -------
    fn : callable
        ``fn(positions_cm) → jnp.ndarray (N, 3)``
    """
    def fn(positions_cm):
        return interpolate_map_3d(positions_cm, field_map, origin_cm, spacing_cm)
    return fn


# =========================================================================
# Toy E-field generation (per-side)
# =========================================================================

def generate_toy_efield_map(
    half_x_cm,
    half_y_cm,
    half_z_cm,
    nominal_field_Vcm,
    grid_shape=(22, 22, 22),
    epsilon_max=0.05,
    epsilon_trans=0.02,
):
    """
    Generate per-side toy E-field maps with space-charge-like distortions.

    Models a dual-drift TPC with cathode at x = 0 and anodes at
    x = ±half_x.  Each side is returned as a separate map, avoiding the
    sign discontinuity at the cathode.

    Distortion model:

    1. **Longitudinal (Ex)** — linear correction that preserves the
       total voltage integral::

           East  (x ∈ [-L, 0]): Ex = +E0 * [1 + ε * (2x + L) / L]
           West  (x ∈ [0, +L]): Ex = -E0 * [1 + ε * (-2x + L) / L]

       Consistent with Gauss's law for a uniform positive space-charge
       density (dEx/dx > 0 on east side).

    2. **Transverse (Ey, Ez)** — edge-effect correction proportional to
       (y or z) / half_width and distance from anode / L.

    Parameters
    ----------
    half_x_cm, half_y_cm, half_z_cm : float
        Detector half-widths (cm).
    nominal_field_Vcm : float
        Nominal drift field magnitude (V/cm).
    grid_shape : tuple of int
        Grid dimensions (Nx, Ny, Nz) **per side**.
    epsilon_max : float
        Fractional longitudinal distortion.
    epsilon_trans : float
        Fractional transverse distortion.

    Returns
    -------
    east_side : tuple (efield_map, origin_cm, spacing_cm)
        East TPC (x ∈ [-L, 0]).
    west_side : tuple (efield_map, origin_cm, spacing_cm)
        West TPC (x ∈ [0, +L]).
    """
    Nx, Ny, Nz = grid_shape
    E0 = nominal_field_Vcm
    L = half_x_cm

    y = np.linspace(-half_y_cm, half_y_cm, Ny)
    z = np.linspace(-half_z_cm, half_z_cm, Nz)

    spacing_yz = np.array([
        2.0 * half_y_cm / max(Ny - 1, 1),
        2.0 * half_z_cm / max(Nz - 1, 1),
    ], dtype=np.float64)

    # ---- East side: x ∈ [-L, 0] ----
    x_east = np.linspace(-L, 0, Nx)
    XE, YE, ZE = np.meshgrid(x_east, y, z, indexing='ij')

    east_efield = np.zeros((Nx, Ny, Nz, 3), dtype=np.float32)
    east_efield[..., 0] = E0 * (1.0 + epsilon_max * (2.0 * XE + L) / L)

    dist_anode_east = XE + L  # 0 at anode (-L), L at cathode (0)
    frac_east = np.clip(dist_anode_east / L, 0.0, 1.0)
    east_efield[..., 1] = E0 * epsilon_trans * (YE / half_y_cm) * frac_east
    east_efield[..., 2] = E0 * epsilon_trans * (ZE / half_z_cm) * frac_east

    east_origin = np.array([-L, -half_y_cm, -half_z_cm], dtype=np.float64)
    east_spacing = np.array([
        L / max(Nx - 1, 1), spacing_yz[0], spacing_yz[1],
    ], dtype=np.float64)

    # ---- West side: x ∈ [0, +L] ----
    x_west = np.linspace(0, L, Nx)
    XW, YW, ZW = np.meshgrid(x_west, y, z, indexing='ij')

    west_efield = np.zeros((Nx, Ny, Nz, 3), dtype=np.float32)
    west_efield[..., 0] = -E0 * (1.0 + epsilon_max * (-2.0 * XW + L) / L)

    dist_anode_west = L - XW  # 0 at anode (+L), L at cathode (0)
    frac_west = np.clip(dist_anode_west / L, 0.0, 1.0)
    west_efield[..., 1] = E0 * epsilon_trans * (YW / half_y_cm) * frac_west
    west_efield[..., 2] = E0 * epsilon_trans * (ZW / half_z_cm) * frac_west

    west_origin = np.array([0.0, -half_y_cm, -half_z_cm], dtype=np.float64)
    west_spacing = np.array([
        L / max(Nx - 1, 1), spacing_yz[0], spacing_yz[1],
    ], dtype=np.float64)

    return (
        (east_efield, east_origin, east_spacing),
        (west_efield, west_origin, west_spacing),
    )


# =========================================================================
# Path integration: E-field → drift corrections (single side)
# =========================================================================

def drift_time_correction(delta_t_map_us, map_velocity_cm_us, velocity_cm_us):
    """Drift-time correction (μs) at the runtime ``velocity_cm_us`` from a map's Δt computed at
    ``map_velocity_cm_us``: a uniform change of the electron mobility scales every drift time,
    t = (x / v_map + Δt) v_map / v, so the correction to the nominal x / v is Δt v_map / v."""
    return delta_t_map_us * (map_velocity_cm_us / velocity_cm_us)


# Plausible LAr drift velocities (cm/us): ~0.05 at 100 V/cm to ~0.25 at 1 kV/cm. Outside this band the value
# is almost surely in the wrong unit (the YAML velocity is mm/us; 1.6 mm/us = 0.16 cm/us).
V_MAP_RANGE_CM_US = (0.02, 0.5)


def check_delta_t_map(corr_local, spacing_cm, map_velocity_cm_us=None, x0_cm=0.0):
    """Raise if a local-frame correction map is not a plausible SCE map.

    ``corr_local`` is (Nx, Ny, Nz, 3) with x along the drift; grid index i sits at
    x_local = ``x0_cm`` + i * spacing (distance from the anode). Checks:

    - every value is finite (a NaN would silently propagate into every drift time);
    - ``map_velocity_cm_us``, if given, is a plausible LAr drift velocity in cm/us;
    - channel 0 does not grow like x / v along the drift (an ABSOLUTE drift time,
      >= ~3 us/cm in LAr, instead of the delta t of ``compute_drift_corrections``);
    - |delta t| stays below half the longest nominal drift time on the grid (a
      space-charge delta t is a small fraction of it; an absolute time, or a time
      in ns, is not).
    """
    corr = np.asarray(corr_local, dtype=np.float64)
    if not np.all(np.isfinite(corr)):
        raise ValueError(f'SCE drift-correction map has {int(np.sum(~np.isfinite(corr)))} non-finite values')
    if map_velocity_cm_us is not None:
        v = float(map_velocity_cm_us)
        lo, hi = V_MAP_RANGE_CM_US
        if not (np.isfinite(v) and lo <= v <= hi):
            raise ValueError(
                f'SCE map drift_velocity_cm_us = {v!r} is outside [{lo}, {hi}] cm/us: wrong unit? '
                f'(1.6 mm/us = 0.16 cm/us)')
    v_ref = float(map_velocity_cm_us) if map_velocity_cm_us else 0.3     # 0.3 cm/us: above any LAr drift velocity
    t = corr[..., 0].mean(axis=(1, 2))
    nx = len(t)
    x = float(x0_cm) + np.arange(nx) * float(spacing_cm[0])
    if nx >= 2:
        slope = np.polyfit(x, t, 1)[0]
        if slope > 0.5 / v_ref:
            raise ValueError(
                f'SCE drift-correction channel 0 grows by {slope:.2f} us/cm along the drift: it looks like an '
                f'absolute drift time, but channel 0 must be the delta t (actual minus nominal x / v_map) of '
                f'compute_drift_corrections. Convert the map: delta_t = t_abs - x / v_map.')
    # Slowest plausible velocity for the bound, so a slow map is never refused.
    v_slow = float(map_velocity_cm_us) if map_velocity_cm_us else V_MAP_RANGE_CM_US[0]
    t_max = np.max(np.abs(x)) / v_slow if nx >= 2 else np.inf
    dt_max = float(np.max(np.abs(corr[..., 0])))
    if dt_max > 0.5 * t_max:
        raise ValueError(
            f'SCE drift-correction channel 0 reaches |delta t| = {dt_max:.3g} us, more than half the longest '
            f'nominal drift time on the grid ({t_max:.3g} us): channel 0 must be the delta t in us of '
            f'compute_drift_corrections, not an absolute time or a time in other units.')


def compute_drift_corrections(
    efield_map,
    origin_cm,
    spacing_cm,
    anode_x_cm,
    nominal_field_Vcm,
    drift_velocity_cm_us,
    dt_us=1.0,
    drift_direction=None,
):
    """
    Compute drift corrections for a single TPC side by integrating
    electron paths through an E-field map.

    For each grid point the electron is propagated to the anode using
    vectorised Euler integration (constant-mobility approximation).

    Parameters
    ----------
    efield_map : np.ndarray, shape (Nx, Ny, Nz, 3)
        E-field [Ex, Ey, Ez] in V/cm for one side.
    origin_cm : np.ndarray, shape (3,)
        Physical coordinates of grid origin.
    spacing_cm : np.ndarray, shape (3,)
        Grid spacing per axis.
    anode_x_cm : float
        x-position of the anode for this side (global frame).
    nominal_field_Vcm : float
        Nominal field magnitude (V/cm).
    drift_velocity_cm_us : float
        Nominal drift velocity (cm/μs).
    dt_us : float, optional
        Integration time step (μs).  Default 1.0.
    drift_direction : {+1, -1}, optional
        The volume's ``drift_direction`` (+1: electrons drift toward +x, anode
        at x_max; -1: toward -x, anode at x_min). Pass it explicitly: the sign
        of ``anode_x_cm`` says nothing about the drift direction (e.g. DUNE
        ND-LAr modules off the x = 0 plane). If None, it is inferred from
        which half of the map's x extent holds the anode, which is correct
        whenever the grid lies on the drift side of the anode.

    Returns
    -------
    corrections : np.ndarray, shape (Nx, Ny, Nz, 3)
        Per-grid-point drift corrections. Channel 0 is the drift-TIME delta
        (total_time - nominal_time) in μs at ``drift_velocity_cm_us``;
        channels 1-2 are the transverse spatial displacements [Δy, Δz] in cm.
        Save ``drift_velocity_cm_us`` with the map (see ``drift_time_correction``).
    """
    from scipy.interpolate import RegularGridInterpolator

    Nx, Ny, Nz, _ = efield_map.shape
    E0 = nominal_field_Vcm
    v_nom = drift_velocity_cm_us
    mu = v_nom / E0  # constant mobility (cm/μs per V/cm)

    # Grid coordinate arrays
    gx = origin_cm[0] + np.arange(Nx) * spacing_cm[0]
    gy = origin_cm[1] + np.arange(Ny) * spacing_cm[1]
    gz = origin_cm[2] + np.arange(Nz) * spacing_cm[2]

    # Scipy interpolators (one per component)
    interps = [
        RegularGridInterpolator(
            (gx, gy, gz), efield_map[..., i],
            method='linear', bounds_error=False, fill_value=None,
        )
        for i in range(3)
    ]

    # Flatten all grid points
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing='ij')
    starts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=-1)  # (N, 3)
    N = starts.shape[0]

    if drift_direction is None:
        x_center = 0.5 * (gx[0] + gx[-1])
        drift_direction = 1 if anode_x_cm > x_center else -1
    if drift_direction not in (1, -1):
        raise ValueError(f'drift_direction must be +1 or -1, got {drift_direction!r}')

    # Signed distance to the anode along the drift: >= 0 on the drift side.
    nominal_dist = drift_direction * (anode_x_cm - starts[:, 0])
    behind = nominal_dist < -1e-6          # grid points past the anode: no drift, zero correction
    nominal_dist = np.maximum(nominal_dist, 0.0)
    nominal_time = np.where(v_nom > 0, nominal_dist / v_nom, 0.0)

    # Integration state
    pos = starts.copy()
    total_time = np.zeros(N, dtype=np.float64)
    active = (nominal_dist > 1e-6) & ~behind  # skip points at (or past) the anode

    max_drift = np.max(nominal_dist) if np.any(active) else 0.0
    max_steps = int(3.0 * max_drift / (v_nom * dt_us)) + 10

    # drift_direction -1: electrons drift in -x, done when pos_x <= anode_x
    # drift_direction +1: electrons drift in +x, done when pos_x >= anode_x
    drift_negative = drift_direction == -1

    for _ in range(max_steps):
        if not np.any(active):
            break

        idx = np.where(active)[0]
        pts = pos[idx]

        # Interpolate E-field at active positions
        E = np.empty((len(idx), 3))
        for c in range(3):
            E[:, c] = interps[c](pts)

        # Electron velocity: v = -μ * E (drift opposite to field)
        vel = -mu * E

        # Save pre-step positions for crossing interpolation
        pos_before = pos[idx].copy()

        # Euler step
        pos[idx] += vel * dt_us
        total_time[idx] += dt_us

        # Check anode crossing
        if drift_negative:
            done = pos[idx, 0] <= anode_x_cm
        else:
            done = pos[idx, 0] >= anode_x_cm

        if np.any(done):
            done_abs = idx[done]

            # Interpolate exact crossing fraction to remove overshoot
            dx_to_anode = anode_x_cm - pos_before[done, 0]
            dx_per_step = vel[done, 0] * dt_us
            frac = np.where(np.abs(dx_per_step) > 1e-12,
                            dx_to_anode / dx_per_step, 1.0)
            frac = np.clip(frac, 0.0, 1.0)

            pos[done_abs] = pos_before[done] + vel[done] * (frac[:, None] * dt_us)
            total_time[done_abs] -= (1.0 - frac) * dt_us

            active[done_abs] = False

    # Build corrections: time (scalar) + transverse displacement (vector)
    corrections = np.zeros((N, 3), dtype=np.float32)
    corrections[:, 0] = (total_time - nominal_time).astype(np.float32)
    corrections[:, 1] = (pos[:, 1] - starts[:, 1]).astype(np.float32)
    corrections[:, 2] = (pos[:, 2] - starts[:, 2]).astype(np.float32)

    return corrections.reshape(Nx, Ny, Nz, 3)


# =========================================================================
# Load SCE maps from HDF5
# =========================================================================

_DEFAULT_SCE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), 'config', 'sce_jaxtpc.h5'
)


class SCEVolumes(NamedTuple):
    """Per-volume SCE record, stacked along a leading volume axis (scanned/vmapped with the deposits)."""
    map_index: Any       # (V,) float32: index into SCEMaps.maps (float so the whole SimParams stays grad-able)
    origin_cm: Any       # (V, 3) local-frame coordinates of the map's grid index [0, 0, 0]
    spacing_cm: Any      # (V, 3) the map's grid spacing
    velocity_cm_us: Any  # (V,) drift velocity the map's delta t was computed at
    x_sign: Any          # (V,) -drift_direction: E_global_x = x_sign * E_local_x


class SCEMaps(NamedTuple):
    """SCE maps for the simulator: ``SimParams.sce_models``.

    ``maps`` holds only the U DISTINCT maps (U <= number of volumes), local frame,
    edge-padded to a common grid; it is a loop-invariant operand of the volume
    scan/vmap and is never copied per volume (``interpolate_maps`` gathers the
    8 trilinear corners from it directly). ``volumes`` is the small per-volume
    record that is scanned. With ``mode='nearest'`` semantics the edge padding
    returns the same values as the unpadded map.

    Channels of ``maps``: [Ex, Ey, Ez] (V/cm, local frame: x along x_local, the
    nominal field is +E0 x_local), [delta t (us), delta y (cm), delta z (cm)].
    """
    maps: Any            # (U, Nx, Ny, Nz, 6) float32
    volumes: SCEVolumes


def _warn_coverage(i, vol, origin_local, spacing, shape):
    """Warn when a map does not cover its volume (queries outside clamp to the edge value)."""
    tol = 1e-3
    hi = origin_local + spacing * (np.array(shape[:3]) - 1)
    need_lo = np.array([0.0, vol.ranges_cm[1][0] - vol.yz_center_cm[0], vol.ranges_cm[2][0] - vol.yz_center_cm[1]])
    need_hi = np.array([vol.max_drift_cm, vol.ranges_cm[1][1] - vol.yz_center_cm[0],
                        vol.ranges_cm[2][1] - vol.yz_center_cm[1]])
    gaps = [f'{ax}: map [{origin_local[k]:.2f}, {hi[k]:.2f}] vs volume [{need_lo[k]:.2f}, {need_hi[k]:.2f}] cm'
            for k, ax in enumerate(('x_local', 'y_local', 'z_local'))
            if origin_local[k] > need_lo[k] + tol or hi[k] < need_hi[k] - tol]
    if gaps:
        warnings.warn(f'SCE map for volume {i} does not cover the volume '
                      f'(outside the grid the edge value is used): ' + '; '.join(gaps), stacklevel=3)


def _validate_arrays(name, efield, corr, spacing):
    if efield.shape != corr.shape or efield.ndim != 4 or efield.shape[-1] != 3:
        raise ValueError(f'SCE map {name}: efield {efield.shape} and correction {corr.shape} '
                         f'must both be (Nx, Ny, Nz, 3)')
    if not np.all(spacing > 0):
        raise ValueError(f'SCE map {name}: spacing_cm must be positive, got {spacing}')
    if not np.all(np.isfinite(efield)):
        raise ValueError(f'SCE map {name}: E-field map has non-finite values')


def _to_local(vol_data, vol, name):
    """One global-frame map -> (efield_local, corr_local, origin_local, spacing)."""
    efield = np.array(vol_data['efield_map'], dtype=np.float32)       # (Nx, Ny, Nz, 3)
    corr = np.array(vol_data['drift_correction_map'], dtype=np.float32)
    origin = np.array(vol_data['origin_cm'], dtype=np.float64)
    spacing = np.array(vol_data['spacing_cm'], dtype=np.float64)
    _validate_arrays(name, efield, corr, spacing)
    dd = vol.drift_direction
    if dd == 1:                       # local x runs against global x: reverse the grid
        efield = efield[::-1].copy()
        corr = corr[::-1].copy()
        x_edge = origin[0] + (efield.shape[0] - 1) * spacing[0]
    else:
        x_edge = origin[0]
    efield[..., 0] *= -dd             # E x component along x_local
    origin_local = np.array([dd * (vol.x_anode_cm - x_edge),
                             origin[1] - vol.yz_center_cm[0],
                             origin[2] - vol.yz_center_cm[1]], dtype=np.float64)
    return efield, corr, origin_local, spacing


def load_sce_maps_local(h5_path, volumes):
    """Load an SCE map file and express every volume's map in that volume's local frame.

    Local frame (as ``tools.loader``): x_local = drift_direction * (x_anode - x_global),
    y/z centred on the volume. For ``drift_direction == +1`` the grid's x axis is
    reversed. The grid origin comes from the map's own edge, so a map need not
    start at the anode. The E-field x component is expressed along x_local
    (E_local_x = -drift_direction * E_global_x), so volumes of opposite drift
    direction can share one map; the simulator converts back to global components
    at query time (``SCEVolumes.x_sign``), the frame of the deposits' theta/phi.
    Channel 0 (delta t) is a scalar and channels 1-2 (delta y, delta z) lie along
    unflipped axes, so they never change sign.

    File forms (``tools.utils.save_sce_data``): one ``volume_<i>`` group per detector
    volume (global frame), any of which may instead reference another volume's map
    with a ``map_index`` attribute; or a single ``shared`` group (local frame) used
    by every volume. Volumes that reference the same data share one array object.

    Returns a list (one per volume) of dicts with 'efield' and 'corr' (Nx, Ny, Nz, 3),
    'origin_cm' and 'spacing_cm' (3,) local, 'drift_velocity_cm_us' (or None) and
    'drift_direction'.
    """
    from tools.utils import load_sce_file

    f = load_sce_file(h5_path)
    vol_list, shared = f['volumes'], f['shared']
    if shared is not None and vol_list:
        raise ValueError(f'SCE map file {h5_path} has both a shared map and volume groups')
    if shared is None and len(vol_list) != len(volumes):
        raise ValueError(f'SCE map file {h5_path} has {len(vol_list)} volume groups, '
                         f'the detector has {len(volumes)} volumes: one map per volume '
                         f'(or a map_index reference, or a single shared map) is required')

    if shared is not None:
        ef = np.array(shared['efield_map'], dtype=np.float32)
        co = np.array(shared['drift_correction_map'], dtype=np.float32)
        sp = np.array(shared['spacing_cm'], dtype=np.float64)
        _validate_arrays('shared', ef, co, sp)
        base = dict(efield=ef, corr=co, origin_cm=np.array(shared['origin_cm'], dtype=np.float64),
                    spacing_cm=sp, drift_velocity_cm_us=shared.get('drift_velocity_cm_us'))
        per_vol = [base] * len(volumes)
    else:
        own = {}
        for j, (d, vol) in enumerate(zip(vol_list, volumes)):
            if 'map_index' in d:
                continue
            ef, co, o, sp = _to_local(d, vol, f'volume_{j}')
            own[j] = dict(efield=ef, corr=co, origin_cm=o, spacing_cm=sp,
                          drift_velocity_cm_us=d.get('drift_velocity_cm_us'))
        per_vol = []
        for i, d in enumerate(vol_list):
            j = d.get('map_index', i)
            if j not in own:
                raise ValueError(f'SCE map volume_{i}: map_index {j} does not name a volume with its own map')
            per_vol.append(own[j])

    out = []
    checked = {}
    for i, (m, vol) in enumerate(zip(per_vol, volumes)):
        _warn_coverage(i, vol, m['origin_cm'], m['spacing_cm'], m['efield'].shape)
        key = (id(m['corr']), float(m['origin_cm'][0]))
        if key not in checked:
            try:
                check_delta_t_map(m['corr'], m['spacing_cm'], m['drift_velocity_cm_us'], x0_cm=m['origin_cm'][0])
            except ValueError as e:
                raise ValueError(f'SCE map for volume {i}: {e}') from None
            checked[key] = True
        out.append(dict(m, drift_direction=int(vol.drift_direction)))
    return out


def stack_sce_maps(local_maps, default_velocity_cm_us):
    """Build ``SCEMaps`` from ``load_sce_maps_local`` output, keeping each distinct map once.

    Maps are de-duplicated by identity and by array content (grid placement,
    origin and spacing, stays per volume in ``SCEVolumes``, so volumes whose
    grids differ slightly in size still share identical arrays), edge-padded to a common grid and stacked as (U, Nx, Ny, Nz, 6). A map without
    'drift_velocity_cm_us' is taken to have been computed at ``default_velocity_cm_us``.
    """
    import hashlib

    uniq, index, by_id, by_hash = [], [], {}, {}
    for m in local_maps:
        k_id = (id(m['efield']), id(m['corr']))
        if k_id in by_id:
            index.append(by_id[k_id]); continue
        h = hashlib.sha1()
        for a in (m['efield'], m['corr']):
            a = np.ascontiguousarray(a, dtype=np.float32)
            h.update(str(a.shape).encode()); h.update(a.tobytes())
        k = h.hexdigest()
        if k not in by_hash:
            by_hash[k] = len(uniq)
            uniq.append(np.concatenate([m['efield'], m['corr']], axis=-1).astype(np.float32))
        by_id[k_id] = by_hash[k]
        index.append(by_hash[k])

    shape = tuple(int(max(u.shape[k] for u in uniq)) for k in range(3))

    def _pad(a):
        return np.pad(a, [(0, shape[k] - a.shape[k]) for k in range(3)] + [(0, 0)], mode='edge')

    v = [m['drift_velocity_cm_us'] if m['drift_velocity_cm_us'] is not None else default_velocity_cm_us
         for m in local_maps]
    return SCEMaps(
        maps=jnp.asarray(np.stack([_pad(u) for u in uniq]), dtype=jnp.float32),
        volumes=SCEVolumes(
            map_index=jnp.asarray(np.array(index, dtype=np.float32)),
            origin_cm=jnp.asarray(np.stack([m['origin_cm'] for m in local_maps]), dtype=jnp.float32),
            spacing_cm=jnp.asarray(np.stack([m['spacing_cm'] for m in local_maps]), dtype=jnp.float32),
            velocity_cm_us=jnp.asarray(np.array(v, dtype=np.float32)),
            x_sign=jnp.asarray(np.array([-m['drift_direction'] for m in local_maps], dtype=np.float32)),
        ))


def interpolate_maps(positions_cm, maps, map_index, origin_cm, spacing_cm):
    """Trilinear interpolation of map ``map_index`` of a stacked (U, Nx, Ny, Nz, C) array.

    Same values as ``interpolate_map_3d`` (``order=1``, ``mode='nearest'``: positions
    outside the grid take the edge value), but gathers the 8 corners straight from
    the stacked array, so selecting a map never copies it (also under vmap).
    Returns (N, C).
    """
    shape = maps.shape[1:4]
    hi = jnp.array([n - 1 for n in shape], dtype=jnp.float32)
    c = jnp.clip((positions_cm - origin_cm) / spacing_cm, 0.0, hi)           # (N, 3)
    i0 = jnp.minimum(jnp.floor(c), jnp.maximum(hi - 1.0, 0.0))
    t = c - i0
    i0 = i0.astype(jnp.int32)
    i1 = jnp.minimum(i0 + 1, jnp.array([n - 1 for n in shape], dtype=jnp.int32))
    m = jnp.asarray(map_index).astype(jnp.int32)
    out = 0.0
    for dx in (0, 1):
        ix, wx = (i1[:, 0], t[:, 0]) if dx else (i0[:, 0], 1.0 - t[:, 0])
        for dy in (0, 1):
            iy, wy = (i1[:, 1], t[:, 1]) if dy else (i0[:, 1], 1.0 - t[:, 1])
            for dz in (0, 1):
                iz, wz = (i1[:, 2], t[:, 2]) if dz else (i0[:, 2], 1.0 - t[:, 2])
                out = out + (wx * wy * wz)[:, None] * maps[m, ix, iy, iz]
    return out


def make_sce_fn(maps, vol_sce, nominal_field_Vcm):
    """One volume's SCE closure ``(positions_cm, velocity_cm_us) -> SCEOutputs``.

    ``maps`` is ``SCEMaps.maps`` (all distinct maps) and ``vol_sce`` this volume's
    slice of ``SCEMaps.volumes``, as the simulator's volume scan hands it over; or
    ``vol_sce`` None for the nominal closure (uniform field, no corrections).
    Positions are volume-local (cm). The returned field is in GLOBAL components.
    """
    from tools.config import SCEOutputs

    if vol_sce is None:
        def _nominal(positions_cm, velocity_cm_us):
            n = positions_cm.shape[0]
            return SCEOutputs(
                efield_correction=jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (n, 3)),
                drift_time_corr_us=jnp.zeros(n),
                drift_yz_corr_cm=jnp.zeros((n, 2)))
        return _nominal

    def _sce(positions_cm, velocity_cm_us):
        v = interpolate_maps(positions_cm, maps, vol_sce.map_index, vol_sce.origin_cm, vol_sce.spacing_cm)
        E = v[:, :3] * jnp.stack([vol_sce.x_sign, 1.0, 1.0])                  # local -> global components
        # Channel 3 = delta t (actual minus nominal drift time) at the map's velocity.
        # The runtime velocity scales the electron mobility uniformly:
        # t = x / v + delta_t vm / v = (x + vm delta_t) / v.
        return SCEOutputs(
            efield_correction=E / nominal_field_Vcm,
            drift_time_corr_us=drift_time_correction(v[:, 3], vol_sce.velocity_cm_us, velocity_cm_us),
            drift_yz_corr_cm=v[:, 4:6])
    return _sce


def load_sce_per_volume(h5_path=_DEFAULT_SCE_PATH, volumes=None):
    """
    Load per-volume SCE maps and build JIT-compatible interpolation functions.

    With ``volumes``, maps are converted to volume-local coordinates
    (``load_sce_maps_local``): the returned functions take local-frame positions
    and return the E-field in local-frame components (x along x_local). Without
    ``volumes``, maps are returned in their original (global) coordinates.

    The simulator does not use this; it uses ``stack_sce_maps`` /
    ``SimParams.sce_models``.

    Returns
    -------
    list of (efield_fn, corr_fn, map_velocity_cm_us)
        efield_fn: ``fn(positions_cm) -> (N, 3)`` E-field in V/cm.
        corr_fn: ``fn(positions_cm) -> (N, 3)`` drift corrections [Δt (μs), Δy (cm), Δz (cm)].
        map_velocity_cm_us: the velocity Δt was computed at, or None if not recorded.
    """
    if volumes is not None:
        maps = load_sce_maps_local(h5_path, volumes)
    else:
        from tools.utils import load_sce_data
        if any('map_index' in d for d in load_sce_data(h5_path)):
            raise ValueError('map_index references need volumes= (they are resolved in the local frame)')
        maps = [dict(efield=np.asarray(d['efield_map']), corr=np.asarray(d['drift_correction_map']),
                     origin_cm=np.asarray(d['origin_cm']), spacing_cm=np.asarray(d['spacing_cm']),
                     drift_velocity_cm_us=d.get('drift_velocity_cm_us'))
                for d in load_sce_data(h5_path)]
    results = []
    for m in maps:
        origin = jnp.asarray(m['origin_cm'], dtype=jnp.float32)
        spacing = jnp.asarray(m['spacing_cm'], dtype=jnp.float32)
        efield_fn = create_single_interpolation_fn(jnp.moveaxis(jnp.asarray(m['efield']), -1, 0), origin, spacing)
        corr_fn = create_single_interpolation_fn(jnp.moveaxis(jnp.asarray(m['corr']), -1, 0), origin, spacing)
        results.append((efield_fn, corr_fn, m['drift_velocity_cm_us']))
    return results
