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
- ``load_sce_maps_local`` / ``stack_sce_maps`` : Load one map per detector
  volume from HDF5, convert each to its volume's local frame, and stack them
  (``SCEMaps``) so the simulator's volume scan gives every volume its own map.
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
taken from the grid edge). The file must hold exactly one ``volume_<i>`` group per
detector volume. For JIT usage, maps are transposed to (3, Nx, Ny, Nz)
channel-first layout and passed to ``interpolate_map_3d``.

Frames: in the volume-local frame x_local = drift_direction * (x_anode - x_global),
so the x axis is reversed for drift_direction = +1. The loader re-indexes the grid
accordingly but keeps the E-field vector in GLOBAL components, the frame of the
deposits' theta/phi, which recombination compares it with.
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


class SCEMaps(NamedTuple):
    """Per-volume SCE maps in volume-local coordinates, stacked along a leading volume axis.

    Passed to the simulator's JIT functions as an argument and sliced by the volume
    scan/vmap, so every volume uses its own map. Grids are edge-padded to a common
    (Nx, Ny, Nz); with ``mode='nearest'`` interpolation the padding returns the same
    values as the unpadded map.
    """
    efield: Any          # (V, 3, Nx, Ny, Nz) E-field [Ex, Ey, Ez] in V/cm, GLOBAL axis orientation
    corr: Any            # (V, 3, Nx, Ny, Nz) [delta t (us), delta y (cm), delta z (cm)]
    origin_cm: Any       # (V, 3) local-frame coordinates of grid index [0, 0, 0]
    spacing_cm: Any      # (V, 3)
    velocity_cm_us: Any  # (V,) drift velocity each map's delta t was computed at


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
        warnings.warn(f'SCE map volume_{i} does not cover volume {i} '
                      f'(outside the grid the edge value is used): ' + '; '.join(gaps), stacklevel=3)


def load_sce_maps_local(h5_path, volumes):
    """Load per-volume SCE maps and convert them to each volume's local frame.

    Local frame (as ``tools.loader``): x_local = drift_direction * (x_anode - x_global),
    y/z centered on the volume. For ``drift_direction == +1`` the x axis of the grid
    is reversed so x_local increases along the grid. The grid origin is taken from the
    map's own edge, so a map need not start at the anode.

    The E-field VECTOR is kept in the global axis orientation (only the grid is
    re-indexed): it is used only through |E| and |track . E| for recombination, and
    the track angles (theta, phi) are global. Channel 0 (delta t) is a scalar and
    channels 1-2 (delta y, delta z) are along unflipped axes, so none change sign.

    Returns a list (one per volume) of dicts with 'efield' and 'corr' (Nx, Ny, Nz, 3),
    'origin_cm' and 'spacing_cm' (3,) local, and 'drift_velocity_cm_us' (or None).
    """
    from tools.utils import load_sce_data

    vol_data_list = load_sce_data(h5_path)
    if len(vol_data_list) != len(volumes):
        raise ValueError(f'SCE map file {h5_path} has {len(vol_data_list)} volume groups, '
                         f'the detector has {len(volumes)} volumes: one map per volume is required')

    out = []
    for i, (vol_data, vol) in enumerate(zip(vol_data_list, volumes)):
        efield = np.array(vol_data['efield_map'], dtype=np.float32)       # (Nx, Ny, Nz, 3)
        corr = np.array(vol_data['drift_correction_map'], dtype=np.float32)
        origin = np.array(vol_data['origin_cm'], dtype=np.float64)
        spacing = np.array(vol_data['spacing_cm'], dtype=np.float64)
        if efield.shape != corr.shape or efield.ndim != 4 or efield.shape[-1] != 3:
            raise ValueError(f'SCE map volume_{i}: efield {efield.shape} and correction {corr.shape} '
                             f'must both be (Nx, Ny, Nz, 3)')
        if not np.all(spacing > 0):
            raise ValueError(f'SCE map volume_{i}: spacing_cm must be positive, got {spacing}')
        if not np.all(np.isfinite(efield)):
            raise ValueError(f'SCE map volume_{i}: E-field map has non-finite values')
        nx = efield.shape[0]
        dd = vol.drift_direction

        # Global x of the grid edge that becomes local index 0.
        if dd == 1:
            efield = efield[::-1].copy()
            corr = corr[::-1].copy()
            x_edge = origin[0] + (nx - 1) * spacing[0]
        else:
            x_edge = origin[0]
        origin_local = np.array([dd * (vol.x_anode_cm - x_edge),
                                 origin[1] - vol.yz_center_cm[0],
                                 origin[2] - vol.yz_center_cm[1]], dtype=np.float64)
        _warn_coverage(i, vol, origin_local, spacing, efield.shape)
        v_map = vol_data.get('drift_velocity_cm_us')
        try:
            check_delta_t_map(corr, spacing, v_map, x0_cm=origin_local[0])
        except ValueError as e:
            raise ValueError(f'SCE map volume_{i}: {e}') from None
        out.append(dict(efield=efield, corr=corr, origin_cm=origin_local, spacing_cm=spacing,
                        drift_velocity_cm_us=v_map))
    return out


def stack_sce_maps(local_maps, default_velocity_cm_us):
    """Stack ``load_sce_maps_local`` output into one ``SCEMaps`` (edge-padded to a common grid).

    A map without 'drift_velocity_cm_us' is taken to have been computed at
    ``default_velocity_cm_us``.
    """
    shape = tuple(int(max(m['efield'].shape[k] for m in local_maps)) for k in range(3))

    def _pad(a):
        pads = [(0, shape[k] - a.shape[k]) for k in range(3)] + [(0, 0)]
        return np.moveaxis(np.pad(a, pads, mode='edge'), -1, 0)          # (3, Nx, Ny, Nz)

    v = [m['drift_velocity_cm_us'] if m['drift_velocity_cm_us'] is not None else default_velocity_cm_us
         for m in local_maps]
    return SCEMaps(
        efield=jnp.asarray(np.stack([_pad(m['efield']) for m in local_maps]), dtype=jnp.float32),
        corr=jnp.asarray(np.stack([_pad(m['corr']) for m in local_maps]), dtype=jnp.float32),
        origin_cm=jnp.asarray(np.stack([m['origin_cm'] for m in local_maps]), dtype=jnp.float32),
        spacing_cm=jnp.asarray(np.stack([m['spacing_cm'] for m in local_maps]), dtype=jnp.float32),
        velocity_cm_us=jnp.asarray(np.array(v, dtype=np.float32)),
    )


def make_sce_fn(vol_sce, nominal_field_Vcm):
    """One volume's SCE closure ``(positions_cm, velocity_cm_us) -> SCEOutputs``.

    ``vol_sce`` is one volume's slice of ``SCEMaps`` (efield/corr (3, Nx, Ny, Nz),
    origin/spacing (3,), velocity scalar), as the simulator's volume scan hands it
    over, or None for the nominal closure (uniform field, no corrections).
    Positions are volume-local (cm).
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
        E = interpolate_map_3d(positions_cm, vol_sce.efield, vol_sce.origin_cm, vol_sce.spacing_cm)
        corr = interpolate_map_3d(positions_cm, vol_sce.corr, vol_sce.origin_cm, vol_sce.spacing_cm)
        # Channel 0 = delta t (actual minus nominal drift time) at the map's velocity.
        # The runtime velocity scales the electron mobility uniformly:
        # t = x / v + delta_t vm / v = (x + vm delta_t) / v.
        return SCEOutputs(
            efield_correction=E / nominal_field_Vcm,
            drift_time_corr_us=drift_time_correction(corr[:, 0], vol_sce.velocity_cm_us, velocity_cm_us),
            drift_yz_corr_cm=corr[:, 1:3])
    return _sce


def load_sce_per_volume(h5_path=_DEFAULT_SCE_PATH, volumes=None):
    """
    Load per-volume SCE maps and build JIT-compatible interpolation functions.

    With ``volumes``, maps are converted to volume-local coordinates
    (``load_sce_maps_local``) and the returned functions take local-frame
    positions; the E-field vector stays in the global axis orientation. Without
    ``volumes``, maps are returned in their original (global) coordinates.

    The simulator does not use this; it stacks the maps (``stack_sce_maps``) and
    passes them through the volume scan.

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
