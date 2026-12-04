"""Apparent position: where the readout puts a point, in the nominal drift frame.

A point (x, y, z) at Geant4 time t deposits charge that drifts to the anode and
is recorded at readout time t + T, where T is its drift time (with space charge,
the corrected one) and (y, z) are shifted by the transverse displacement. Read
back with the NOMINAL model -- uniform drift at the configured velocity, every
interaction at t = 0 -- that charge appears at

    x_app = x_anode - drift_direction * v * (t + T)
    y_app = y + dy,  z_app = z + dz

the frame the hits are in. Without space charge T = |x - x_anode| / v and
dy = dz = 0, so x_app = x - drift_direction * v * t.

This module is the reference for downstream code (pysupera endpoints, data
loaders): numpy only, no JAX, and everything it needs is in an output file's
``/config`` (:func:`read_geometry`). It reproduces the simulator exactly:
volume assignment as tools.loader (half-open ranges, first match), the volume-local
frame, trilinear map interpolation clamped to the grid as
tools.efield_distortions.interpolate_maps, delta t scaled by the map's velocity,
and the drift time clamped at 0 as tools.drift.apply_drift_corrections.

Units: positions in mm, times in us (as the step files).

To readout indices (local y/z = y_app/z_app minus the volume centre):
pixel ``(y_local - pixel_origin) / pitch - 0.5``, wire ``(y_local sin a + z_local cos a)
/ spacing + index_offset``, tick ``(t + T - plane_distance / v + pre_window) / time_step
- 0.5``.  Measured on f3_10k (SCE off, ~150k groups per readout): hit centroids minus
these are 0.004-0.015 (median) in wire/pixel index and -0.500 (wire) / -0.574 (pixel)
in tick, i.e. the -0.5 bin-centre term above, plus ~0.07 tick of pixel response timing.
"""

import numpy as np

#: Status codes of :func:`apparent_position` (int8).
OK = 0
OUTSIDE = 1        # in no volume: no readout position (NaN)
NOT_FINITE = 2     # position or time not finite (NaN)
OFF_MAP = 3        # outside the SCE map grid: the edge value is used, as in the simulator
CLAMPED = 4        # corrected drift time < 0, clamped to 0 as in the simulator

#: Channels of /config/sce/maps (the simulator's SCEMaps.maps, local frame).
SCE_CHANNELS = ('Ex_Vcm', 'Ey_Vcm', 'Ez_Vcm', 'delta_t_us', 'delta_y_cm', 'delta_z_cm')


def read_geometry(config):
    """What :func:`apparent_position` needs, from an output file's ``config`` group.

    Raises when the file says space charge was on but does not carry the maps
    it applied (files written before they were stored): the apparent position
    of such a file cannot be computed.
    """
    a = config.attrs
    ranges_mm = np.asarray(config['volume_ranges'][()], dtype=np.float64)    # (V, 3, 2)
    geom = dict(
        ranges_mm=ranges_mm,
        drift_direction=np.asarray(a['drift_direction'], dtype=np.int64).reshape(-1),
        velocity_cm_us=float(a['velocity_cm_us']),
        sce=None,
    )
    if len(geom['drift_direction']) != len(ranges_mm):
        raise ValueError(f"config: {len(ranges_mm)} volume ranges but "
                         f"{len(geom['drift_direction'])} drift directions")
    if bool(a.get('include_sce', False)):
        if 'sce' not in config:
            raise ValueError(
                "config: include_sce is True but there is no config/sce (the space-charge maps "
                "the simulator applied); the apparent position cannot be computed for this file")
        s = config['sce']
        geom['sce'] = dict(
            maps=np.asarray(s['maps'][()], dtype=np.float32),
            map_index=np.asarray(s['map_index'][()], dtype=np.int64),
            origin_cm=np.asarray(s['origin_cm'][()], dtype=np.float64),
            spacing_cm=np.asarray(s['spacing_cm'][()], dtype=np.float64),
            velocity_cm_us=np.asarray(s['velocity_cm_us'][()], dtype=np.float64),
        )
    return geom


def geometry_from_simulator(sim_config, sim_params):
    """The same dict as :func:`read_geometry`, from a simulator's config and params."""
    ranges_mm = np.array([v.ranges_cm for v in sim_config.volumes], dtype=np.float64) * 10.0
    geom = dict(ranges_mm=ranges_mm,
                drift_direction=np.array([v.drift_direction for v in sim_config.volumes], np.int64),
                velocity_cm_us=float(sim_params.velocity_cm_us), sce=None)
    m = getattr(sim_params, 'sce_models', None)
    if m is not None:
        geom['sce'] = dict(
            maps=np.asarray(m.maps, dtype=np.float32),
            map_index=np.asarray(m.volumes.map_index).astype(np.int64),
            origin_cm=np.asarray(m.volumes.origin_cm, dtype=np.float64),
            spacing_cm=np.asarray(m.volumes.spacing_cm, dtype=np.float64),
            velocity_cm_us=np.asarray(m.volumes.velocity_cm_us, dtype=np.float64))
    return geom


def volume_of(xyz_mm, ranges_mm):
    """Volume index of each point (-1 in none): half-open ranges, first match (tools.loader)."""
    xyz = np.asarray(xyz_mm, dtype=np.float64)
    out = np.full(len(xyz), -1, dtype=np.int64)
    # tools.loader compares in float32 cm; do the same so a point on a face lands identically
    c = (xyz / 10.0).astype(np.float32)
    r = (np.asarray(ranges_mm, dtype=np.float64) / 10.0).astype(np.float32)
    for v in range(len(r) - 1, -1, -1):          # reversed so the first match wins
        inside = np.all((c >= r[v, :, 0]) & (c < r[v, :, 1]), axis=1)
        out[inside] = v
    return out


def interpolate(maps, k, pos_cm, origin_cm, spacing_cm):
    """Trilinear value of map *k* at local positions, clamped to the grid
    (tools.efield_distortions.interpolate_maps). Returns (N, C)."""
    shape = np.array(maps.shape[1:4])
    hi = (shape - 1).astype(np.float64)
    c = np.clip((pos_cm - origin_cm) / spacing_cm, 0.0, hi)
    i0 = np.minimum(np.floor(c), np.maximum(hi - 1.0, 0.0))
    t = c - i0
    i0 = i0.astype(np.int64)
    i1 = np.minimum(i0 + 1, shape - 1)
    m = maps[k].astype(np.float64)
    out = 0.0
    for dx in (0, 1):
        ix, wx = (i1[:, 0], t[:, 0]) if dx else (i0[:, 0], 1.0 - t[:, 0])
        for dy in (0, 1):
            iy, wy = (i1[:, 1], t[:, 1]) if dy else (i0[:, 1], 1.0 - t[:, 1])
            for dz in (0, 1):
                iz, wz = (i1[:, 2], t[:, 2]) if dz else (i0[:, 2], 1.0 - t[:, 2])
                out = out + (wx * wy * wz)[:, None] * m[ix, iy, iz]
    return out


def apparent_position(xyz_mm, t_us, geom):
    """Apparent (nominal-frame) position of points.

    Parameters
    ----------
    xyz_mm : (N, 3) true positions, mm (global frame).
    t_us : (N,) Geant4 times, us.
    geom : dict from :func:`read_geometry` or :func:`geometry_from_simulator`.

    Returns
    -------
    xyz_app_mm : (N, 3) float64, NaN where there is none (status OUTSIDE / NOT_FINITE).
    volume : (N,) int8, -1 outside every volume.
    status : (N,) int8, one of OK, OUTSIDE, NOT_FINITE, OFF_MAP, CLAMPED.
    """
    xyz = np.asarray(xyz_mm, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(t_us, dtype=np.float64).reshape(-1)
    if len(t) != len(xyz):
        raise ValueError(f'{len(xyz)} positions but {len(t)} times')
    n = len(xyz)
    out = np.full((n, 3), np.nan)
    status = np.full(n, OK, dtype=np.int8)
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(t)
    vol = np.full(n, -1, dtype=np.int64)
    vol[finite] = volume_of(xyz[finite], geom['ranges_mm'])
    status[~finite] = NOT_FINITE
    status[finite & (vol < 0)] = OUTSIDE

    v_cm_us = geom['velocity_cm_us']
    sce = geom.get('sce')
    for k in np.unique(vol[vol >= 0]):
        sel = np.flatnonzero(vol == k)
        p = xyz[sel] / 10.0
        r = geom['ranges_mm'][k] / 10.0
        dd = int(geom['drift_direction'][k])
        x_anode = r[0, 1] if dd == 1 else r[0, 0]
        local = np.stack([dd * (x_anode - p[:, 0]),
                          p[:, 1] - 0.5 * (r[1, 0] + r[1, 1]),
                          p[:, 2] - 0.5 * (r[2, 0] + r[2, 1])], axis=1)
        drift_t = np.abs(local[:, 0]) / v_cm_us
        y, z = p[:, 1].copy(), p[:, 2].copy()
        if sce is not None:
            mk = int(sce['map_index'][k])
            o, s = sce['origin_cm'][k], sce['spacing_cm'][k]
            c = interpolate(sce['maps'], mk, local, o, s)
            dt = c[:, 3] * (sce['velocity_cm_us'][k] / v_cm_us)
            g = (local - o) / s
            off = np.any((g < 0) | (g > np.array(sce['maps'].shape[1:4]) - 1), axis=1)
            status[sel[off]] = OFF_MAP
            drift_t = drift_t + dt
            neg = drift_t < 0
            status[sel[neg]] = CLAMPED
            drift_t = np.maximum(drift_t, 0.0)
            y, z = y + c[:, 4], z + c[:, 5]
        x_app = x_anode - dd * v_cm_us * (t[sel] + drift_t)
        out[sel] = np.stack([x_app, y, z], axis=1) * 10.0
    return out, vol.astype(np.int8), status
