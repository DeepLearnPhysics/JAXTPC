"""
Production HDF5 load functions.

Reads simulation output from the three file types produced by
``run_batch.py`` (canonical names):
    sensor — sparse thresholded raw readout
    step   — 3D truth energy deposits (per-volume)
    hits   — per-particle charge attribution at sensor elements

Format 3 (run_batch on an edep-sim step file) writes step_deposit instead of
step: the steps are in the edep-sim step file, and step_deposit adds per volume
the step rows, charge, photons and groups. ``load_event_step`` reads both into
the same per-volume layout; ``load_event_hits`` reads either hits format.
"""

import os
import numpy as np
import h5py
from collections import namedtuple

from production.entries import entry_key, entry_keys  # noqa: F401 (re-exported)

# Register blosc/zstd/lz4 HDF5 filters so output written with run_batch
# --codec (default blosc-zstd) is transparently readable. No-op if absent.
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass


_PLANE_LABELS = {0: 'U', 1: 'V', 2: 'Y'}


# =============================================================================
# File paths
# =============================================================================

def get_file_paths(production_dir, dataset, file_index,
                   stems=('sensor', 'step', 'hits')):
    """Return (sensor_path, step_path, hits_path) for a given batch file.

    file_index is the batch number (0 -> ``_0000``) or the file suffix as a
    string (``--merge-output`` name, e.g. ``'jaxtpc_wire_j000000-000000'``).
    ``stems`` selects other kinds, e.g. ``('step_deposit',)`` (format 3).
    """
    suffix = file_index if isinstance(file_index, str) else f'{file_index:04d}'
    return tuple(
        os.path.join(production_dir, stem, f'{dataset}_{stem}_{suffix}.h5')
        for stem in stems
    )


# =============================================================================
# Config / metadata
# =============================================================================

# Minimal config objects that satisfy visualization functions
_VolGeomMin = namedtuple('_VolGeomMin', ['num_wires', 'n_planes'])
_ConfigMin = namedtuple('_ConfigMin', [
    'volumes', 'n_volumes', 'num_time_steps', 'time_step_us', 'electrons_per_adc',
    'plane_names'])


def load_config(sensor_path):
    """Load production metadata from a response file.

    Returns a dict with all config attributes plus 'num_wires_arr'.
    """
    with h5py.File(sensor_path, 'r') as f:
        cfg = f['config']
        meta = dict(cfg.attrs)
        meta['num_wires_arr'] = cfg['num_wires'][:]
    return meta


def build_viz_config(sensor_path):
    """Build a minimal config object for visualization functions.

    Only requires the response file — no YAML or generate_detector needed.
    """
    meta = load_config(sensor_path)
    readout_type = meta.get('readout_type', 'wire')
    nw = meta['num_wires_arr']
    n_vol = nw.shape[0]
    n_planes = nw.shape[1]
    volumes = tuple(
        _VolGeomMin(
            num_wires=tuple(int(nw[v, p]) for p in range(n_planes)),
            n_planes=int(np.sum(nw[v] > 0)),
        )
        for v in range(n_vol)
    )
    _PLANE_LABELS = ('U', 'V', 'Y')
    plane_names = tuple(
        ('Pixel',) if readout_type == 'pixel'
        else tuple(_PLANE_LABELS[:vol.n_planes])
        for vol in volumes)
    return _ConfigMin(
        volumes=volumes,
        n_volumes=n_vol,
        num_time_steps=int(meta['num_time_steps']),
        time_step_us=float(meta['time_step_us']),
        electrons_per_adc=float(meta.get('electrons_per_adc', np.nan)),
        plane_names=plane_names,
    )


# =============================================================================
# Response loading
# =============================================================================

def load_event_sensor(sensor_path, event_idx, as_sparse=False):
    """Load one event's response signals.

    Automatically detects wire (2D) vs pixel (3D) format, and
    uint16 (digitized) vs float32.

    Values are returned **as stored**, untransformed: digitized data is raw ADC
    (``uint16``, = pedestal + signal) and non-digitized data is float signal.
    When ``pedestals`` is returned (digitized), subtract it from the 1-D
    ``values`` for a signed display.

    Parameters
    ----------
    as_sparse : bool
        If True, return the on-disk sparse representation directly (active
        coordinates + values) without materializing a dense canvas — the right
        choice for visualization (``visualize_wire_signals(..., sparse=True)``
        scatters it). **Required** for pixel readout and for digitized wire
        data (a dense raw-ADC array is a pedestal footgun and a dense pixel grid
        is enormous); the dense path is only for non-digitized wire.

    Returns
    -------
    signals : dict
        as_sparse=False: {(vol, plane): (num_wires, num_time) float ndarray},
            non-digitized wire only. **Raises** for pixel or digitized data.
        as_sparse=True:
            Wire:  {(vol, plane): {'wire', 'time', 'values'}}  (values = raw ADC
                   if digitized, else float signal)
            Pixel: {(vol, plane): {'py', 'pz', 'time', 'values'}}
    event_attrs : dict
    pedestals : dict or None
        {(vol, plane): pedestal} when digitized (subtract from ``values`` for
        signal), else None.
    """
    with h5py.File(sensor_path, 'r') as f:
        cfg_grp = f['config']
        num_time_steps = int(cfg_grp.attrs['num_time_steps'])
        num_wires_arr = cfg_grp['num_wires'][:]
        n_vol = num_wires_arr.shape[0]
        n_planes = num_wires_arr.shape[1]

        evt = f[entry_key(event_idx)]
        event_attrs = dict(evt.attrs)

        dense_signals = {}
        pedestals = {}
        digitized = False

        for v in range(n_vol):
            vol_key = f'volume_{v}'
            if vol_key not in evt:
                continue

            # Discover plane labels from HDF5 groups
            vol_grp = evt[vol_key]
            for plabel in vol_grp:
                g = vol_grp[plabel]
                if not isinstance(g, h5py.Group):
                    continue

                # Detect pixel vs wire by presence of delta_py
                is_pixel = 'delta_py' in g

                if is_pixel:
                    # Pixel 3D format
                    if 'n_pixels' not in g.attrs:
                        continue
                    py_start = int(g.attrs['py_start'])
                    pz_start = int(g.attrs['pz_start'])
                    time_start = int(g.attrs['time_start'])

                    pys = py_start + np.cumsum(g['delta_py'][:]).astype(np.int32)
                    pzs = pz_start + np.cumsum(g['delta_pz'][:]).astype(np.int32)
                    times = time_start + np.cumsum(g['delta_time'][:]).astype(np.int32)

                    # Infer pixel grid size from volume_ranges if available
                    if 'volume_ranges' in cfg_grp:
                        vr = cfg_grp['volume_ranges'][v]  # (3, 2) in mm
                        # Assume pixel pitch from range / max pixel index
                        num_py = int(np.max(pys)) + 1 if len(pys) > 0 else 1
                        num_pz = int(np.max(pzs)) + 1 if len(pzs) > 0 else 1
                    else:
                        num_py = int(np.max(pys)) + 1 if len(pys) > 0 else 1
                        num_pz = int(np.max(pzs)) + 1 if len(pzs) > 0 else 1

                    values = g['values'][:].astype(np.float32)
                    valid = ((pys >= 0) & (pys < num_py) &
                             (pzs >= 0) & (pzs < num_pz) &
                             (times >= 0) & (times < num_time_steps))

                    # Find plane index from label
                    p = 0  # pixel volumes have plane_idx=0
                    # Pixel data is never densified: a dense
                    # (num_py, num_pz, num_time) array is enormous (e.g.
                    # 1000x1000x4321). Sparse only.
                    if not as_sparse:
                        raise ValueError(
                            "pixel sensor data cannot be densified — a dense "
                            "(num_py, num_pz, num_time) array is enormous. Call "
                            "load_event_sensor(..., as_sparse=True).")
                    dense_signals[(v, p)] = {
                        'py': pys[valid], 'pz': pzs[valid],
                        'time': times[valid], 'values': values[valid],
                    }

                else:
                    # Wire 2D format
                    if 'delta_wire' not in g:
                        continue
                    # Find plane index from label
                    p = {'U': 0, 'V': 1, 'Y': 2}.get(plabel, 0)
                    nw = int(num_wires_arr[v, p])
                    if nw == 0:
                        continue

                    wire_start = int(g.attrs['wire_start'])
                    time_start = int(g.attrs['time_start'])

                    wires = wire_start + np.cumsum(g['delta_wire'][:]).astype(np.int32)
                    times = time_start + np.cumsum(g['delta_time'][:]).astype(np.int32)
                    valid = ((wires >= 0) & (wires < nw) &
                             (times >= 0) & (times < num_time_steps))

                    raw_values = g['values'][:]
                    digitized_plane = raw_values.dtype == np.uint16
                    if digitized_plane:
                        # Stored as-is: raw ADC (pedestal + signal). The pedestal
                        # is returned separately; subtract it from the 1-D values
                        # for a signed display. Not transformed here.
                        digitized = True
                        pedestals[(v, p)] = int(g.attrs['pedestal'])

                    if as_sparse:
                        dense_signals[(v, p)] = {
                            'wire': wires[valid],
                            'time': times[valid],
                            'values': raw_values[valid],
                        }
                    elif digitized_plane:
                        # A dense raw-ADC array is a pedestal footgun: its 0
                        # background isn't the baseline, so a uniform
                        # `dense - pedestal` washes it to -pedestal. Refuse to
                        # build it; the data is sparse, so keep it sparse.
                        raise ValueError(
                            "digitized sensor data is sparse raw ADC; a dense "
                            "array would carry a pedestal-offset footgun. Call "
                            "load_event_sensor(..., as_sparse=True) and subtract "
                            "the pedestal from the 1-D values.")
                    else:
                        # Non-digitized: float signal, no pedestal -> safe to densify.
                        dense = np.zeros((nw, num_time_steps), dtype=np.float32)
                        dense[wires[valid], times[valid]] = raw_values[valid]
                        dense_signals[(v, p)] = dense

    return dense_signals, event_attrs, pedestals if digitized else None


# =============================================================================
# Segment loading
# =============================================================================

def load_event_step(step_path, event_idx, step_deposit_path=None):
    """Load one event's 3D truth deposits (per-volume).

    Per the design (see particle-imaging-models/docs/DATASET_DESIGN.md),
    step holds pure physics only. Group/instance fields live in hits,
    per-track labels in labl.

    Format 3: ``step_path`` is the edep-sim step file and ``step_deposit_path``
    the JAXTPC step_deposit file made from it; ``event_idx`` is the entry of
    step_deposit (its ``source_event_idx`` selects the step-file entry).

    Returns
    -------
    volumes : list of dict, one per volume. Each has:
        positions_mm (N, 3), de (N,), dx (N,), theta (N,), phi (N,),
        t0_us (N,), charge (N,), photons (N,), n_actual (int).
        Format 3 adds group (N,) (1-based, as in hits), track_id (N,)
        (mctruth particle row), in_window (N,) and step_index (N,) (step-file row).
    """
    if step_deposit_path is not None:
        return _load_event_step3(step_path, step_deposit_path, event_idx)
    with h5py.File(step_path, 'r') as f:
        evt = f[entry_key(event_idx)]
        n_volumes = int(evt.attrs.get('n_volumes', 2))

        volumes = []
        for v in range(n_volumes):
            vg_key = f'volume_{v}'
            if vg_key not in evt:
                volumes.append({'n_actual': 0})
                continue

            vg = evt[vg_key]
            n = int(vg.attrs['n_actual'])

            if n == 0:
                volumes.append({'n_actual': 0})
                continue

            pos_step = float(vg.attrs['pos_step_mm'])
            origin = np.array([vg.attrs['pos_origin_x'],
                               vg.attrs['pos_origin_y'],
                               vg.attrs['pos_origin_z']])
            positions_mm = vg['positions'][:].astype(np.float32) * pos_step + origin

            vol = {
                'positions_mm': positions_mm,
                'de': vg['de'][:].astype(np.float32),
                'dx': vg['dx'][:].astype(np.float32),
                'theta': vg['theta'][:].astype(np.float32),
                'phi': vg['phi'][:].astype(np.float32),
                't0_us': vg['t0_us'][:].astype(np.float32),
                'charge': vg['charge'][:].astype(np.float32),
                'photons': vg['photons'][:].astype(np.float32),
                'n_actual': n,
            }
            volumes.append(vol)

    return volumes


def _load_event_step3(step_path, step_deposit_path, event_idx):
    """load_event_step for format 3 (edep-sim step + step_deposit)."""
    with h5py.File(step_deposit_path, 'r') as f:
        entry = find_entry(f, event_idx)
        attrs = f[entry].attrs
        src = int(attrs.get('source_event_idx', event_idx))
        n_volumes = int(attrs['n_volumes'])
    depo = load_step_deposit(step_deposit_path, entry)
    step = load_step3(step_path, src)
    volumes = []
    for v in range(n_volumes):
        d = depo.get(v)
        if d is None or len(d['step_index']) == 0:
            volumes.append({'n_actual': 0})
            continue
        rows = d['step_index']
        volumes.append({
            'positions_mm': step['positions_mm'][rows],
            'de': step['de'][rows].astype(np.float32),
            'dx': step['dx'][rows].astype(np.float32),
            'theta': step['theta'][rows].astype(np.float32),
            'phi': step['phi'][rows].astype(np.float32),
            't0_us': (step['t'][rows] / np.float32(1000.0)).astype(np.float32),
            'charge': d['charge'].astype(np.float32),
            'photons': d['photons'].astype(np.float32),
            'group': d['group'],
            'track_id': step['track_id'][rows],
            'in_window': d['in_window'],
            'step_index': rows,
            'n_actual': len(rows),
        })
    return volumes


def group_to_track_from_step(volumes):
    """Format 3: per volume, the track_id of each group's first step, indexed
    by the 1-based group id (entry 0 unused, -1) — the group_to_track that
    format 2 hits files carry. ``volumes`` is ``load_event_step`` output."""
    out = []
    for vol in volumes:
        if vol.get('n_actual', 0) == 0:
            out.append(np.array([-1], dtype=np.int32))
            continue
        g = vol['group']
        first = np.r_[True, g[1:] != g[:-1]]
        out.append(np.r_[-1, vol['track_id'][first]].astype(np.int32))
    return out


# =============================================================================
# Correspondence loading
# =============================================================================

def _decode_plane_hits3(g, coords):
    """Format 3 plane (group_center_<c> + offset_<c>, integer charge times
    its scale_factor): flat per-coordinate arrays, group ids, charges, count."""
    sizes = g['group_sizes'][()].astype(np.int64)
    cols = [np.repeat(g[f'group_center_{c}'][()].astype(np.int32), sizes)
            + g[f'offset_{c}'][()].astype(np.int32) for c in coords]
    gid = np.repeat(g['group_ids'][()].astype(np.int32), sizes)
    ch = (g['charge'][()] * float(g['charge'].attrs['scale_factor'])).astype(np.float32)
    return cols, gid, ch, int(sizes.sum())


def _is_pixel_hits(g):
    return 'delta_py' in g or 'offset_py' in g

def _decode_plane_hits(g, num_time_steps):
    """Decode one plane's CSR correspondence into flat arrays."""
    if 'group_center_wire' in g:
        (w, t), gid, ch, n = _decode_plane_hits3(g, ('wire', 'time'))
        return w * num_time_steps + t, gid, ch, n
    grp_ids = g['group_ids'][:]
    grp_sizes = g['group_sizes'][:]
    center_wires = g['center_wires'][:]
    center_times = g['center_times'][:]
    peak_charges = g['peak_charges'][:]
    delta_wires = g['delta_wires'][:]
    delta_times = g['delta_times'][:]
    charges_u16 = g['charges_u16'][:]

    group_starts = np.cumsum(grp_sizes) - grp_sizes
    n_entries = int(grp_sizes.sum())

    pk_flat = np.empty(n_entries, dtype=np.int32)
    gid_flat = np.empty(n_entries, dtype=np.int32)
    ch_flat = np.empty(n_entries, dtype=np.float32)

    for i in range(len(grp_ids)):
        s = int(group_starts[i])
        sz = int(grp_sizes[i])
        w = int(center_wires[i]) + delta_wires[s:s + sz].astype(np.int32)
        t = int(center_times[i]) + delta_times[s:s + sz].astype(np.int32)
        ch = float(peak_charges[i]) * charges_u16[s:s + sz].astype(np.float32) / 65535.0

        pk_flat[s:s + sz] = w * num_time_steps + t
        gid_flat[s:s + sz] = grp_ids[i]
        ch_flat[s:s + sz] = ch

    return pk_flat, gid_flat, ch_flat, n_entries


def _decode_plane_hits_pixel(g):
    """Decode one pixel plane's CSR correspondence into flat arrays."""
    if 'group_center_py' in g:
        (py, pz, t), gid, ch, n = _decode_plane_hits3(g, ('py', 'pz', 'time'))
        return py, pz, t, gid, ch, n
    grp_ids = g['group_ids'][:]
    grp_sizes = g['group_sizes'][:]
    center_py = g['center_py'][:]
    center_pz = g['center_pz'][:]
    center_times = g['center_times'][:]
    peak_charges = g['peak_charges'][:]
    delta_py = g['delta_py'][:]
    delta_pz = g['delta_pz'][:]
    delta_times = g['delta_times'][:]
    # Support both signed (post-response) and unsigned (legacy diffusion) encoding
    if 'charges_i16' in g:
        charges_encoded = g['charges_i16'][:]
        scale = 32767.0
    else:
        charges_encoded = g['charges_u16'][:]
        scale = 65535.0

    group_starts = np.cumsum(grp_sizes) - grp_sizes
    n_entries = int(grp_sizes.sum())

    py_flat = np.empty(n_entries, dtype=np.int32)
    pz_flat = np.empty(n_entries, dtype=np.int32)
    t_flat = np.empty(n_entries, dtype=np.int32)
    gid_flat = np.empty(n_entries, dtype=np.int32)
    ch_flat = np.empty(n_entries, dtype=np.float32)

    for i in range(len(grp_ids)):
        s = int(group_starts[i])
        sz = int(grp_sizes[i])
        py = int(center_py[i]) + delta_py[s:s + sz].astype(np.int32)
        pz = int(center_pz[i]) + delta_pz[s:s + sz].astype(np.int32)
        t = int(center_times[i]) + delta_times[s:s + sz].astype(np.int32)
        ch = float(peak_charges[i]) * charges_encoded[s:s + sz].astype(np.float32) / scale

        py_flat[s:s + sz] = py
        pz_flat[s:s + sz] = pz
        t_flat[s:s + sz] = t
        gid_flat[s:s + sz] = grp_ids[i]
        ch_flat[s:s + sz] = ch

    return py_flat, pz_flat, t_flat, gid_flat, ch_flat, n_entries


def load_event_hits(hits_path, event_idx, num_time_steps=None,
                    n_volumes=None, max_planes=3, group_to_track=None):
    """Load correspondence and derive track labels + diffused charge.

    Parameters
    ----------
    hits_path : str
    event_idx : int
        Entry index within the file (entry_NNNNNN).
    num_time_steps : int, optional
        If ``None``, read from hits ``/config`` attrs.
    n_volumes : int, optional
        If ``None``, read from hits ``/config`` attrs.
    max_planes : int
    group_to_track : list of arrays, optional
        Per volume, track id of each group. Format 3 hits do not carry it:
        pass ``group_to_track_from_step(load_event_step(...))``.

    Returns
    -------
    track_hits : dict
        {(vol, plane): result from label_from_groups}
    truth_dense : dict
        {(vol, plane): (num_wires, num_time) ndarray}
    group_to_track : list of arrays, one per volume
    deposit_to_group : list of arrays, one per volume (per-deposit group id;
        row-aligned with step deposits in the same volume; None where missing,
        and always None in format 3: the groups are load_event_step's 'group')
    qs_fractions : list of arrays, one per volume (per-deposit fraction of
        its group's recombined charge; None where missing)
    """
    from tools.track_hits import label_from_groups

    track_hits = {}
    truth_dense = {}

    with h5py.File(hits_path, 'r') as f:
        if num_time_steps is None:
            num_time_steps = int(f['config'].attrs['num_time_steps'])
        if n_volumes is None:
            n_volumes = int(f['config'].attrs['n_volumes'])
        evt = f[entry_key(event_idx)]
        nw_arr = f['config']['num_wires'][:]

        g2t_per_vol = []
        d2g_per_vol = []
        qs_per_vol = []
        for v in range(n_volumes):
            vol_key = f'volume_{v}'
            if vol_key in evt:
                vol_grp = evt[vol_key]
                g2t_per_vol.append(vol_grp['group_to_track'][:]
                                   if 'group_to_track' in vol_grp
                                   else np.array([0], dtype=np.int32))
                d2g_per_vol.append(vol_grp['deposit_to_group'][:]
                                   if 'deposit_to_group' in vol_grp else None)
                qs_per_vol.append(vol_grp['qs_fractions'][:].astype(np.float32)
                                  if 'qs_fractions' in vol_grp else None)
            else:
                g2t_per_vol.append(np.array([0], dtype=np.int32))
                d2g_per_vol.append(None)
                qs_per_vol.append(None)
        if group_to_track is not None:
            g2t_per_vol = [np.asarray(g) for g in group_to_track]
        elif f['config'].attrs.get('format_version', 2) >= 3:
            raise ValueError('format 3 hits have no group_to_track: pass '
                             'group_to_track=group_to_track_from_step(load_event_step(...))')

        for v in range(n_volumes):
            vol_key = f'volume_{v}'
            if vol_key not in evt:
                continue

            vol_grp = evt[vol_key]
            for plabel in vol_grp:
                g = vol_grp[plabel]
                if not isinstance(g, h5py.Group) or 'group_ids' not in g:
                    continue

                is_pixel = _is_pixel_hits(g)
                p = {'U': 0, 'V': 1, 'Y': 2, 'Pixel': 0}.get(plabel, 0)

                if is_pixel:
                    py, pz, t, gid, ch, n_entries = _decode_plane_hits_pixel(g)

                    truth_dense[(v, p)] = {
                        'pixel_y': py, 'pixel_z': pz,
                        'time': t, 'values': ch,
                    }

                    num_pz = int(np.max(pz)) + 1 if len(pz) > 0 else 1
                    def decode_pixel(sk, _npz=num_pz):
                        return np.column_stack([sk // _npz, sk % _npz])

                    sk = py * num_pz + pz
                    result = label_from_groups(
                        sk, t, gid, ch, n_entries,
                        g2t_per_vol[v], decode_spatial_fn=decode_pixel)
                    track_hits[(v, p)] = result

                else:
                    nw = int(nw_arr[v, p])
                    if nw == 0:
                        continue

                    pk, gid, ch, n_entries = _decode_plane_hits(g, num_time_steps)

                    dense = np.zeros((nw, num_time_steps), dtype=np.float32)
                    all_w = pk // num_time_steps
                    all_t = pk % num_time_steps
                    valid = (all_w >= 0) & (all_w < nw) & (all_t >= 0) & (all_t < num_time_steps)
                    np.add.at(dense, (all_w[valid], all_t[valid]), ch[valid])
                    truth_dense[(v, p)] = dense

                    result = label_from_groups(
                        all_w[valid], all_t[valid], gid[valid], ch[valid],
                        np.sum(valid),
                        g2t_per_vol[v])
                    track_hits[(v, p)] = result

    return track_hits, truth_dense, g2t_per_vol, d2g_per_vol, qs_per_vol


# =============================================================================
# Segment <-> pixel correspondence
# =============================================================================

def load_correspondence(hits_path, event_idx, v, num_time_steps=None):
    """Per-volume deposit<->pixel correspondence tables from hits.

    Unlike ``load_event_hits`` (which sums per-pixel charge and erases
    group identity), this returns each plane's raw group-keyed entries
    so forward/backward correspondence is a direct lookup.

    Parameters
    ----------
    hits_path : str
    event_idx : int
        Entry index within the file (entry_NNNNNN).
    v : int
        Volume index.
    num_time_steps : int, optional
        If ``None``, read from the file's ``/config`` attrs.

    Returns
    -------
    dict with keys:
        'd2g'    (N_dep,) int32    — deposit_to_group (row-aligned with step[v])
        'qs'     (N_dep,) float32  — qs_fractions
        'g2t'    (n_groups,) int32 — group_to_track (optional label)
        'planes' {label: {'wire', 'time', 'charge', 'gid'}} — per-plane flat
                 arrays; wire/pixel-y + pixel-z for pixel readouts.
    """
    with h5py.File(hits_path, 'r') as f:
        if num_time_steps is None:
            num_time_steps = int(f['config'].attrs['num_time_steps'])
        evt = f[entry_key(event_idx)]
        vg_key = f'volume_{v}'
        if vg_key not in evt:
            return None
        vg = evt[vg_key]
        d2g = vg['deposit_to_group'][:]
        qs  = vg['qs_fractions'][:].astype(np.float32)
        g2t = vg['group_to_track'][:]

        planes = {}
        for plabel in vg:
            g = vg[plabel]
            if not isinstance(g, h5py.Group) or 'group_ids' not in g:
                continue
            if _is_pixel_hits(g):
                py, pz, t, gid, ch, _ = _decode_plane_hits_pixel(g)
                planes[plabel] = dict(pixel_y=py, pixel_z=pz,
                                      time=t, charge=ch, gid=gid)
            else:
                pk, gid, ch, _ = _decode_plane_hits(g, num_time_steps)
                planes[plabel] = dict(wire=pk // num_time_steps,
                                      time=pk % num_time_steps,
                                      charge=ch, gid=gid)

    return {'d2g': d2g, 'qs': qs, 'g2t': g2t, 'planes': planes}


def deposit_charge_per_plane(corr, plane_label):
    """Total electrons from each deposit landing on pixels of one plane.

    Parameters
    ----------
    corr : dict
        Output of :func:`load_correspondence`.
    plane_label : str
        'U', 'V', 'Y', or 'Pixel'.

    Returns
    -------
    (N_dep,) float32. Entries are zero for deposits whose group fell
    below the hits write threshold on this plane (no pixel entries).
    """
    d = corr['planes'][plane_label]
    grp_tot = np.bincount(d['gid'], weights=d['charge'],
                          minlength=corr['g2t'].size).astype(np.float32)
    return corr['qs'] * grp_tot[corr['d2g']]


# =============================================================================
# Format 3 (step / step_deposit / hits; see docs/production/data-formats.md)
# =============================================================================

def load_step3(step_path, event_idx):
    """Steps of one event (positions_mm float32, t, de, dx, theta, phi, p, track_id)."""
    from tools.loader import StepFile
    with StepFile(step_path) as sf:
        return sf.read(event_idx)


def load_step_deposit(path, entry):
    """step_deposit of one entry: {volume: {step_index, charge, photons, group,
    in_window}}, rows in step-file order; group is 1-based as in hits."""
    out = {}
    with h5py.File(path, 'r') as f:
        e = f[entry]
        for vk in e:
            g = e[vk]
            runs = g['group_runs'][()].astype(np.int64)
            out[int(vk.split('_')[1])] = {
                'step_index': np.cumsum(g['step_index'][()].astype(np.int64)),
                'charge': g['charge'][()], 'photons': g['photons'][()],
                'group': np.repeat(np.arange(1, len(runs) + 1, dtype=np.int32), runs),
                'in_window': g['in_window'][()]}
    return out


def load_hits3(hits_path, entry):
    """Hits of one entry: {(volume, plane name): {coordinates..., group, charge}}."""
    out = {}
    with h5py.File(hits_path, 'r') as f:
        e = f[entry]
        for vk in e:
            for plane in e[vk]:
                g = e[vk][plane]
                sizes = g['group_sizes'][()].astype(np.int64)
                d = {'group': np.repeat(g['group_ids'][()], sizes),
                     'charge': g['charge'][()] * float(g['charge'].attrs['scale_factor'])}
                for k in g:
                    if k.startswith('group_center_'):
                        c = k[len('group_center_'):]
                        d[c] = (np.repeat(g[k][()].astype(np.int32), sizes)
                                + g[f'offset_{c}'][()])
                out[(int(vk.split('_')[1]), plane)] = d
    return out


def charge_and_photons(step, config_attrs):
    """Electrons and photons per step from step columns and the recombination settings
    in a format 3 config group (uniform field along x; not valid with SCE)."""
    from types import SimpleNamespace
    from tools.recombination import XI_FN, compute_quanta
    if config_attrs['include_sce']:
        raise NotImplementedError('needs the field map of the simulation')
    pars = SimpleNamespace(**{k[len('recomb_'):]: config_attrs[k] for k in config_attrs
                              if k.startswith('recomb_')})
    model = config_attrs['recombination_model']
    model = model.decode() if isinstance(model, bytes) else model
    c = np.abs(np.sin(step['theta'].astype(np.float32)) * np.cos(step['phi'].astype(np.float32)))
    q, l = compute_quanta(step['de'], step['dx'].astype(np.float32) / 10.0,
                          np.arccos(np.clip(c, 0.0, 1.0)), pars.field_strength_Vcm, pars,
                          XI_FN[model])
    return np.asarray(q), np.asarray(l)
