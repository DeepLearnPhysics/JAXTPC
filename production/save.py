"""
Production HDF5 save functions.

Writes simulation output to three file types (canonical names; see
docs/DATASET_DESIGN.md in particle-imaging-models):
    sensor — sparse thresholded wire/pixel readout (delta-encoded)
    step   — 3D truth deposits (uint16 positions + float16 physics)
    hits   — per-particle charge attribution at sensor elements (CSR + delta)

All datasets are compressed with the codec set by ``set_codec`` (default
blosc-zstd; see ``codec_kwargs``). Readers must ``import hdf5plugin`` for
non-gzip codecs.
"""

import os

import h5py
import numpy as np


# ---------------------------------------------------------------------------
# Compression codec (parameterized). Default is blosc-zstd (level 4 + byte
# shuffle): smaller files than gzip AND faster on both read and write — the
# loader profiler found gzip is the slowest codec and Pareto-dominated
# (blosc:zstd+shuffle ~2.3x faster read, blosc:lz4hc ~4x at gzip's size).
# Requires hdf5plugin for the default; a missing backend raises (no silent
# downgrade to gzip). Switch via set_codec() / run_batch --codec. Readers of
# blosc/zstd/lz4 output must `import hdf5plugin`.
# ---------------------------------------------------------------------------
def codec_kwargs(name):
    """Map a codec name to h5py create_dataset compression kwargs."""
    if name in (None, 'gzip'):
        return dict(compression='gzip', compression_opts=4)
    if name == 'gzip-1':
        return dict(compression='gzip', compression_opts=1)
    if name == 'lzf':
        return dict(compression='lzf')
    if name in ('lz4', 'zstd', 'blosc-lz4', 'blosc-lz4hc', 'blosc-zstd'):
        import hdf5plugin
        SHUF = hdf5plugin.Blosc.SHUFFLE
        if name == 'lz4':
            return dict(**hdf5plugin.LZ4())
        if name == 'zstd':
            return dict(**hdf5plugin.Zstd(clevel=3))
        if name == 'blosc-lz4':
            return dict(**hdf5plugin.Blosc(cname='lz4', clevel=5, shuffle=SHUF))
        if name == 'blosc-lz4hc':
            # gzip's ratio at ~4x faster reads (slower to write); read-heavy.
            return dict(**hdf5plugin.Blosc(cname='lz4hc', clevel=5, shuffle=SHUF))
        # blosc-zstd: smaller than gzip AND faster on read + write. Default.
        return dict(**hdf5plugin.Blosc(cname='zstd', clevel=4, shuffle=SHUF))
    raise ValueError(f'unknown codec {name!r}')


# Module-global compression kwargs applied by every dataset write below.
# Default is blosc-zstd (level 4 + byte shuffle): smaller files than gzip and
# faster on both read and write (gzip is Pareto-dominated). See run_batch
# --codec for alternatives (blosc-lz4hc = fastest read at gzip's size).
# Requires hdf5plugin; a missing backend raises ImportError here rather than
# silently downgrading to gzip.
_COMPRESSION = codec_kwargs('blosc-zstd')


def set_codec(name):
    """Set the compression codec used by all save_event_* writers.

    Raises ImportError if the codec's backend (hdf5plugin) is unavailable, or
    ValueError for an unknown codec name. We deliberately do NOT fall back to
    gzip — a missing backend or a typo should surface loudly rather than
    silently change the output format.
    """
    global _COMPRESSION
    _COMPRESSION = codec_kwargs(name)


def _put(g, name, data):
    data = np.asarray(data)
    return g.create_dataset(name, data=data, **_filters(data))


def _filters(data):
    """Dataset keywords: compressed as one chunk (an event is read whole; h5py's
    default guess makes hundreds of small chunks)."""
    return dict(chunks=data.shape, **_COMPRESSION) if data.size else {}


_PLANE_LABELS = {0: 'U', 1: 'V', 2: 'Y'}


def _plane_label(plane_idx, vol_idx=None, cfg=None):
    """Plane index → short label. Uses config if available."""
    if cfg is not None and vol_idx is not None:
        return cfg.plane_names[vol_idx][plane_idx]
    return _PLANE_LABELS.get(plane_idx, str(plane_idx))


# =============================================================================
# File-level config writers (once per file)
# =============================================================================

def _write_provenance(g, provenance):
    """Write provenance attributes to a config group.

    Parameters
    ----------
    provenance : dict or None
        Keys: production_version (str), run_id (int, edep-sim run),
        batch_timestamp (int, unix time of this sim job),
        git_info (dict with git_repo, git_commit, git_dirty).
    """
    if provenance is None:
        return
    for key in ('production_version', 'run_id', 'batch_timestamp'):
        val = provenance.get(key)
        if val is not None:
            g.attrs[key] = val
    git_info = provenance.get('git_info')
    if git_info:
        for key, val in git_info.items():
            g.attrs[key] = val


def _write_sources(g, source_file):
    """Format version and input file(s) of a config group.

    *source_file* is one path or a list of paths (a file merging several
    inputs).  ``source_files`` is always written; the single-input
    ``source_file`` attribute only when there is one input.
    """
    from production.entries import FORMAT_VERSION
    srcs = ([source_file] if isinstance(source_file, (str, bytes, os.PathLike))
            else list(source_file))
    srcs = [os.fspath(s) if not isinstance(s, bytes) else s.decode() for s in srcs]
    g.attrs['format_version'] = FORMAT_VERSION
    g.create_dataset('source_files', data=np.array(srcs, dtype=h5py.string_dtype()))
    g.attrs['n_sources'] = len(srcs)
    if len(srcs) == 1:
        g.attrs['source_file'] = srcs[0]


def _write_entry_attrs(evt, source_event_idx, event_id, attrs):
    """Identity attributes of one entry (see production/entries.py)."""
    evt.attrs['source_event_idx'] = source_event_idx
    if event_id is not None:
        evt.attrs['event_id'] = event_id
    for k, v in (attrs or {}).items():
        if v is not None:
            evt.attrs[k] = v


def write_config_sensor(f, cfg, params, recomb_model, dataset_name, file_index,
                        source_file, n_events, global_offset, threshold_adc,
                        digitization_config=None, provenance=None):
    """Write config group for sensor (raw readout) file."""
    if 'config' in f:
        return
    g = f.create_group('config')
    _write_provenance(g, provenance)
    g.attrs['dataset_name'] = dataset_name
    g.attrs['file_index'] = file_index
    _write_sources(g, source_file)
    g.attrs['n_events'] = n_events
    g.attrs['global_event_offset'] = global_offset
    g.attrs['num_time_steps'] = cfg.num_time_steps
    g.attrs['time_step_us'] = cfg.time_step_us
    g.attrs['pre_window_us'] = cfg.pre_window_us
    g.attrs['post_window_us'] = cfg.post_window_us
    g.attrs['electrons_per_adc'] = cfg.electrons_per_adc
    g.attrs['velocity_cm_us'] = float(params.velocity_cm_us)
    g.attrs['lifetime_us'] = float(params.lifetime_us)
    g.attrs['recombination_model'] = recomb_model
    g.attrs['include_intrinsic_noise'] = cfg.include_intrinsic_noise
    g.attrs['include_coherent_noise'] = cfg.include_coherent_noise
    g.attrs['include_electronics'] = cfg.include_electronics
    g.attrs['include_digitize'] = cfg.include_digitize
    g.attrs['threshold_adc'] = threshold_adc
    g.attrs['n_volumes'] = cfg.n_volumes
    g.attrs['readout_type'] = cfg.volumes[0].readout_type
    # Store num_wires per (volume, plane)
    max_planes = max(v.n_planes for v in cfg.volumes)
    num_wires = np.zeros((cfg.n_volumes, max_planes), dtype=np.int32)
    for v in range(cfg.n_volumes):
        for p in range(cfg.volumes[v].n_planes):
            num_wires[v, p] = cfg.volumes[v].num_wires[p]
    g.create_dataset('num_wires', data=num_wires)
    # Store volume ranges in mm: (n_volumes, 3, 2) — [vol][axis][min/max]
    vol_ranges = np.zeros((cfg.n_volumes, 3, 2), dtype=np.float32)
    for v in range(cfg.n_volumes):
        for ax in range(3):
            vol_ranges[v, ax, 0] = cfg.volumes[v].ranges_cm[ax][0] * 10  # cm→mm
            vol_ranges[v, ax, 1] = cfg.volumes[v].ranges_cm[ax][1] * 10
    g.create_dataset('volume_ranges', data=vol_ranges)
    # Store per-plane pedestals for uint16 decoding when digitized
    if digitization_config is not None:
        pedestals = np.zeros((cfg.n_volumes, max_planes), dtype=np.int32)
        for v in range(cfg.n_volumes):
            for p in range(cfg.volumes[v].n_planes):
                ptype = cfg.plane_names[v][p]
                if ptype == 'Y':
                    pedestals[v, p] = digitization_config.pedestal_collection
                else:
                    pedestals[v, p] = digitization_config.pedestal_induction
        g.create_dataset('pedestals', data=pedestals)
        g.attrs['n_bits'] = digitization_config.n_bits


def input_file_record(paths):
    """{name: {'path', 'sha256'}} of the simulator's input files."""
    import hashlib
    out = {}
    for name, p in paths.items():
        h = hashlib.sha256()
        with open(p, 'rb') as fb:
            for block in iter(lambda: fb.read(1 << 20), b''):
                h.update(block)
        out[name] = {'path': os.path.abspath(p), 'sha256': h.hexdigest()}
    return out


def write_input_files(f, record):
    """config/input_files/<name> with attributes path and sha256."""
    g = f.require_group('config').require_group('input_files')
    for name, d in record.items():
        if name not in g:
            g.create_group(name).attrs.update(d)


def write_config_step(f, cfg, dataset_name, file_index, source_file,
                      n_events, global_offset, group_size, gap_threshold_mm,
                      provenance=None):
    """Write config group for step file."""
    if 'config' in f:
        return
    g = f.create_group('config')
    _write_provenance(g, provenance)
    g.attrs['dataset_name'] = dataset_name
    g.attrs['file_index'] = file_index
    _write_sources(g, source_file)
    g.attrs['n_events'] = n_events
    g.attrs['global_event_offset'] = global_offset
    g.attrs['group_size'] = group_size
    g.attrs['gap_threshold_mm'] = gap_threshold_mm
    g.attrs['n_volumes'] = cfg.n_volumes
    g.attrs['readout_type'] = cfg.volumes[0].readout_type
    max_planes = max(v.n_planes for v in cfg.volumes)
    num_wires = np.zeros((cfg.n_volumes, max_planes), dtype=np.int32)
    for v in range(cfg.n_volumes):
        for p in range(cfg.volumes[v].n_planes):
            num_wires[v, p] = cfg.volumes[v].num_wires[p]
    g.create_dataset('num_wires', data=num_wires)
    vol_ranges = np.zeros((cfg.n_volumes, 3, 2), dtype=np.float32)
    for v in range(cfg.n_volumes):
        for ax in range(3):
            vol_ranges[v, ax, 0] = cfg.volumes[v].ranges_cm[ax][0] * 10
            vol_ranges[v, ax, 1] = cfg.volumes[v].ranges_cm[ax][1] * 10
    g.create_dataset('volume_ranges', data=vol_ranges)


def write_config_hits(f, cfg, dataset_name, file_index, source_file,
                      n_events, global_offset, group_size, gap_threshold_mm,
                      provenance=None):
    """Write config group for hits (per-particle pre-response) file."""
    if 'config' in f:
        return
    g = f.create_group('config')
    _write_provenance(g, provenance)
    g.attrs['dataset_name'] = dataset_name
    g.attrs['file_index'] = file_index
    _write_sources(g, source_file)
    g.attrs['n_events'] = n_events
    g.attrs['global_event_offset'] = global_offset
    g.attrs['group_size'] = group_size
    g.attrs['gap_threshold_mm'] = gap_threshold_mm
    g.attrs['num_time_steps'] = cfg.num_time_steps
    g.attrs['pre_window_us'] = cfg.pre_window_us
    g.attrs['post_window_us'] = cfg.post_window_us
    g.attrs['n_volumes'] = cfg.n_volumes
    g.attrs['readout_type'] = cfg.volumes[0].readout_type
    max_planes = max(v.n_planes for v in cfg.volumes)
    num_wires = np.zeros((cfg.n_volumes, max_planes), dtype=np.int32)
    for v in range(cfg.n_volumes):
        for p in range(cfg.volumes[v].n_planes):
            num_wires[v, p] = cfg.volumes[v].num_wires[p]
    g.create_dataset('num_wires', data=num_wires)
    vol_ranges = np.zeros((cfg.n_volumes, 3, 2), dtype=np.float32)
    for v in range(cfg.n_volumes):
        for ax in range(3):
            vol_ranges[v, ax, 0] = cfg.volumes[v].ranges_cm[ax][0] * 10
            vol_ranges[v, ax, 1] = cfg.volumes[v].ranges_cm[ax][1] * 10
    g.create_dataset('volume_ranges', data=vol_ranges)


# =============================================================================
# Per-event save functions
# =============================================================================

def _save_wire_plane(g, arr, threshold_adc, digitized, pedestals, vol_idx, plane_idx):
    """Save one wire plane's signal as delta-encoded sparse."""
    mask = np.abs(arr) >= threshold_adc
    wire_idx, time_idx = np.where(mask)
    values = arr[mask]

    if len(wire_idx) == 0:
        return

    order = np.lexsort((time_idx, wire_idx))
    wire_s = wire_idx[order].astype(np.int32)
    time_s = time_idx[order].astype(np.int32)
    values_s = values[order]

    _put(g, 'delta_wire', np.diff(wire_s, prepend=wire_s[0]).astype(np.int16))
    _put(g, 'delta_time', np.diff(time_s, prepend=time_s[0]).astype(np.int16))

    if digitized and pedestals is not None:
        ped = int(pedestals[vol_idx, plane_idx])
        values_unsigned = np.round(values_s + ped).clip(0, 65535).astype(np.uint16)
        _put(g, 'values', values_unsigned)
        g.attrs['pedestal'] = ped
    else:
        _put(g, 'values', values_s.astype(np.float32))

    g.attrs['wire_start'] = int(wire_s[0])
    g.attrs['time_start'] = int(time_s[0])
    g.attrs['n_pixels'] = len(wire_s)


def _save_wire_plane_sparse(g, sparse_dict, digitized, pedestals, vol_idx, plane_idx):
    """Save one wire plane from pre-computed sparse dict {'wire', 'time', 'values'}."""
    wire_s = np.asarray(sparse_dict['wire'], dtype=np.int32)
    time_s = np.asarray(sparse_dict['time'], dtype=np.int32)
    values_s = np.asarray(sparse_dict['values'], dtype=np.float32)

    if len(wire_s) == 0:
        return

    order = np.lexsort((time_s, wire_s))
    wire_s = wire_s[order]
    time_s = time_s[order]
    values_s = values_s[order]

    _put(g, 'delta_wire', np.diff(wire_s, prepend=wire_s[0]).astype(np.int16))
    _put(g, 'delta_time', np.diff(time_s, prepend=time_s[0]).astype(np.int16))

    if digitized and pedestals is not None:
        ped = int(pedestals[vol_idx, plane_idx])
        values_unsigned = np.round(values_s + ped).clip(0, 65535).astype(np.uint16)
        _put(g, 'values', values_unsigned)
        g.attrs['pedestal'] = ped
    else:
        _put(g, 'values', values_s)

    g.attrs['wire_start'] = int(wire_s[0])
    g.attrs['time_start'] = int(time_s[0])
    g.attrs['n_pixels'] = len(wire_s)


def _save_pixel_plane(g, sparse_dict, as_int=False):
    """Save one pixel plane's sparse signal as delta-encoded arrays.

    Parameters
    ----------
    g : h5py.Group
        HDF5 group for this plane.
    sparse_dict : dict
        {'pixel_y': int32, 'pixel_z': int32, 'time': int32, 'values': float32}
        from to_sparse output.
    """
    py_idx = sparse_dict['pixel_y']
    pz_idx = sparse_dict['pixel_z']
    time_idx = sparse_dict['time']
    values = sparse_dict['values']

    if len(py_idx) == 0:
        return

    order = np.lexsort((time_idx, pz_idx, py_idx))
    py_s = py_idx[order].astype(np.int32)
    pz_s = pz_idx[order].astype(np.int32)
    time_s = time_idx[order].astype(np.int32)
    values_s = values[order]

    _put(g, 'delta_py', np.diff(py_s, prepend=py_s[0]).astype(np.int16))
    _put(g, 'delta_pz', np.diff(pz_s, prepend=pz_s[0]).astype(np.int16))
    _put(g, 'delta_time', np.diff(time_s, prepend=time_s[0]).astype(np.int16))
    if as_int:
        values_s = np.round(values_s).astype(np.int32)
    else:
        values_s = values_s.astype(np.float32)
    _put(g, 'values', values_s)

    g.attrs['py_start'] = int(py_s[0])
    g.attrs['pz_start'] = int(pz_s[0])
    g.attrs['time_start'] = int(time_s[0])
    g.attrs['n_pixels'] = len(py_s)


def _offsets(values, centers):
    """Entry minus group center in the smallest signed type that holds it."""
    d = values.astype(np.int32) - centers.astype(np.int32)
    lim = int(np.abs(d).max()) if len(d) else 0
    return d.astype(np.int8 if lim <= 127 else np.int16)


def select_hits3(raw, vol, num_time, threshold_adc, hits_threshold):
    """One plane's hits entries to store (format 3): (gids, coords, charges).

    wire: ``|q| > hits_threshold``. pixel: a cell's entries sum to its sensor
    value, so an entry is kept iff its cell's ``|sum| >= threshold_adc`` and
    ``|q| > hits_threshold`` or it is the cell's largest-``|q|`` entry (ties: the
    first, which is the lowest group id since the simulator emits a cell's
    entries in ascending group id); see docs/production/data-formats.md.
    ``raw`` is the simulator's ``(sk, tk, gid, ch, count, rowsums)`` for the
    plane, ``vol`` its volume geometry. coords are wire/time or py/pz/time.
    """
    sk, tk, gid, ch, count, _ = raw
    n = int(count)
    s, t, g, q = (np.asarray(x[:n]) for x in (sk, tk, gid, ch))
    mag = np.abs(q)
    if vol.readout_type == 'wire':
        keep = mag > hits_threshold
        coords = {'wire': s, 'time': t}
    else:
        num_pz = vol.pixel_shape[1]
        coords = {'py': s // num_pz, 'pz': s % num_pz, 'time': t}
        keep = np.zeros(n, dtype=bool)
        if n:
            cell = s.astype(np.int64) * num_time + t
            order = np.argsort(cell, kind='stable')
            cell, m = cell[order], mag[order]
            new = np.ones(n, dtype=bool)
            new[1:] = cell[1:] != cell[:-1]
            start = np.flatnonzero(new)
            label = np.cumsum(new) - 1
            on = np.abs(np.add.reduceat(q[order], start)) >= threshold_adc
            at_peak = np.flatnonzero(m == np.maximum.reduceat(m, start)[label])
            largest = at_peak[np.searchsorted(at_peak, start)]
            kept = on[label] & (m > hits_threshold)
            kept[largest[on]] = True
            keep[order] = kept
    return g[keep], {k: v[keep] for k, v in coords.items()}, q[keep]


def encode_hits(gids, coords, charges, unit):
    """One plane's hits entries, sorted by group (format 3).

    coords: {name: index array} e.g. wire/time or py/pz/time. Charges are stored
    as signed integers in units of ``unit`` (the dataset's ``scale_factor``). Each
    group has a reference cell (its largest entry); the entries are offsets from it.
    """
    if not unit > 0:
        raise ValueError('hits need a charge unit > 0')
    order = np.argsort(gids, kind='stable')
    gids, charges = gids[order], charges[order]
    coords = {k: v[order] for k, v in coords.items()}
    ids, start, count = np.unique(gids, return_index=True, return_counts=True)
    label = np.repeat(np.arange(len(ids)), count)
    out = {'group_ids': ids.astype(np.int32), 'group_sizes': _group_sizes(count)}
    if len(ids):
        mag = np.abs(charges)
        peak = np.maximum.reduceat(mag, start)
        where = np.flatnonzero(mag == peak[label])
        ref = where[np.searchsorted(where, start)]
    else:
        ref = np.zeros(0, dtype=np.int64)
    for k, v in coords.items():
        c = v[ref].astype(np.int16)
        out[f'group_center_{k}'] = c
        out[f'offset_{k}'] = _offsets(v, c[label])
    out['charge'] = np.round(charges.astype(np.float64) / unit).astype(np.int32)
    return out


def save_event_hits3(f, event_key, hits_data, deposits, source_event_idx, threshold,
                     cfg, event_id=None, attrs=None):
    """Hits of one event (format 3): per plane the cells of each group."""
    evt = f.create_group(event_key)
    _write_entry_attrs(evt, source_event_idx, event_id, attrs)
    evt.attrs['n_volumes'] = len(deposits.volumes)
    evt.attrs['threshold'] = threshold
    for v in range(len(deposits.volumes)):
        vg = evt.create_group(f'volume_{v}')
        for (vi, pi), enc in hits_data.items():
            if vi != v:
                continue
            g = vg.create_group(_plane_label(pi, vi, cfg))
            for k, arr in enc.items():
                d = _put(g, k, arr)
                if k == 'charge':
                    d.attrs['scale_factor'] = threshold / 16.0
                    d.attrs['units'] = ('electron' if cfg.volumes[vi].readout_type == 'wire'
                                        else 'electron/us')
            g.attrs['n_entries'] = len(enc['charge'])


def save_event_step_deposit(f, event_key, deposits, in_window, source_event_idx,
                            cfg, event_id=None, attrs=None):
    """What the simulation adds to the step file (format 3), per volume, rows in
    step-file order of the steps inside that volume:

    step_index  step-file row of each deposit, stored as differences (cumsum)
    charge      electrons after recombination, before drift (float32)
    photons     scintillation photons (float32)
    group_runs  group k (1-based, the ids in hits) is run k-1 of consecutive rows
    in_window   bit p set when the charge reaches plane p in the readout window
    """
    from production.stepfile import group_runs
    evt = f.create_group(event_key)
    _write_entry_attrs(evt, source_event_idx, event_id, attrs)
    evt.attrs['n_volumes'] = len(deposits.volumes)
    for v, vol in enumerate(deposits.volumes):
        n = int(vol.n_actual)
        vg = evt.create_group(f'volume_{v}')
        vg.attrs['n_steps'] = n
        rows = np.asarray(deposits.original_indices[v][:n], dtype=np.int64)
        _put(vg, 'step_index', np.diff(rows, prepend=0).astype(np.uint32))
        _put(vg, 'charge', np.asarray(vol.charge[:n], dtype=np.float32))
        _put(vg, 'photons', np.asarray(vol.photons[:n], dtype=np.float32))
        _put(vg, 'group_runs', group_runs(np.asarray(vol.group_ids[:n])))
        _put(vg, 'in_window', np.asarray(in_window[v][:n], dtype=np.uint8))


def write_config3(f, role, cfg, params, recomb_model, dataset_name, sources, n_events,
                  thresholds, group_attrs, detector_yaml, digitization_config=None,
                  provenance=None, pixel_units=None):
    """Config group of a format 3 sensor, hits or step_deposit file: the same settings
    in each, including what is needed to recompute charge and photons from step."""
    write_config_sensor(f, cfg, params, recomb_model, dataset_name, 0, sources, n_events,
                        0, thresholds['sensor'], digitization_config=digitization_config,
                        provenance=provenance)
    g = f['config']
    g.attrs['format_version'] = 3
    g.attrs['role'] = role
    g.attrs['sensor_threshold'] = thresholds['sensor']
    g.attrs['hits_threshold'] = thresholds['hits']
    g.attrs['inter_thresh'] = thresholds['inter']
    for k, v in group_attrs.items():
        g.attrs[k] = v
    g.attrs['include_sce'] = thresholds['sce'] is not None
    if thresholds['sce'] is not None:
        g.attrs['sce_path'] = thresholds['sce']
    g.attrs['detector_config_yaml'] = detector_yaml
    for k, v in params.recomb_params._asdict().items():
        g.attrs[f'recomb_{k}'] = float(v)
    g.attrs['drift_direction'] = np.array([v.drift_direction for v in cfg.volumes], np.int32)
    if cfg.volumes[0].readout_type == 'pixel':
        # values are mean induced current, not counts: no electrons_per_adc
        del g.attrs['electrons_per_adc']
        g.attrs['pixel_shape'] = np.array([v.pixel_shape for v in cfg.volumes], np.int32)
        for k, v in (pixel_units or {}).items():
            g.attrs[k] = v


def save_event_sensor(f, event_key, response_signals, threshold_adc,
                      source_event_idx, deposits, cfg=None,
                      digitized=False, event_id=None, attrs=None,
                      pixel_as_int=False):
    """Save one event's raw sensor readout (sparse, delta-encoded).

    Handles both wire (2D) and pixel (3D) output formats.
    For pixel volumes, the signal must be densified before calling this
    (pass dense 3D array, not bucketed tuple).

    When digitized=True, values are packed as uint16 (pedestal added back
    so values are in [0, 2^n_bits - 1]). The per-plane pedestal is read
    from /config/pedestals to decode on load.
    """
    evt = f.create_group(event_key)
    _write_entry_attrs(evt, source_event_idx, event_id, attrs)
    evt.attrs['n_volumes'] = len(deposits.volumes)
    for v in range(len(deposits.volumes)):
        evt.attrs[f'n_vol{v}'] = deposits.volumes[v].n_actual

    pedestals = None
    if digitized and 'config' in f and 'pedestals' in f['config']:
        pedestals = f['config']['pedestals'][:]

    for (vol_idx, plane_idx), signal in response_signals.items():
        vol_grp = evt.require_group(f'volume_{vol_idx}')
        g = vol_grp.create_group(_plane_label(plane_idx, vol_idx, cfg))

        is_pixel = (cfg is not None and cfg.volumes[vol_idx].readout_type == 'pixel')

        if isinstance(signal, dict) and 'pixel_y' in signal:
            # Pixel sparse from to_sparse
            _save_pixel_plane(g, signal, as_int=pixel_as_int)
        elif isinstance(signal, dict) and 'wire' in signal:
            # Wire sparse from to_sparse
            _save_wire_plane_sparse(g, signal, digitized, pedestals,
                                    vol_idx, plane_idx)
        else:
            arr = np.asarray(signal)
            _save_wire_plane(g, arr, threshold_adc, digitized, pedestals,
                             vol_idx, plane_idx)


def save_event_step(f, event_key, deposits, source_event_idx, pos_step_mm=0.3,
                    cfg=None, event_id=None, attrs=None):
    """Save one event's 3D truth deposits — physics only.

    Per-volume contents: positions, de/dx/theta/phi/t0_us, charge, photons.

    This file does **not** carry instance identifiers or per-track
    metadata (track_ids, group_ids, group_to_track, pdg, interaction_id,
    root_track_id, qs_fractions). Those belong in ``hits/`` (group
    machinery + per-deposit group assignment + qs_fractions) and
    ``labl/`` (per-deposit → track_id map + per-unique-track metadata).
    See ``docs/DATASET_DESIGN.md`` in particle-imaging-models.

    If cfg is provided, positions are transformed from local coordinates
    back to global before saving.
    """
    evt = f.create_group(event_key)
    _write_entry_attrs(evt, source_event_idx, event_id, attrs)
    evt.attrs['n_volumes'] = len(deposits.volumes)

    for v in range(len(deposits.volumes)):
        vol = deposits.volumes[v]
        n = vol.n_actual
        vg = evt.create_group(f'volume_{v}')
        vg.attrs['n_actual'] = n

        if n == 0:
            continue

        pos = np.asarray(vol.positions_mm[:n])

        # Transform local → global coordinates for saving
        if cfg is not None:
            vol_geom = cfg.volumes[v]
            pos = pos.copy()
            pos[:, 0] = vol_geom.x_anode_cm * 10.0 - vol_geom.drift_direction * pos[:, 0]
            pos[:, 1] += vol_geom.yz_center_cm[0] * 10.0
            pos[:, 2] += vol_geom.yz_center_cm[1] * 10.0

        # Positions: uint16 voxelized
        origin = pos.min(axis=0).astype(np.float32)
        pos_u16 = np.round((pos - origin) / pos_step_mm).clip(0, 65535).astype(np.uint16)
        vg.create_dataset('positions', data=pos_u16, **_COMPRESSION)
        vg.attrs['pos_origin_x'] = float(origin[0])
        vg.attrs['pos_origin_y'] = float(origin[1])
        vg.attrs['pos_origin_z'] = float(origin[2])
        vg.attrs['pos_step_mm'] = pos_step_mm

        # Physics: float16
        vg.create_dataset('de', data=np.asarray(vol.de[:n]).astype(np.float16), **_COMPRESSION)
        vg.create_dataset('dx', data=np.asarray(vol.dx[:n]).astype(np.float16), **_COMPRESSION)
        vg.create_dataset('theta', data=np.asarray(vol.theta[:n]).astype(np.float16), **_COMPRESSION)
        vg.create_dataset('phi', data=np.asarray(vol.phi[:n]).astype(np.float16), **_COMPRESSION)
        vg.create_dataset('t0_us', data=np.asarray(vol.t0_us[:n]).astype(np.float16), **_COMPRESSION)

        # Sim-derived per-deposit scalars
        vg.create_dataset('charge', data=np.asarray(vol.charge[:n]).astype(np.float32), **_COMPRESSION)
        vg.create_dataset('photons', data=np.asarray(vol.photons[:n]).astype(np.float32), **_COMPRESSION)


def _group_sizes(group_counts):
    """CSR row lengths as uint16, refusing any that would wrap.

    A wrapped size misaligns every later group on the plane, so it is an
    error, not a truncation.
    """
    limit = np.iinfo(np.uint16).max
    if len(group_counts) and int(group_counts.max()) > limit:
        raise ValueError(
            f"a correspondence group has {int(group_counts.max())} entries; "
            f"group_sizes is uint16 and holds at most {limit}")
    return group_counts.astype(np.uint16)


def encode_correspondence_csr(gp_pk, gp_gid, gp_ch, gp_count, num_time_steps,
                              threshold=0.0):
    """Convert flat correspondence arrays to CSR + delta + uint16/peak format.

    Fully vectorized — no Python loop over groups.
    """
    P = int(gp_count)
    pks = np.asarray(gp_pk[:P])
    gids = np.asarray(gp_gid[:P])
    chs = np.asarray(gp_ch[:P])

    if threshold > 0:
        keep = chs > threshold
        pks, gids, chs = pks[keep], gids[keep], chs[keep]

    order = np.argsort(gids, kind='stable')
    s_gids, s_pks, s_chs = gids[order], pks[order], chs[order]
    s_wires = (s_pks // num_time_steps).astype(np.int32)
    s_times = (s_pks % num_time_steps).astype(np.int32)

    unique_gids, group_starts, group_counts = np.unique(
        s_gids, return_index=True, return_counts=True)
    G = len(unique_gids)

    # Peak charge per group via reduceat
    peak_vals = np.maximum.reduceat(s_chs, group_starts)

    # Broadcast group index to each entry
    group_labels = np.repeat(np.arange(G), group_counts)
    peak_per_entry = peak_vals[group_labels]

    # Find first peak index per group
    is_peak = s_chs == peak_per_entry
    peak_positions = np.where(is_peak)[0]
    first_peak_in_group = np.searchsorted(peak_positions, group_starts)
    peak_indices = peak_positions[first_peak_in_group]

    # Per-group arrays
    center_wires = s_wires[peak_indices].astype(np.int16)
    center_times = s_times[peak_indices].astype(np.int16)
    peak_charges = s_chs[peak_indices].astype(np.float32)

    # Per-entry: broadcast centers and compute deltas
    cw_per_entry = center_wires[group_labels]
    ct_per_entry = center_times[group_labels]
    pc_per_entry = peak_charges[group_labels]

    delta_wires = (s_wires - cw_per_entry).astype(np.int8)
    delta_times = (s_times - ct_per_entry).astype(np.int8)

    safe_pc = np.where(pc_per_entry > 0, pc_per_entry, 1.0)
    charges_u16 = np.round(s_chs / safe_pc * 65535).clip(0, 65535).astype(np.uint16)
    charges_u16 = np.where(pc_per_entry > 0, charges_u16, 0)

    return {
        'group_ids': unique_gids.astype(np.int32),
        'group_sizes': _group_sizes(group_counts),
        'center_wires': center_wires, 'center_times': center_times,
        'peak_charges': peak_charges,
        'delta_wires': delta_wires, 'delta_times': delta_times,
        'charges_u16': charges_u16,
    }


def encode_correspondence_csr_pixel(gp_sk, gp_tk, gp_gid, gp_ch, gp_count,
                                     num_pz, threshold=0.0):
    """Convert flat pixel correspondence arrays to CSR + delta + uint16/peak.

    Pixel variant: takes separate spatial_key and time_key (no composite pk).
    Decodes spatial_key to (py, pz) via divmod. Stores 3D centers and deltas.

    Parameters
    ----------
    gp_sk : array, shape (max_keys,) — spatial keys (py * num_pz + pz)
    gp_tk : array, shape (max_keys,) — time indices
    gp_gid : array, shape (max_keys,) — group IDs
    gp_ch : array, shape (max_keys,) — charges
    gp_count : int — number of valid entries
    num_pz : int — pixel z dimension (for decoding spatial key)
    threshold : float — minimum charge to keep

    Returns
    -------
    dict with group_ids, group_sizes, center_py, center_pz, center_times,
    peak_charges, delta_py, delta_pz, delta_times, charges_u16.
    """
    P = int(gp_count)
    sks = np.asarray(gp_sk[:P])
    tks = np.asarray(gp_tk[:P])
    gids = np.asarray(gp_gid[:P])
    chs = np.asarray(gp_ch[:P])

    if threshold > 0:
        keep = np.abs(chs) > threshold
        sks, tks, gids, chs = sks[keep], tks[keep], gids[keep], chs[keep]

    # Decode spatial key to (py, pz)
    pys = (sks // num_pz).astype(np.int32)
    pzs = (sks % num_pz).astype(np.int32)

    order = np.argsort(gids, kind='stable')
    s_gids = gids[order]
    s_pys, s_pzs, s_tks, s_chs = pys[order], pzs[order], tks[order], chs[order]

    unique_gids, group_starts, group_counts = np.unique(
        s_gids, return_index=True, return_counts=True)
    G = len(unique_gids)

    abs_chs = np.abs(s_chs)
    peak_abs = np.maximum.reduceat(abs_chs, group_starts)
    group_labels = np.repeat(np.arange(G), group_counts)
    peak_abs_per_entry = peak_abs[group_labels]

    is_peak = abs_chs == peak_abs_per_entry
    peak_positions = np.where(is_peak)[0]
    first_peak_in_group = np.searchsorted(peak_positions, group_starts)
    peak_indices = peak_positions[first_peak_in_group]

    center_py = s_pys[peak_indices].astype(np.int16)
    center_pz = s_pzs[peak_indices].astype(np.int16)
    center_times = s_tks[peak_indices].astype(np.int16)
    peak_charges = s_chs[peak_indices].astype(np.float32)

    cpy_per = center_py[group_labels]
    cpz_per = center_pz[group_labels]
    ct_per = center_times[group_labels]
    pc_per = peak_charges[group_labels]

    delta_py = (s_pys - cpy_per).astype(np.int8)
    delta_pz = (s_pzs - cpz_per).astype(np.int8)
    delta_times = (s_tks - ct_per).astype(np.int8)

    abs_pc = np.abs(pc_per)
    safe_pc = np.where(abs_pc > 0, abs_pc, 1.0)
    charges_i16 = np.round(s_chs / safe_pc * 32767).clip(-32767, 32767).astype(np.int16)
    charges_i16 = np.where(abs_pc > 0, charges_i16, 0)

    return {
        'group_ids': unique_gids.astype(np.int32),
        'group_sizes': _group_sizes(group_counts),
        'center_py': center_py, 'center_pz': center_pz,
        'center_times': center_times, 'peak_charges': peak_charges,
        'delta_py': delta_py, 'delta_pz': delta_pz,
        'delta_times': delta_times, 'charges_i16': charges_i16,
    }


def save_event_hits(f, event_key, hits_data, deposits, source_event_idx,
                    hits_threshold=0.0, cfg=None, event_id=None,
                    attrs=None):
    """Save one event's per-particle charge attribution at sensor elements.

    Writes the hits file's event group with the full schema:
      - ``deposit_to_group`` (N_deposits,) int32 — per-deposit group id,
        row-aligned with step[v]. Lives in hits (not step) because groups
        are a hits concept that partitions step deposits for sensor
        correspondence.
      - ``qs_fractions`` (N_deposits,) float16 — each deposit's share of
        its group's recombined charge (sums to ~1 per group). Used for
        deposit-level disaggregation when traversing hits → step.
      - ``group_to_track`` (G,) int32 — per-group Geant4 track_id. A
        convenience label; not part of the hit↔deposit correspondence.
      - one subgroup per readout plane with CSR-encoded per-pixel
        entries.

    Parameters
    ----------
    f : h5py.File
    event_key : str
        e.g. ``entry_key(i)`` (see production/entries.py).
    hits_data : dict
        ``{(vol_idx, plane_idx): csr_dict}`` — pre-encoded CSR per plane
        from :func:`encode_correspondence_csr` (wire) or
        :func:`encode_correspondence_csr_pixel` (pixel). Encoding is kept
        outside this function so callers can do it in parallel worker
        threads (GIL-free numpy) before the file-lock-serialized HDF5
        write.
    deposits : DepositData
        Used for ``n_actual`` and per-deposit ``group_ids``/``qs_fractions``
        + per-volume ``group_to_track``.
    source_event_idx : int
    hits_threshold : float
        Threshold used during CSR encoding; stored in attrs for
        provenance.
    cfg : SimConfig, optional
        Used for plane label lookup via ``cfg.plane_names``.
    event_id : int, optional
        The event's identifier (see production/entries.py).
    attrs : dict, optional
        Further identity attributes of the entry, e.g. ``source_index``,
        ``job_id``, ``job_event``.
    """
    evt = f.create_group(event_key)
    _write_entry_attrs(evt, source_event_idx, event_id, attrs)
    evt.attrs['n_volumes'] = len(deposits.volumes)
    evt.attrs['threshold'] = hits_threshold

    for v in range(len(deposits.volumes)):
        vol = deposits.volumes[v]
        n = int(vol.n_actual)
        vol_grp = evt.create_group(f'volume_{v}')
        vol_grp.attrs['n_actual'] = n

        if n > 0:
            vol_grp.create_dataset(
                'deposit_to_group',
                data=np.asarray(vol.group_ids[:n]).astype(np.int32),
                **_COMPRESSION)
            vol_grp.create_dataset(
                'qs_fractions',
                data=np.asarray(vol.qs_fractions[:n]).astype(np.float16),
                **_COMPRESSION)

        g2t = deposits.group_to_track[v]
        if g2t is not None:
            vol_grp.create_dataset('group_to_track', data=g2t,
                                   **_COMPRESSION)
            vol_grp.attrs['n_groups'] = len(g2t)

        for (vi, pi), csr in hits_data.items():
            if vi != v:
                continue
            g = vol_grp.create_group(_plane_label(pi, vi, cfg))
            for k, arr in csr.items():
                g.create_dataset(k, data=arr, **_COMPRESSION)
            g.attrs['n_groups_plane'] = len(csr['group_ids'])
            delta_key = 'delta_py' if 'delta_py' in csr else 'delta_wires'
            g.attrs['n_entries'] = len(csr[delta_key])
