"""
Production HDF5 save functions.

Writes the simulation of edep-sim step files to four file types:
    sensor        sparse thresholded wire/pixel readout (delta-encoded)
    hits          per plane, the cells of each group and their charge; groups
                  numbered per plane (plane-local), blocks in position order
    step_deposit  per volume, the step rows inside it, their charge, photons
                  and groups (volume groups, numbered by position)
    corr          truth only: per plane, the volume group of each plane-local
                  hits group (the one place hits and steps are linked)

No file a model reads orders its rows or numbers its groups by anything but
what it shows itself (step-file order, which is position order; block centres),
and no id is shared between planes or between hits and step_deposit.

The schema is in docs/production/data-formats.md. All datasets are compressed
with the codec set by ``set_codec`` (default blosc-zstd; see ``codec_kwargs``).
Readers must ``import hdf5plugin`` for non-gzip codecs.
"""

import hashlib
import os

import h5py
import numpy as np

from production.entries import FORMAT_VERSION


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
    if name == 'gzip':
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
# Requires hdf5plugin; a missing backend raises ImportError here rather than
# silently downgrading to gzip.
_COMPRESSION = codec_kwargs('blosc-zstd')


def set_codec(name):
    """Set the compression codec used by all writers.

    Raises ImportError if the codec's backend (hdf5plugin) is unavailable, or
    ValueError for an unknown codec name: a missing backend or a typo surfaces
    rather than silently changing the output format.
    """
    global _COMPRESSION
    _COMPRESSION = codec_kwargs(name)


def _put(g, name, data):
    """Dataset compressed as one chunk (an event is read whole; h5py's default
    guess makes hundreds of small chunks)."""
    data = np.asarray(data)
    kw = dict(chunks=data.shape, **_COMPRESSION) if data.size else {}
    return g.create_dataset(name, data=data, **kw)


# =============================================================================
# File-level config (once per file)
# =============================================================================

def plane_pedestals(cfg, digitization_config):
    """(n_volumes, max_planes) int32 pedestal of each wire plane, or None
    when the readout is not digitized."""
    if digitization_config is None:
        return None
    max_planes = max(v.n_planes for v in cfg.volumes)
    pedestals = np.zeros((cfg.n_volumes, max_planes), dtype=np.int32)
    for v in range(cfg.n_volumes):
        for p in range(cfg.volumes[v].n_planes):
            pedestals[v, p] = (digitization_config.pedestal_collection
                               if cfg.plane_names[v][p] == 'Y'
                               else digitization_config.pedestal_induction)
    return pedestals


def write_config3(f, role, cfg, params, recomb_model, dataset_name, sources, n_events,
                  thresholds, group_attrs, detector_yaml, digitization_config=None,
                  provenance=None, pixel_units=None):
    """Config group of a sensor, hits or step_deposit file: the same settings in
    each, including what is needed to recompute charge and photons from the steps.

    thresholds: {'sensor', 'hits', 'inter'}; group_attrs: {'group_size',
    'gap_threshold_mm'}; provenance: {'production_version', 'batch_timestamp',
    'git_info'}; pixel_units: attributes naming the pixel value unit.
    """
    g = f.create_group('config')
    for k in ('production_version', 'batch_timestamp'):
        if (provenance or {}).get(k) is not None:
            g.attrs[k] = provenance[k]
    for k, v in (provenance or {}).get('git_info', {}).items():
        g.attrs[k] = v
    g.attrs['format_version'] = FORMAT_VERSION
    g.attrs['role'] = role
    g.attrs['dataset_name'] = dataset_name
    g.create_dataset('source_files', data=np.array(
        [os.fspath(s) for s in sources], dtype=h5py.string_dtype()))
    g.attrs['n_events'] = n_events
    g.attrs['num_time_steps'] = cfg.num_time_steps
    g.attrs['time_step_us'] = cfg.time_step_us
    g.attrs['pre_window_us'] = cfg.pre_window_us
    g.attrs['post_window_us'] = cfg.post_window_us
    g.attrs['velocity_cm_us'] = float(params.velocity_cm_us)
    g.attrs['lifetime_us'] = float(params.lifetime_us)
    g.attrs['recombination_model'] = recomb_model
    for k, v in params.recomb_params._asdict().items():
        g.attrs[f'recomb_{k}'] = float(v)
    g.attrs['include_intrinsic_noise'] = cfg.include_intrinsic_noise
    g.attrs['include_coherent_noise'] = cfg.include_coherent_noise
    g.attrs['include_electronics'] = cfg.include_electronics
    g.attrs['include_digitize'] = cfg.include_digitize
    g.attrs['threshold_adc'] = thresholds['sensor']
    g.attrs['hits_threshold'] = thresholds['hits']
    g.attrs['inter_thresh'] = thresholds['inter']
    for k, v in group_attrs.items():
        g.attrs[k] = v
    g.attrs['include_sce'] = thresholds['sce'] is not None
    if thresholds['sce'] is not None:
        g.attrs['sce_path'] = thresholds['sce']
    write_sce_config(g, getattr(params, 'sce_models', None), thresholds['sce'] is not None)
    g.attrs['detector_config_yaml'] = detector_yaml
    g.attrs['n_volumes'] = cfg.n_volumes
    g.attrs['readout_type'] = cfg.volumes[0].readout_type
    g.attrs['drift_direction'] = np.array([v.drift_direction for v in cfg.volumes], np.int32)
    max_planes = max(v.n_planes for v in cfg.volumes)
    num_wires = np.zeros((cfg.n_volumes, max_planes), dtype=np.int32)
    for v in range(cfg.n_volumes):
        for p in range(cfg.volumes[v].n_planes):
            num_wires[v, p] = cfg.volumes[v].num_wires[p]
    g.create_dataset('num_wires', data=num_wires)
    # (n_volumes, 3, 2) in mm: [vol][axis][min/max]
    vol_ranges = (np.array([v.ranges_cm for v in cfg.volumes], dtype=np.float64)
                  * 10).astype(np.float32)
    g.create_dataset('volume_ranges', data=vol_ranges)
    if cfg.volumes[0].readout_type == 'wire':
        g.attrs['electrons_per_adc'] = cfg.electrons_per_adc
    else:
        g.attrs['pixel_shape'] = np.array([v.pixel_shape for v in cfg.volumes], np.int32)
        for k, v in (pixel_units or {}).items():
            g.attrs[k] = v
    pedestals = plane_pedestals(cfg, digitization_config)
    if pedestals is not None:
        g.create_dataset('pedestals', data=pedestals)
        g.attrs['n_bits'] = digitization_config.n_bits


def write_sce_config(g, sce_models, include_sce):
    """config/sce: the space-charge maps exactly as the simulator applied them.

    The distinct maps (U, Nx, Ny, Nz, 6) in the volume-local frame, edge-padded
    to a common grid (channels in tools.apparent.SCE_CHANNELS), and the
    per-volume record that places them. With these and the rest of /config,
    tools.apparent.apparent_position reproduces where the readout put any point
    without the input map file. Nothing is written when SCE is off.
    """
    if include_sce != (sce_models is not None):
        raise ValueError(f'include_sce is {include_sce} but the simulator params '
                         f'{"carry no" if sce_models is None else "carry"} SCE maps')
    if sce_models is None:
        return
    from tools.apparent import SCE_CHANNELS
    s = g.create_group('sce')
    s.create_dataset('maps', data=np.asarray(sce_models.maps, dtype=np.float32), **_COMPRESSION)
    vols = sce_models.volumes
    s.create_dataset('map_index', data=np.asarray(vols.map_index).astype(np.int32))
    for k in ('origin_cm', 'spacing_cm', 'velocity_cm_us', 'x_sign'):
        s.create_dataset(k, data=np.asarray(getattr(vols, k), dtype=np.float32))
    s.attrs['channels'] = np.array(SCE_CHANNELS, dtype=h5py.string_dtype())
    s.attrs['frame'] = ('volume-local, cm: x = drift_direction * (x_anode - x), '
                        'y - y_center, z - z_center')
    s.attrs['interpolation'] = 'trilinear, clamped to the grid (tools.apparent.interpolate)'


def input_file_record(paths):
    """{name: {'path', 'sha256'}} of the simulator's input files."""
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


SKIPPED_INT_FIELDS = ('entry', 'event_id', 'job_id', 'job_event')
SKIPPED_STR_FIELDS = ('reason', 'detail')


def write_skipped(f, rows):
    """skipped/: one row per event left out of the file, in entry order.

    ``rows`` are ``(entry, event_id, job_id, job_event, reason, detail)``
    tuples. Written in every file, zero-length when nothing was skipped.
    entry, event_id, job_id, job_event are int64 (job ids -1 without
    /dprod); reason and detail are variable-length UTF-8 strings.
    """
    rows = sorted(rows, key=lambda r: r[0])
    cols = list(zip(*rows)) if rows else [()] * 6
    g = f.create_group('skipped')
    for k, c in zip(SKIPPED_INT_FIELDS, cols[:4]):
        _put(g, k, np.array(c, dtype=np.int64))
    for k, c in zip(SKIPPED_STR_FIELDS, cols[4:]):
        g.create_dataset(k, data=np.array(c, dtype=object),
                         dtype=h5py.string_dtype('utf-8'))


# =============================================================================
# Per-event writers
# =============================================================================

def _write_entry(f, event_key, n_volumes, source_event_idx, event_id, attrs):
    """Entry group with its identity attributes (see production/entries.py)."""
    evt = f.create_group(event_key)
    evt.attrs['source_event_idx'] = source_event_idx
    evt.attrs['event_id'] = event_id
    for k, v in attrs.items():
        evt.attrs[k] = v
    evt.attrs['n_volumes'] = n_volumes
    return evt


def _save_sparse_plane(g, coords, values):
    """One plane's sensor cells, sorted by the coordinates in order, as
    ``delta_<c>`` (int16) from ``<c>_start`` plus ``values``. A plane with no
    cell has the same datasets, zero-length, and ``<c>_start = 0``."""
    order = np.lexsort(tuple(c for _, c in reversed(coords)))
    for name, c in coords:
        c = np.asarray(c, dtype=np.int32)[order]
        start = int(c[0]) if len(c) else 0
        _put(g, f'delta_{name}', np.diff(c, prepend=start).astype(np.int16))
        g.attrs[f'{name}_start'] = start
    _put(g, 'values', values[order])
    g.attrs['n_pixels'] = len(values)


def save_event_sensor(f, event_key, signals, source_event_idx, cfg, pedestals,
                      event_id, attrs):
    """One event's sensor readout: per volume and plane the cells of the sparse
    ``to_sparse`` output, delta-encoded.

    Wire: ``delta_wire``, ``delta_time``; values are uint16 raw ADC (pedestal
    added) when ``pedestals`` is given, else float32. Pixel: ``delta_py``,
    ``delta_pz``, ``delta_time``; values are int32.
    """
    evt = _write_entry(f, event_key, cfg.n_volumes, source_event_idx, event_id, attrs)
    for (v, p), s in signals.items():
        g = evt.require_group(f'volume_{v}').create_group(cfg.plane_names[v][p])
        values = np.asarray(s['values'])
        if cfg.volumes[v].readout_type == 'pixel':
            _save_sparse_plane(g, (('py', s['pixel_y']), ('pz', s['pixel_z']),
                                   ('time', s['time'])),
                               np.round(values).astype(np.int32))
        elif pedestals is not None:
            ped = int(pedestals[v, p])
            g.attrs['pedestal'] = ped
            _save_sparse_plane(g, (('wire', s['wire']), ('time', s['time'])),
                               np.round(values + ped).clip(0, 65535).astype(np.uint16))
        else:
            _save_sparse_plane(g, (('wire', s['wire']), ('time', s['time'])),
                               values.astype(np.float32))


def _offsets(values, centers):
    """Entry minus group center in the smallest signed type that holds it."""
    d = values.astype(np.int32) - centers.astype(np.int32)
    lim = int(np.abs(d).max()) if len(d) else 0
    return d.astype(np.int8 if lim <= 127 else np.int16)


def _group_sizes(group_counts):
    """Group row lengths as uint16, refusing any that would wrap.

    A wrapped size misaligns every later group on the plane, so it is an
    error, not a truncation.
    """
    limit = np.iinfo(np.uint16).max
    if len(group_counts) and int(group_counts.max()) > limit:
        raise ValueError(
            f"a hits group has {int(group_counts.max())} entries; "
            f"group_sizes is uint16 and holds at most {limit}")
    return group_counts.astype(np.uint16)


def select_hits(raw, vol, num_time, sensor, hits_threshold):
    """One plane's hits entries to store: (gids, coords, charges).

    wire: ``|q| > hits_threshold``. pixel: an entry is kept iff its cell is one
    of the stored sensor cells and ``|q| > hits_threshold`` or it is the cell's
    largest-``|q|`` entry (ties: the first, which is the lowest group id since
    the simulator emits a cell's entries in ascending group id); see
    docs/production/data-formats.md. ``sensor`` is the plane's sparse sensor
    (``to_sparse`` output: ``pixel_y``, ``pixel_z``, ``time``), unused for wire,
    so the hits cells are the sensor cells exactly rather than a second sum
    against ``threshold_adc``.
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
            sensor_cell = ((np.asarray(sensor['pixel_y'], np.int64) * num_pz
                            + np.asarray(sensor['pixel_z'])) * num_time
                           + np.asarray(sensor['time']))
            on = np.isin(cell[start], sensor_cell)
            at_peak = np.flatnonzero(m == np.maximum.reduceat(m, start)[label])
            largest = at_peak[np.searchsorted(at_peak, start)]
            kept = on[label] & (m > hits_threshold)
            kept[largest[on]] = True
            keep[order] = kept
    return g[keep], {k: v[keep] for k, v in coords.items()}, q[keep]


def encode_hits(gids, coords, charges, unit):
    """One plane's hits entries, sorted by group.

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


def save_event_hits(f, event_key, hits_data, source_event_idx, unit, cfg,
                    event_id, attrs):
    """Hits of one event: per volume and plane the ``encode_hits`` arrays
    (plane-local, see ``plane_local_hits``: no ``group_ids``); ``charge``
    carries its ``scale_factor`` (``unit``) and ``units``."""
    evt = _write_entry(f, event_key, cfg.n_volumes, source_event_idx, event_id, attrs)
    for v in range(cfg.n_volumes):
        vg = evt.create_group(f'volume_{v}')
        for (vi, pi), enc in hits_data.items():
            if vi != v:
                continue
            g = vg.create_group(cfg.plane_names[vi][pi])
            for k, arr in enc.items():
                d = _put(g, k, arr)
                if k == 'charge':
                    d.attrs['scale_factor'] = unit
                    d.attrs['units'] = ('electron' if cfg.volumes[vi].readout_type == 'wire'
                                        else 'electron/us')
            g.attrs['n_entries'] = len(enc['charge'])
            g.attrs['n_groups'] = len(enc['group_sizes'])


def group_runs(group_ids):
    """Run lengths of 1-based group ids that are consecutive along the rows
    (group k is run k-1); raises if they are not. (Format 3 layout.)"""
    g = np.asarray(group_ids)
    if len(g) == 0:
        return np.zeros(0, dtype=np.uint16)
    d = np.diff(g)
    if g[0] != 1 or not np.all((d == 0) | (d == 1)):
        raise RuntimeError('group ids are not consecutive runs along the step rows')
    runs = np.diff(np.r_[np.flatnonzero(np.r_[True, d != 0]), len(g)])
    if runs.max() > np.iinfo(np.uint16).max:
        raise RuntimeError('group longer than 65535 steps')
    return runs.astype(np.uint16)


def _smallest_uint(a):
    a = np.asarray(a)
    m = int(a.max()) if a.size else 0
    for t in (np.uint8, np.uint16, np.uint32):
        if m <= np.iinfo(t).max:
            return a.astype(t)
    raise ValueError(f'value {m} does not fit uint32')


def step_deposit_order(rows, group_ids):
    """(order, relabel) of one volume's deposits.

    ``rows``: the step-file row of each deposit (the simulator's order);
    ``group_ids``: the simulator's 1-based group of each deposit. ``order``
    puts the deposits in step-file order (the rows ascending), which is
    position order for a position-ordered step file. ``relabel`` maps a
    simulator group id to its written id: groups are numbered 1..G by their
    first row in that order (index 0 unused, 0). Both are functions of the
    step file's order alone, so they carry nothing the step file does not show.
    """
    rows = np.asarray(rows, dtype=np.int64)
    g = np.asarray(group_ids, dtype=np.int64)
    order = np.argsort(rows, kind='stable')
    if len(rows) > 1 and not np.all(np.diff(rows[order]) > 0):
        raise RuntimeError('two deposits on one step-file row')
    n_ids = int(g.max()) + 1 if len(g) else 1
    relabel = np.zeros(n_ids, dtype=np.int64)
    gs = g[order]
    first = np.unique(gs, return_index=True)
    seen = first[0][np.argsort(first[1], kind='stable')]
    relabel[seen] = np.arange(1, len(seen) + 1)
    if len(seen) != n_ids - 1:
        raise RuntimeError(f'simulator group ids are not 1..{n_ids - 1}')
    return order, relabel


def event_relabels(deposits):
    """Per volume ``(order, relabel)`` of ``step_deposit_order``."""
    out = []
    for v, vol in enumerate(deposits.volumes):
        n = int(vol.n_actual)
        out.append(step_deposit_order(deposits.original_indices[v][:n],
                                      np.asarray(vol.group_ids[:n])))
    return out


def _spread3(v):
    v = v.astype(np.uint64) & np.uint64(0x1fffff)
    for s, m in ((32, 0x1f00000000ffff), (16, 0x1f0000ff0000ff), (8, 0x100f00f00f00f00f),
                 (4, 0x10c30c30c30c30c3), (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(s))) & np.uint64(m)
    return v


def block_keys(centers, sizes, charge):
    """Per block, the sort keys of ``block_order`` (most significant first):
    the Morton code of its reference cell (``centers``: list of int arrays,
    e.g. wire, time; offset 2^15, 21 bits per axis), its size, the sum and the
    largest |value| of its stored charges. All of them are what the hits file
    shows of the block."""
    sizes = np.asarray(sizes, dtype=np.int64)
    n = len(sizes)
    code = np.zeros(n, dtype=np.uint64)
    for a, c in enumerate(centers):
        q = np.clip(np.asarray(c, np.int64) + 32768, 0, 2 ** 21 - 1)
        code |= _spread3(q) << np.uint64(a)
    q = np.asarray(charge, dtype=np.int64)
    if n:
        start = np.r_[0, np.cumsum(sizes)[:-1]]
        csum = np.add.reduceat(q, start)
        cmax = np.maximum.reduceat(np.abs(q), start)
    else:
        csum = cmax = np.zeros(0, np.int64)
    return code, sizes, csum, cmax


def block_order(centers, sizes, charge, event_id, volume, plane):
    """Order of a plane's hits blocks: by ``block_keys`` (reference cell,
    size, charge sum, largest charge); blocks equal in all of these (they look
    the same in the hits file) by a random key seeded with (event_id, volume,
    plane). The order is a function of what the hits show."""
    code, size, csum, cmax = block_keys(centers, sizes, charge)
    tie = np.random.default_rng([0x5EED, int(event_id), int(volume), int(plane)]).random(len(code))
    return np.lexsort((tie, cmax, csum, size, code))


def plane_local_hits(enc, relabel, event_id, volume, plane):
    """``encode_hits`` output (blocks by simulator group id) -> (plane-local
    arrays, map). Blocks go in ``block_order``; block j is plane-local group j
    and ``map[j]`` its written volume group (``relabel`` of its simulator id).
    The arrays carry no ``group_ids``: the id of a block is its position."""
    sizes = np.asarray(enc['group_sizes'], dtype=np.int64)
    centers = [enc[k] for k in sorted(enc) if k.startswith('group_center_')]
    bo = block_order(centers, sizes, enc['charge'], event_id, volume, plane)
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
    ns = sizes[bo]
    eidx = (np.repeat(starts[bo] - np.r_[0, np.cumsum(ns)[:-1]], ns)
            + np.arange(int(ns.sum()), dtype=np.int64))
    out = {}
    for k, a in enc.items():
        if k == 'group_ids':
            continue
        out[k] = a[bo] if (k == 'group_sizes' or k.startswith('group_center_')) else a[eidx]
    gmap = relabel[np.asarray(enc['group_ids'], dtype=np.int64)][bo]
    return out, gmap


def save_event_step_deposit(f, event_key, deposits, source_event_idx, event_id, attrs,
                            relabels=None):
    """What the simulation adds to the step file, per volume, rows in step-file
    order of the steps inside that volume (``step_deposit_order``):

    step_index  step-file row of each deposit, stored as differences (cumsum)
    charge      electrons after recombination, before drift (float32)
    photons     scintillation photons (float32)
    group       the deposit's volume group, 1..n_groups (attr), numbered by its
                first row; smallest unsigned type
    in_window   bit p set when the charge reaches plane p in the readout window
    """
    if relabels is None:
        relabels = event_relabels(deposits)
    evt = _write_entry(f, event_key, len(deposits.volumes), source_event_idx,
                       event_id, attrs)
    for v, vol in enumerate(deposits.volumes):
        n = int(vol.n_actual)
        order, relabel = relabels[v]
        vg = evt.create_group(f'volume_{v}')
        vg.attrs['n_steps'] = n
        vg.attrs['n_groups'] = len(relabel) - 1
        rows = np.asarray(deposits.original_indices[v][:n], dtype=np.int64)[order]
        _put(vg, 'step_index', np.diff(rows, prepend=0).astype(np.uint32))
        _put(vg, 'charge', np.asarray(vol.charge[:n], dtype=np.float32)[order])
        _put(vg, 'photons', np.asarray(vol.photons[:n], dtype=np.float32)[order])
        _put(vg, 'group', _smallest_uint(relabel[np.asarray(vol.group_ids[:n],
                                                           dtype=np.int64)][order]))
        _put(vg, 'in_window', np.asarray(deposits.in_window[v][:n], dtype=np.uint8)[order])


def save_event_corr(f, event_key, maps, source_event_idx, cfg, event_id, attrs):
    """corr (truth only) of one event: per volume and plane ``group``, the
    written volume group (1-based, as in step_deposit) of each plane-local hits
    group. ``maps``: {(volume, plane index): map}."""
    evt = _write_entry(f, event_key, cfg.n_volumes, source_event_idx, event_id, attrs)
    for v in range(cfg.n_volumes):
        vg = evt.create_group(f'volume_{v}')
        for (vi, pi), m in maps.items():
            if vi == v:
                g = vg.create_group(cfg.plane_names[vi][pi])
                _put(g, 'group', _smallest_uint(m))
