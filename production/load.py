"""
Production HDF5 readers.

Reads the files ``run_batch.py`` writes from edep-sim step files (see
docs/production/data-formats.md):
    sensor        sparse thresholded readout
    hits          per plane, the cells of each group and their charge
    step_deposit  per volume, the step rows inside it, charge, photons, groups
    corr          truth: per plane, the volume group of each hits group
together with the edep-sim step files (and their mctruth files, for the track
ids). An entry's step event is entry
``source_event_idx`` of step file ``config/source_files[source_index]``.
"""

import os
from collections import namedtuple

import h5py
import hdf5plugin  # noqa: F401  (blosc/zstd/lz4 filters of run_batch --codec)
import numpy as np

from production.entries import entry_key, entry_keys  # noqa: F401 (re-exported)
from tools.loader import StepFile


def output_paths(production_dir, dataset, name):
    """{role: path} of the sensor, hits, step_deposit and corr files of one run
    (``run_batch --dataset DATASET --merge-output NAME``)."""
    return {r: os.path.join(production_dir, r, f'{dataset}_{r}_{name}.h5')
            for r in ('sensor', 'hits', 'step_deposit', 'corr')}


# =============================================================================
# Config / metadata
# =============================================================================

# Minimal config objects that satisfy visualization functions
_VolGeomMin = namedtuple('_VolGeomMin', ['num_wires', 'n_planes'])
_ConfigMin = namedtuple('_ConfigMin', [
    'volumes', 'n_volumes', 'num_time_steps', 'time_step_us', 'electrons_per_adc',
    'plane_names'])


def load_config(path):
    """Config attributes of a production file, plus 'num_wires_arr' and
    'source_files'."""
    with h5py.File(path, 'r') as f:
        cfg = f['config']
        meta = dict(cfg.attrs)
        meta['num_wires_arr'] = cfg['num_wires'][:]
        meta['source_files'] = [s.decode() for s in cfg['source_files'][()]]
    return meta


def build_viz_config(path):
    """A minimal config object for the visualization functions, from the
    file's config alone (no YAML or generate_detector)."""
    meta = load_config(path)
    nw = meta['num_wires_arr']
    wire = meta['readout_type'] == 'wire'
    volumes = tuple(
        _VolGeomMin(num_wires=tuple(int(x) for x in nw[v]),
                    n_planes=int(np.sum(nw[v] > 0)))
        for v in range(nw.shape[0]))
    plane_names = tuple(('U', 'V', 'Y')[:vol.n_planes] if wire else ('Pixel',)
                        for vol in volumes)
    return _ConfigMin(
        volumes=volumes,
        n_volumes=nw.shape[0],
        num_time_steps=int(meta['num_time_steps']),
        time_step_us=float(meta['time_step_us']),
        electrons_per_adc=float(meta['electrons_per_adc']) if wire else None,
        plane_names=plane_names,
    )


# =============================================================================
# Sensor
# =============================================================================

def _cells(g, names):
    """Delta-decoded coordinates of one sensor plane: coord_start + cumsum."""
    return [int(g.attrs[f'{c}_start']) + np.cumsum(g[f'delta_{c}'][()]).astype(np.int32)
            for c in names]


def load_event_sensor(sensor_path, event_idx, as_sparse=False):
    """One entry's sensor readout.

    Values are returned **as stored**: digitized wire data is raw ADC
    (``uint16`` = pedestal + signal; subtract ``pedestals[(v, p)]``),
    non-digitized wire data float32, pixel data int32 (config ``pixel_units``).

    Parameters
    ----------
    as_sparse : bool
        True: the stored cells, {(vol, plane): {'wire', 'time', 'values'}} (wire)
        or {'py', 'pz', 'time', 'values'} (pixel). False: dense
        (num_wires, num_time) float arrays, for non-digitized wire only (a dense
        raw-ADC array has a pedestal-offset background, a dense pixel grid is
        enormous); raises otherwise.

    Returns
    -------
    signals : dict
    event_attrs : dict
    pedestals : {(vol, plane): int} if digitized, else None
    """
    with h5py.File(sensor_path, 'r') as f:
        c = f['config']
        num_time = int(c.attrs['num_time_steps'])
        num_wires = c['num_wires'][:]
        pixel = c.attrs['readout_type'] == 'pixel'
        digitized = 'pedestals' in c
        if not as_sparse and (pixel or digitized):
            raise ValueError(
                'pixel and digitized sensor data are sparse only: call '
                'load_event_sensor(..., as_sparse=True) (and subtract the '
                'pedestal from the digitized values)')
        evt = f[entry_key(event_idx)]
        event_attrs = dict(evt.attrs)
        signals, pedestals = {}, {}
        for vk in evt:
            v = int(vk.split('_')[1])
            for plane in evt[vk]:
                g = evt[vk][plane]
                values = g['values'][()]
                if pixel:
                    py, pz, t = _cells(g, ('py', 'pz', 'time'))
                    signals[(v, 0)] = {'py': py, 'pz': pz, 'time': t, 'values': values}
                    continue
                p = ('U', 'V', 'Y').index(plane)
                w, t = _cells(g, ('wire', 'time'))
                if 'pedestal' in g.attrs:
                    pedestals[(v, p)] = int(g.attrs['pedestal'])
                if as_sparse:
                    signals[(v, p)] = {'wire': w, 'time': t, 'values': values}
                else:
                    dense = np.zeros((int(num_wires[v, p]), num_time), dtype=np.float32)
                    dense[w, t] = values
                    signals[(v, p)] = dense
    return signals, event_attrs, (pedestals if digitized else None)


# =============================================================================
# Steps, step_deposit, hits
# =============================================================================

def load_step(step_path, event_idx):
    """Columns of one step-file event in step-file order (positions_mm float32,
    t, de, dx, theta, phi, p, track_id; see ``StepFile.read``)."""
    with StepFile(step_path) as sf:
        return sf.read(event_idx, order='file')


def load_step_deposit(path, event_idx):
    """step_deposit of one entry: (entry attributes, {volume: {step_index,
    charge, photons, group, in_window, drift_shift}}), rows in step-file order;
    group is the 1-based volume group (hits reach it through the corr file)."""
    out = {}
    with h5py.File(path, 'r') as f:
        e = f[entry_key(event_idx)]
        attrs = dict(e.attrs)
        for vk in e:
            g = e[vk]
            out[int(vk.split('_')[1])] = {
                'step_index': np.cumsum(g['step_index'][()].astype(np.int64)),
                'charge': g['charge'][()], 'photons': g['photons'][()],
                'group': g['group'][()].astype(np.int32), 'in_window': g['in_window'][()],
                'drift_shift': g['drift_shift'][()]}
    return attrs, out


def load_hits(hits_path, event_idx, corr_path=None):
    """Hits of one entry: {(volume, plane name): {coordinates..., plane_group,
    [group], charge}}, coordinates ``wire``, ``time`` or ``py``, ``pz``,
    ``time``; charge in the dataset's ``units`` (``scale_factor`` applied).

    ``plane_group`` is the entry's block (0-based, numbered per plane). ``group``,
    the 1-based volume group (as in step_deposit), comes from the corr file
    (``corr_path``) and is absent without it.
    """
    out = {}
    corr = h5py.File(corr_path, 'r') if corr_path else None
    with h5py.File(hits_path, 'r') as f:
        e = f[entry_key(event_idx)]
        for vk in e:
            for plane in e[vk]:
                g = e[vk][plane]
                sizes = g['group_sizes'][()].astype(np.int64)
                d = {'charge': g['charge'][()] * float(g['charge'].attrs['scale_factor']),
                     'plane_group': np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)}
                if corr is not None:
                    m = corr[entry_key(event_idx)][vk][plane]['group'][()]
                    if len(m) != len(sizes):
                        raise ValueError(f'{vk}/{plane}: {len(m)} corr groups, '
                                         f'{len(sizes)} hits groups')
                    d['group'] = np.repeat(m.astype(np.int32), sizes)
                for k in g:
                    if k.startswith('group_center_'):
                        c = k[len('group_center_'):]
                        d[c] = (np.repeat(g[k][()].astype(np.int32), sizes)
                                + g[f'offset_{c}'][()])
                out[(int(vk.split('_')[1]), plane)] = d
    if corr is not None:
        corr.close()
    return out


def load_event_steps(step_deposit_path, event_idx, step_files=None):
    """The steps of one entry, per volume, joined with step_deposit.

    The step file is ``step_files[source_index]`` (default: the step
    deposit file's ``config/source_files``) and its event the entry's
    ``source_event_idx``.

    Returns a list, one dict per volume: positions_mm (N, 3), de, dx, theta,
    phi, t0_us, track_id (truth, from mctruth), charge, photons, group
    (1-based volume group), in_window, drift_shift (mm), apparent_mm (the
    readout position in the nominal frame, :func:`apparent_mm`), step_index
    (step-file row).
    """
    if step_files is None:
        with h5py.File(step_deposit_path, 'r') as f:
            step_files = [s.decode() for s in f['config/source_files'][()]]
    attrs, depo = load_step_deposit(step_deposit_path, event_idx)
    with h5py.File(step_deposit_path, 'r') as f:
        velocity_cm_us = float(f['config'].attrs['velocity_cm_us'])
        drift_direction = np.asarray(f['config'].attrs['drift_direction']).reshape(-1)
    step = load_step(step_files[int(attrs['source_index'])], int(attrs['source_event_idx']))
    volumes = []
    for v in range(int(attrs['n_volumes'])):
        d = depo[v]
        rows = d['step_index']
        volumes.append({
            'positions_mm': step['positions_mm'][rows],
            'de': step['de'][rows].astype(np.float32),
            'dx': step['dx'][rows].astype(np.float32),
            'theta': step['theta'][rows].astype(np.float32),
            'phi': step['phi'][rows].astype(np.float32),
            't0_us': (step['t'][rows] / np.float32(1000.0)).astype(np.float32),
            'track_id': step['track_id'][rows],
            'charge': d['charge'], 'photons': d['photons'], 'group': d['group'],
            'in_window': d['in_window'], 'drift_shift': d['drift_shift'],
            'step_index': rows,
        })
        volumes[-1]['apparent_mm'] = apparent_mm(
            volumes[-1]['positions_mm'], volumes[-1]['t0_us'], d['drift_shift'],
            int(drift_direction[v]), velocity_cm_us)
    return volumes


def apparent_mm(positions_mm, t0_us, drift_shift_mm, drift_direction, velocity_cm_us):
    """Where the readout put each step's charge, in the nominal drift frame
    (the hits' frame: x from the arrival time with every interaction at t = 0
    and a uniform drift at ``velocity_cm_us``; y, z where it reached the
    anode), mm: ``(x - drift_direction * v * t0, y, z) + drift_shift``, the
    drift shift being what the simulator's drift did beyond the nominal one."""
    out = np.asarray(positions_mm, dtype=np.float64) + np.asarray(drift_shift_mm, np.float64)
    out[:, 0] -= drift_direction * velocity_cm_us * 10.0 * np.asarray(t0_us, np.float64)
    return out


def group_tracks(volumes):
    """Per volume, the track_id of each group (its first row's; a group is one
    track), indexed by the 1-based group id (entry 0 unused, -1). ``volumes``
    is ``load_event_steps`` output."""
    out = []
    for vol in volumes:
        g = np.asarray(vol['group'], dtype=np.int64)
        t = np.full(int(g.max()) + 1 if len(g) else 1, -1, dtype=np.int32)
        t[g[::-1]] = np.asarray(vol['track_id'])[::-1]     # the first row wins
        out.append(t)
    return out
