"""
edep-sim step files (format 3) as simulation input.

A step file has one group per event (``entry_NNNNNN``) with flat arrays, rows
track by track: positions (float32 mm), t, de, dx, theta, phi, p, track_id.

The simulation defines the groups: per volume, up to group_size consecutive steps
of one track, a new group where two steps are more than gap_threshold_mm apart
(tools.loader.compute_group_ids), numbered 1, 2, ... in each volume. They are
written to the step_deposit file as run lengths, with the step-file row of each
deposit, so no reader re-implements the rule.
"""

import h5py
import numpy as np

from production.entries import entry_key

FORMAT_VERSION = 3


def is_step_file(path):
    with h5py.File(path, 'r') as f:
        return 'schema' in f and f['schema'].attrs.get('role') in ('step', b'step')


def read_step(f, index):
    """Columns of one event; positions in mm (float32)."""
    g = f[entry_key(index)]
    out = {k: g[k][()] for k in ('t', 'de', 'dx', 'theta', 'phi', 'p', 'track_id')}
    out['positions_mm'] = g['positions'][()].astype(np.float32)
    return out


def volume_of(positions_mm, ranges_cm):
    """Volume index per row (-1 outside), as build_deposit_data assigns it."""
    pos_cm = np.asarray(positions_mm, dtype=np.float32) / 10.0
    out = np.full(len(pos_cm), -1, dtype=np.int32)
    for v, r in enumerate(ranges_cm):
        m = np.ones(len(pos_cm), dtype=bool)
        for ax in range(3):
            m &= (pos_cm[:, ax] >= r[ax][0]) & (pos_cm[:, ax] < r[ax][1])
        out[m] = v
    return out


def group_runs(group_ids):
    """Run lengths of 1-based group ids that are consecutive along the rows
    (group k is run k-1); raises if they are not."""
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


class StepFileExtractor:
    """Open step file; the counterpart of ParticleStepExtractor."""

    def __init__(self, path):
        self.file = h5py.File(path, 'r')

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def load(self, index, sim_config, group_size, gap_threshold_mm):
        """DepositData of one event (steps outside every volume are dropped)."""
        from tools.loader import build_deposit_data
        s = read_step(self.file, index)
        return build_deposit_data(
            s['positions_mm'], s['de'], s['dx'], sim_config,
            theta=s['theta'], phi=s['phi'], track_ids=s['track_id'],
            t0_us=s['t'] / np.float32(1000.0),
            group_size=group_size, gap_threshold_mm=gap_threshold_mm)
