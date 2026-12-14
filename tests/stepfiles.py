"""Write edep-sim step + mctruth files (format 4) for tests.

``write_job(step_path, events)``: each event a dict of Geant4-ordered columns
(``positions`` (N, 3), and optionally ``t``, ``de``, ``dx``, ``theta``, ``phi``,
``p``, ``track_id``); the step file gets them in edep-sim's step order
(``tools.loader.step_order``) without ``track_id`` / ``p``, the mctruth file
beside it ``steps/{track_id,p,step_row}`` in Geant4 order. ``dprod``: optional
``{job_id, event_id, job_event}`` arrays written as ``/dprod/events``.
Returns the ``step_row`` of each event.
"""
import h5py
import numpy as np

from tools.loader import STEP_FORMAT_VERSION, mctruth_path, step_order


def write_job(step_path, events, dprod=None):
    rows = []
    with h5py.File(step_path, 'w') as s, h5py.File(mctruth_path(step_path), 'w') as m:
        for f, role in ((s, 'step'), (m, 'mctruth')):
            f.create_group('schema').attrs.update(role=role, format_version=STEP_FORMAT_VERSION)
            f['event/geant4'] = np.zeros(len(events))
            for k, v in (dprod or {}).items():
                f[f'dprod/events/{k}'] = np.asarray(v, np.int64)
        s['schema'].attrs['step_order'] = 'position'
        for i, ev in enumerate(events):
            pos = np.asarray(ev['positions'], 'f4')
            n = len(pos)
            col = {'t': np.zeros(n, 'f4'), 'de': np.full(n, 0.5, 'f4'),
                   'dx': np.full(n, 0.3, 'f2'), 'theta': np.zeros(n, 'f2'),
                   'phi': np.zeros(n, 'f2'), 'p': np.ones(n, 'f4'),
                   'track_id': np.zeros(n, 'i4')}
            for k in col:
                if k in ev:
                    col[k] = np.asarray(ev[k], col[k].dtype)
            o = step_order(pos, col['t'], col['de'])
            row = np.empty(n, 'i4')
            row[o] = np.arange(n)
            g = s.create_group(f'entry_{i:06d}')
            g['positions'] = pos[o]
            for k in ('t', 'de', 'dx', 'theta', 'phi'):
                g[k] = col[k][o]
            ms = m.create_group(f'entry_{i:06d}/steps')
            ms['track_id'] = col['track_id']
            ms['p'] = col['p']
            ms['step_row'] = row
            rows.append(row)
    return rows
