"""
Migration tool: rewrite a format-3 production (edep-sim step/mctruth format 3,
JAXTPC format 3, the pysupera label made from them) into format 4, without
re-simulating. This is the only code that reads format 3.

    python3 -m production.migrate_f3 DATA_IN TASK DATA_OUT [--readouts wire pixel] [--n N]

DATA_IN / DATA_OUT are dprod campaign ``data/`` directories; TASK a task token
(``j000000-000004``). The task's edep-sim jobs, its JAXTPC directories and its
pysupera label files are written under DATA_OUT in the same layout; the sensor
files are copied (only their format_version changes).
``--n`` keeps only the first N entries (test subsets).

Format 3, what this reads:

* edep-sim step file: rows track by track, with ``track_id`` and ``p``;
  mctruth ``steps/`` in the same row order; schema ``format_version`` 3.
* step_deposit: rows in step-file order, ``group_runs`` (group g is run g-1 of
  consecutive rows, groups numbered in track order).
* hits: volume-level ``group_ids`` per plane (shared by the planes and with
  step_deposit), blocks sorted by group id.

What it writes, with the format-4 writers' own functions (so a migrated file
and a re-simulated one are the same; see the format-4 PR for the check):

* edep-sim: step rows in position order (``step_order``, the C++ writer's
  StepOrder), without ``track_id`` / ``p``; mctruth unchanged plus
  ``steps/track_id``, ``steps/p``, ``steps/step_row``; ``format_version`` 4.
* JAXTPC: step_deposit rows in the new step-file order with explicit groups
  (``save.step_deposit_order``) and a zero ``drift_shift`` (format 3 without
  space charge; one simulated with it is refused), hits numbered per plane
  (``save.plane_local_hits``), the corr file; sensor copied with
  ``format_version`` 4.
* pysupera label: the per-group arrays (``volume_V/*``) permuted to the new
  group numbering; everything else copied. Its ``inputs/`` still names the
  format-3 files it was made from.
"""

import argparse
import os
from types import SimpleNamespace

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from production import save
from production.entries import FORMAT_VERSION, entry_keys
from tools.loader import step_order

EDEPSIM_FORMAT_VERSION = 4
STEP_ORDER_ATTR = ("position: Morton code of the 0.01 mm cell of the float32 position "
                   "(offset 2^20 cells, 21 bits per axis, x lowest), then x, y, z, t, de; "
                   "mctruth steps/step_row maps Geant4 order to it")


# ----------------------------------------------------------------------------- stage 1

def _filter_kwargs(d):
    """create_dataset kwargs reproducing dataset d's chunks and first filter."""
    pl = d.id.get_create_plist()
    kw = {}
    if d.chunks is not None:
        kw['chunks'] = d.chunks
    if pl.get_nfilters():
        code, _flags, vals, _name = pl.get_filter(0)
        kw.update(compression=code, compression_opts=tuple(vals))
    return kw


def _new_like(g, name, data, like, units, description):
    kw = _filter_kwargs(like) if len(data) else {}
    if 'chunks' in kw and len(kw['chunks']) != np.ndim(data):
        kw['chunks'] = (min(len(data), like.chunks[0]),) + tuple(np.shape(data)[1:])
    d = g.create_dataset(name, data=data, **kw)
    d.attrs['units'] = units
    d.attrs['description'] = description
    return d


def _copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def migrate_edepsim(step_in, truth_in, step_out, truth_out, n_entries=None):
    """One edep-sim job's step + mctruth files -> position-ordered layout
    (the first ``n_entries`` entries only, for a test subset)."""
    with h5py.File(step_in, 'r') as si, h5py.File(truth_in, 'r') as ti, \
            h5py.File(step_out, 'w') as so, h5py.File(truth_out, 'w') as to:
        version = si['schema'].attrs.get('format_version')
        if version is None or int(version) != 3:
            raise ValueError(f'{step_in}: format_version {version}, not a format-3 step file')
        _copy_attrs(si, so)
        _copy_attrs(ti, to)
        for k in ti:
            if not k.startswith('entry_'):
                ti.copy(ti[k], to, k)
        for k in si:
            if not k.startswith('entry_'):
                si.copy(si[k], so, k)
        so['schema'].attrs['step_order'] = STEP_ORDER_ATTR
        for f in (so, to):
            f['schema'].attrs['format_version'] = EDEPSIM_FORMAT_VERSION
        if n_entries is not None:
            _truncate_events(so, n_entries)
            _truncate_events(to, n_entries)
        for k in entry_keys(si)[:n_entries]:
            s, m = si[k], ti[k]
            ti.copy(m, to, k)
            n = len(s['t'])
            order = step_order(s['positions'][()], s['t'][()], s['de'][()])
            row = np.empty(n, dtype=np.int32)
            row[order] = np.arange(n, dtype=np.int32)
            g = so.create_group(k)
            _copy_attrs(s, g)
            for c in s:                      # dataset order as written by edep-sim
                if c in ('track_id', 'p'):
                    continue
                d = s[c]
                g.create_dataset(c, data=d[()][order], **(_filter_kwargs(d) if n else {}))
                _copy_attrs(d, g[c])
            st = to[k]['steps']
            like = st['start_t']
            _new_like(st, 'track_id', s['track_id'][()].astype(np.int32), like, '',
                      'row of the particle table')
            _new_like(st, 'p', s['p'][()].astype(np.float32), like, 'MeV/c',
                      'momentum at the start of the step')
            _new_like(st, 'step_row', row, like, '',
                      'row of this step in the step file (the step file is in position order)')


def _truncate_events(f, n):
    """Cut the per-event tables of a test subset to its first n events."""
    for name in ('dprod/events', 'event'):
        if name not in f:
            continue
        for k, d in list(f[name].items()):
            if isinstance(d, h5py.Dataset) and d.shape and d.shape[0] > n:
                a, attrs = d[:n], dict(d.attrs)
                del f[name][k]
                f[name].create_dataset(k, data=a)
                f[name][k].attrs.update(attrs)


def step_rows(truth_path):
    """{entry: steps/step_row} of a position-ordered mctruth file."""
    with h5py.File(truth_path, 'r') as f:
        return {k: f[k]['steps']['step_row'][()].astype(np.int64) for k in entry_keys(f)}


# ----------------------------------------------------------------------------- stage 2

def _copy_nonentry(src, dst, role):
    _copy_attrs(src, dst)
    for k in src:
        if not k.startswith('entry_'):
            src.copy(src[k], dst, k)
    dst['config'].attrs['format_version'] = FORMAT_VERSION
    dst['config'].attrs['role'] = role


def _plane_index(cfg_names, plane):
    return list(cfg_names).index(plane)


def migrate_jaxtpc(paths_in, paths_out, step_row_of, n_entries=None):
    """One JAXTPC task's format-3 files -> format 4.

    paths_in: {'sensor','hits','step_deposit'}; paths_out: the same plus
    'corr'. step_row_of(job_id, job_event) -> that event's mctruth step_row.
    Returns {entry: [relabel per volume]} for the label.
    """
    relabels = {}
    with h5py.File(paths_in['step_deposit'], 'r') as di:
        if bool(di['config'].attrs.get('include_sce', False)):
            # format 3 has no drift shift, and with space charge it is not 0
            raise ValueError(f"{paths_in['step_deposit']}: simulated with space charge; "
                             f"its drift shift cannot be recovered without re-simulating")
    with h5py.File(paths_in['step_deposit'], 'r') as di, \
            h5py.File(paths_in['hits'], 'r') as hi, \
            h5py.File(paths_out['step_deposit'], 'w') as do, \
            h5py.File(paths_out['hits'], 'w') as ho, \
            h5py.File(paths_out['corr'], 'w') as co:
        _copy_nonentry(di, do, 'step_deposit')
        _copy_nonentry(hi, ho, 'hits')
        _copy_nonentry(hi, co, 'corr')
        readout = hi['config'].attrs['readout_type']
        readout = readout.decode() if isinstance(readout, bytes) else str(readout)
        n_vol = int(hi['config'].attrs['n_volumes'])
        names = tuple(tuple(('U', 'V', 'Y') if readout == 'wire' else ('Pixel',))
                      for _ in range(n_vol))
        cfg = SimpleNamespace(n_volumes=n_vol, plane_names=names, volumes=tuple(
            SimpleNamespace(readout_type=readout) for _ in range(n_vol)))
        if n_entries is not None:
            for f in (do, ho, co):
                _truncate_events(f, n_entries)
        for k in entry_keys(di)[:n_entries]:
            e, h = di[k], hi[k]
            a = dict(e.attrs)
            ev_id, src_idx = int(a['event_id']), int(a['source_event_idx'])
            ident = {x: a[x] for x in ('source_index', 'job_id', 'job_event') if x in a}
            row = step_row_of(int(a['job_id']), int(a['job_event']))
            vols, orig, inw, rl = [], [], [], []
            for v in range(int(a['n_volumes'])):
                vg = e[f'volume_{v}']
                old_rows = np.cumsum(vg['step_index'][()].astype(np.int64))
                runs = vg['group_runs'][()].astype(np.int64)
                gid = np.repeat(np.arange(1, len(runs) + 1, dtype=np.int64), runs)
                rows = row[old_rows]
                rl.append(save.step_deposit_order(rows, gid))
                vols.append(SimpleNamespace(n_actual=len(rows), group_ids=gid,
                                            charge=vg['charge'][()], photons=vg['photons'][()]))
                orig.append(rows)
                inw.append(vg['in_window'][()])
            # no space charge (checked above): the simulator's drift shift is exactly 0
            dep = SimpleNamespace(volumes=tuple(vols), original_indices=tuple(orig),
                                  in_window=tuple(inw),
                                  drift_shift=tuple(np.zeros((len(r), 3), np.float32) for r in orig))
            save.save_event_step_deposit(do, k, dep, src_idx, ev_id, ident, rl)
            hits_data, maps, unit = {}, {}, None
            for vk in h:
                v = int(vk.split('_')[1])
                for plane in h[vk]:
                    p = _plane_index(names[v], plane)
                    enc = {c: h[vk][plane][c][()] for c in h[vk][plane]}
                    unit = float(h[vk][plane]['charge'].attrs['scale_factor'])
                    hits_data[(v, p)], maps[(v, p)] = save.plane_local_hits(
                        enc, rl[v][1], ev_id, v, p)
            save.save_event_hits(ho, k, hits_data, src_idx, unit, cfg, ev_id, ident)
            save.save_event_corr(co, k, maps, src_idx, cfg, ev_id, ident)
            relabels[k] = [r[1] for r in rl]
    return relabels


def migrate_label(label_in, label_out, relabel_of, n_entries=None):
    """pysupera label file -> the new group numbering. relabel_of(job_id,
    job_event) -> [relabel per volume] (old id -> new id)."""
    with h5py.File(label_in, 'r') as li, h5py.File(label_out, 'w') as lo:
        _copy_attrs(li, lo)
        for k in li:
            if not k.startswith('entry_'):
                li.copy(li[k], lo, k)
        if n_entries is not None:
            _truncate_events(lo, n_entries)
        for k in sorted(x for x in li if x.startswith('entry_'))[:n_entries]:
            e = li[k]
            a = dict(e.attrs)
            rl = relabel_of(int(a['job_id']), int(a['job_event']))
            g = lo.create_group(k)
            _copy_attrs(e, g)
            for c in e:
                if not c.startswith('volume_'):
                    li.copy(e[c], g, c)
                    continue
                v = int(c.split('_')[1])
                vg = g.create_group(c)
                _copy_attrs(e[c], vg)
                inv = np.argsort(rl[v][1:])           # new id j+1 <- old id inv[j]+1
                for d in e[c]:
                    src = e[c][d]
                    vg.create_dataset(d, data=src[()][inv], **(_filter_kwargs(src)
                                                               if len(inv) else {}))
                    _copy_attrs(src, vg[d])


def copy_subset(src_path, dst_path, n_entries):
    """A file unchanged but cut to its first ``n_entries`` entries (test subsets
    of files whose layout does not change, e.g. sensor)."""
    with h5py.File(src_path, 'r') as si, h5py.File(dst_path, 'w') as so:
        _copy_attrs(si, so)
        for k in si:
            if not k.startswith('entry_'):
                si.copy(si[k], so, k)
        _truncate_events(so, n_entries)
        for k in sorted(x for x in si if x.startswith('entry_'))[:n_entries]:
            si.copy(si[k], so, k)


def migrate_task(data_in, task, data_out, readouts=('wire', 'pixel'), n_entries=None):
    """Migrate one task of a dprod campaign (see the module docstring).
    Returns {step: seconds} timings."""
    import re
    import shutil
    import time
    j = os.path.join
    a, b = (int(x) for x in re.fullmatch(r'j(\d{6})-(\d{6})', task).groups())
    jobs = range(a, b + 1)
    bucket = lambda path: os.path.basename(os.path.dirname(path))
    t = {}
    edep = {}
    for job in jobs:
        name = f'edepsim_j{job:06d}-{job:06d}'
        src = glob_one(j(data_in, 'edepsim', '*', f'{name}_step.h5'))
        dst = j(data_out, 'edepsim', bucket(src))
        os.makedirs(dst, exist_ok=True)
        t0 = time.time()
        migrate_edepsim(src, src[:-len('_step.h5')] + '_mctruth.h5',
                        j(dst, f'{name}_step.h5'), j(dst, f'{name}_mctruth.h5'), n_entries)
        t[f'edepsim_j{job}'] = time.time() - t0
        edep[job] = step_rows(j(dst, f'{name}_mctruth.h5'))
    row_of = lambda job, ev: edep[job][f'entry_{ev:06d}']
    for ro in readouts:
        tdir = glob_one(j(data_in, f'jaxtpc_{ro}', '*', f'jaxtpc_{ro}_{task}'))
        odir = j(data_out, f'jaxtpc_{ro}', bucket(tdir), os.path.basename(tdir))
        pin = {r: glob_one(j(tdir, r, '*.h5')) for r in ('sensor', 'hits', 'step_deposit')}
        pout = {r: j(odir, r, os.path.basename(pin[r])) for r in pin}
        pout['corr'] = j(odir, 'corr', os.path.basename(pin['hits']).replace(
            f'_hits_', '_corr_', 1))
        for p in pout.values():
            os.makedirs(os.path.dirname(p), exist_ok=True)
        t0 = time.time()
        rl = migrate_jaxtpc(pin, pout, row_of, n_entries)
        t[f'jaxtpc_{ro}'] = time.time() - t0
        # the sensor's content does not change; only its format_version does
        if n_entries is None:
            shutil.copyfile(pin['sensor'], pout['sensor'])
        else:
            copy_subset(pin['sensor'], pout['sensor'], n_entries)
        with h5py.File(pout['sensor'], 'r+') as f:
            f['config'].attrs['format_version'] = FORMAT_VERSION
        with h5py.File(pin['step_deposit'], 'r') as f:
            ids = {(int(f[k].attrs['job_id']), int(f[k].attrs['job_event'])): k for k in rl}
        sdir = glob_one(j(data_in, f'supera_{ro}', '*', f'supera_{ro}_{task}'))
        lin = glob_one(j(sdir, '*.h5'))
        lout = j(data_out, f'supera_{ro}', bucket(sdir), os.path.basename(sdir),
                 os.path.basename(lin))
        os.makedirs(os.path.dirname(lout), exist_ok=True)
        t0 = time.time()
        migrate_label(lin, lout, lambda jb, ev: rl[ids[(jb, ev)]], n_entries)
        t[f'label_{ro}'] = time.time() - t0
    return t


def glob_one(pattern):
    import glob
    p = glob.glob(pattern)
    if len(p) != 1:
        raise FileNotFoundError(f'{pattern}: {len(p)} files, expected one')
    return p[0]


def main(argv=None):
    import json
    ap = argparse.ArgumentParser(description='Migrate one format-3 task to format 4.')
    ap.add_argument('data_in')
    ap.add_argument('task')
    ap.add_argument('data_out')
    ap.add_argument('--readouts', nargs='+', default=['wire', 'pixel'])
    ap.add_argument('--n', type=int, default=None, help='first N entries only (tests)')
    a = ap.parse_args(argv)
    t = migrate_task(a.data_in, a.task, a.data_out, a.readouts, a.n)
    print(json.dumps({k: round(v, 1) for k, v in t.items()}))


if __name__ == '__main__':
    main()
