"""
Rewrite format-3 production files into the position-ordered layout (format 4),
the transform the new writers apply, without re-simulating.

    python3 -m production.migrate_f3 edepsim STEP_IN MCTRUTH_IN STEP_OUT MCTRUTH_OUT
    python3 -m production.migrate_f3 jaxtpc  ROLE_DIR_IN OUT_DIR MCTRUTH_NEW... [--label IN OUT]

edep-sim (stage 1): step rows go to position order (``step_order``, the C++
writer's StepOrder), ``track_id`` and ``p`` move to mctruth ``steps/``, which
gains ``step_row`` (the step-file row of each Geant4-ordered step). mctruth is
otherwise copied unchanged.

JAXTPC (stage 2): step_deposit rows follow the new step file, with explicit
volume groups (``save.step_deposit_order``); hits are numbered per plane
(``save.plane_local_hits``); corr is written; sensor is unchanged. The
pysupera label's per-group arrays are permuted to the new group numbering.

Everything here calls the writers' own functions, so a migrated file and a
re-simulated one are the same by construction (checked in production by
comparing them on one task).
"""

import argparse
import os
from types import SimpleNamespace

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from production import save
from production.entries import FORMAT_VERSION, entry_keys

GRID_MM = 0.01          # the mctruth cell grid (edep-sim kGrid)
STEP_ORDER_ATTR = ("position: Morton code of the 0.01 mm cell of the float32 position "
                   "(offset 2^20 cells, 21 bits per axis, x lowest), then x, y, z, t, de; "
                   "mctruth steps/step_row maps Geant4 order to it")


# ----------------------------------------------------------------------------- stage 1

def step_order(positions, t, de):
    """The step-file order (indices into Geant4-ordered rows) of the C++
    writer: Morton code of the 0.01 mm cell of the float32 position (offset
    2^20, clamped to 21 bits per axis, x in the lowest bit), then x, y, z, t,
    de, then the Geant4 row."""
    pos = np.asarray(positions, np.float32)
    n = len(pos)
    code = np.zeros(n, dtype=np.uint64)
    for k in range(3):
        c = np.floor(pos[:, k].astype(np.float64) / GRID_MM) + 1048576.0
        c = np.clip(c, 0.0, 2097151.0).astype(np.uint64)
        code |= save._spread3(c) << np.uint64(k)
    return np.lexsort((np.arange(n), np.asarray(de, np.float32), np.asarray(t, np.float32),
                       pos[:, 2], pos[:, 1], pos[:, 0], code))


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
        if 'step_order' in si['schema'].attrs:
            raise ValueError(f'{step_in} is already position-ordered')
        _copy_attrs(si, so)
        _copy_attrs(ti, to)
        for k in ti:
            if not k.startswith('entry_'):
                ti.copy(ti[k], to, k)
        for k in si:
            if not k.startswith('entry_'):
                si.copy(si[k], so, k)
        so['schema'].attrs['step_order'] = STEP_ORDER_ATTR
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
            dep = SimpleNamespace(volumes=tuple(vols), original_indices=tuple(orig),
                                  in_window=tuple(inw))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest='what', required=True)
    a = sub.add_parser('edepsim')
    a.add_argument('step_in'); a.add_argument('truth_in')
    a.add_argument('step_out'); a.add_argument('truth_out')
    args = ap.parse_args(argv)
    if args.what == 'edepsim':
        migrate_edepsim(args.step_in, args.truth_in, args.step_out, args.truth_out)


if __name__ == '__main__':
    main()
