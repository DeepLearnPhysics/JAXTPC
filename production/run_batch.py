"""
Batch simulation of edep-sim step files into one sensor/hits/step_deposit/corr file set.

The events of all inputs, in input order, go into
    {outdir}/sensor/{dataset}_sensor_{NAME}.h5         sparse thresholded readout
    {outdir}/hits/{dataset}_hits_{NAME}.h5             per-group charge at sensor cells
    {outdir}/step_deposit/{dataset}_step_deposit_{NAME}.h5
                                                       per-step charge, photons, groups
    {outdir}/corr/{dataset}_corr_{NAME}.h5             truth only: plane-local hits
                                                       group -> volume group
with NAME = --merge-output. Events are entries entry_NNNNNN; what each entry is
(input file, event ids) is in its attributes, see production/entries.py.
See docs/production/data-formats.md for the schema and README.md for the
threading architecture.

Usage (from project root):
    python3 production/run_batch.py --data step.h5 --merge-output run0 \\
        --config config/cubic_wireplane_config.yaml \\
        --production-config config/production_cubic_wireplane_config.yaml
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import time
import gc
import threading
import queue
from collections import defaultdict

# Per-event save-phase profiling (off by default). Enable with
# JAXTPC_PROFILE_SAVE=1 to print encode / lockwait / write times from every
# save worker.
_PROFILE_SAVE = os.environ.get('JAXTPC_PROFILE_SAVE') == '1'

# Add project root to path so tools/ is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import jax
import numpy as np

from tools.simulation import DetectorSimulator
from tools.config import create_track_hits_config
from tools.geometry import generate_detector
from tools.loader import StepFile
from tools.output import to_sparse
from tools.errors import CapacityOverflow

from production.save import (
    input_file_record, write_input_files, set_codec,
    encode_hits, plane_pedestals, save_event_hits, select_hits, save_event_sensor,
    save_event_step_deposit, save_event_corr, event_relabels, plane_local_hits,
    write_config3, write_skipped,
)
from production.entries import entry_key

sys.stdout.reconfigure(line_buffering=True)


def _get_git_info():
    """Get repo URL, commit hash, and dirty status from git."""
    def _run(cmd):
        try:
            return subprocess.check_output(
                cmd, stderr=subprocess.DEVNULL, cwd=os.path.dirname(__file__)
            ).decode().strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    repo = _run(['git', 'remote', 'get-url', 'origin'])
    commit = _run(['git', 'rev-parse', 'HEAD'])
    dirty_output = _run(['git', 'status', '--porcelain'])
    dirty = dirty_output is not None and len(dirty_output) > 0
    return repo, commit, dirty


def _read_dprod_ids(data_path, n_events):
    """The event identity a dprod production attached to an edep-sim file.

    ``/dprod/events/{job_id,event_id,job_event}``, one row per event in file
    order; event_id is unique within the production campaign.  Returns a dict
    of arrays, or None if the file has no /dprod/events.
    """
    with h5py.File(data_path, 'r') as f:
        g = f.get('dprod/events')
        if g is None:
            return None
        ids = {k: g[k][:] for k in ('job_id', 'event_id', 'job_event')}
    for k, v in ids.items():
        if len(v) != n_events:
            raise ValueError(f'{data_path}: /dprod/events/{k} has {len(v)} rows '
                             f'but the file has {n_events} events')
    return ids


def _resolve_source_files(paths_arg):
    """Expand paths (files, dirs, globs) into .h5 files, in the order given,
    without repeats."""
    out = []
    for p in paths_arg:
        if os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, '*.h5'))))
        elif any(c in p for c in '*?['):
            out.extend(sorted(glob.glob(p)))
        else:
            out.append(p)
    return list(dict.fromkeys(out))


def _block(signals):
    """Wait for every device array of a process_event signal dict."""
    for a in signals.values():
        if isinstance(a, dict):
            for arr in a.values():
                jax.block_until_ready(arr)
        elif isinstance(a, tuple):
            jax.block_until_ready(a[0])
        else:
            jax.block_until_ready(a)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Batch TPC simulation of step files')
    parser.add_argument('--data', nargs='+', required=True,
                        help='Input step file(s), directory(ies), or glob(s), '
                             'processed in order into one output file set.')
    parser.add_argument('--merge-output', metavar='NAME', required=True,
                        help='Output name: {outdir}/{sensor,hits,step_deposit}/'
                             '{dataset}_{role}_NAME.h5')
    parser.add_argument('--config', default='config/cubic_wireplane_config.yaml')
    parser.add_argument('--dataset', default='sim', help='Dataset name for output files')
    parser.add_argument('--outdir', default='.', help='Output directory')
    parser.add_argument('--events', type=int, default=None,
                        help='Events per input (default: all)')
    parser.add_argument('--threshold-adc', type=float, default=2.0,
                        help='Sensor threshold, |value| >= t is stored (default 2.0). '
                             'Wire: ADC; pixel: the pixel value unit (config pixel_units).')
    # Physics toggles (default: noise OFF, electronics OFF, digitization ON)
    parser.add_argument('--intrinsic', action='store_true', help='Enable intrinsic (electronics) noise')
    parser.add_argument('--coherent', action='store_true', help='Enable coherent noise (per-group)')
    parser.add_argument('--electronics', action='store_true', help='Enable electronics response')
    parser.add_argument('--no-digitize', action='store_true', help='Disable ADC digitization')
    parser.add_argument('--max-keys', type=int, default=4_000_000,
                        help='Max unique hits for track labeling (default: 4M)')
    parser.add_argument('--hits-chunk', type=int, default=25_000,
                        help='Deposits per track-hits fori_loop chunk (must divide total-pad)')
    parser.add_argument('--inter-thresh', type=float, default=1.0,
                        help='Track hits in-JIT pruning threshold. Units depend on '
                             'readout: ENC for wire (kernel is dimensionless pre-electronics), '
                             'the pixel value unit for pixel. Default: 1.0.')
    # Box (group-as-bucket) track-hits path is the default; --no-box uses the
    # sort-merge path. Per-group box dims are derived by the simulator.
    parser.add_argument('--no-box', action='store_true',
                        help='Use the sort-merge track-hits path instead of the box path')
    parser.add_argument('--maxg', type=int, default=200_000,
                        help='Box path: max group-bucket capacity per event-volume')
    parser.add_argument('--maxg-medium', type=int, default=None,
                        help='Tiered mode: medium-tier maxg (e.g. 180000). When set, '
                             'builds two simulators and routes per-event on n_groups. '
                             'Events with max(n_groups) <= this use the faster medium '
                             'sim; the rest use --maxg.')
    parser.add_argument('--sce', default=None, help='Path to SCE HDF5 map for E-field distortions')
    # Grouping
    parser.add_argument('--group-size', type=int, default=5)
    parser.add_argument('--gap-threshold', type=float, default=5.0,
                        help='Gap threshold in mm for group splitting')
    parser.add_argument('--hits-threshold', type=float, default=None,
                        help='Hits charge threshold (production config key: '
                             'hits_threshold); required here or in --production-config. '
                             'Units: ENC for wire, the pixel value unit for pixel. Also '
                             'sets the stored charge unit (hits_threshold/16). Which '
                             'entries are stored: save.select_hits.')
    parser.add_argument('--total-pad', type=int, default=500_000)
    parser.add_argument('--response-chunk', type=int, default=50_000,
                        help='Deposits per fori_loop batch (must divide total-pad)')
    parser.add_argument('--bucketed', action='store_true',
                        help='Use bucketed accumulation (wire readout)')
    parser.add_argument('--max-buckets', type=int, default=1000,
                        help='Max active buckets per plane (bucketed mode)')
    parser.add_argument('--workers', type=int, default=2,
                        help='Number of save worker threads (0=serial, default: 2)')
    parser.add_argument('--read-workers', type=int, default=1,
                        help='Parallel reader/prefetch threads, each with its own '
                             'file handle, splitting events round-robin. >1 keeps '
                             'load (HDF5 read + build_deposit_data grouping) off the '
                             'critical path so the loop stays sim-bound on dense data.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--codec', default='blosc-zstd',
                        help='Output compression codec: gzip, gzip-1, lzf, '
                             'lz4, zstd, blosc-lz4, blosc-lz4hc, blosc-zstd (default). '
                             'Non-gzip needs hdf5plugin (read + write).')
    parser.add_argument('--production-config', default=None,
                        help='Load optimized params from profiler config YAML')
    parser.add_argument('--production-version', default=None,
                        help='Production version string recorded in the output config')
    parser.add_argument('--event-id-offset', type=int, default=0,
                        help='Inputs without /dprod/events: event_id is the '
                             'event\'s running index over all inputs plus this '
                             'offset (default 0)')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9._-]+', args.merge_output):
        parser.error('--merge-output NAME: letters, digits, ".", "_" and "-" only')

    # Production config fills any field NOT explicitly given on the CLI. Precedence:
    # explicit CLI args > production config > argparse defaults. `explicit` is the
    # set of arg dests the user actually typed (matched against sys.argv).
    explicit = {a.dest for a in parser._actions
                if any(opt in sys.argv[1:] for opt in a.option_strings)}
    if args.production_config:
        from profiler.production_config import load_config, apply_to_args
        prod_cfg = load_config(args.production_config)
        made_for = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                prod_cfg['detector_config'])
        if not os.path.samefile(made_for, args.config):
            raise SystemExit(f'ERROR: {args.production_config} was made for '
                             f'{prod_cfg["detector_config"]}, not {args.config}')
        apply_to_args(args, prod_cfg, explicit)
        print(f'  Loaded production config: {args.production_config}')
    if args.hits_threshold is None or not args.hits_threshold > 0:
        raise SystemExit('ERROR: --hits-threshold (or hits_threshold in the production '
                         'config) must be > 0: it is the hits cut and sets the charge unit')

    # Output compression codec; a missing backend raises (see save.set_codec).
    set_codec(args.codec)

    threshold_adc = args.threshold_adc
    hits_threshold = args.hits_threshold
    unit = hits_threshold / 16.0       # stored hits charge unit (scale_factor)
    dataset_name = args.dataset
    name = args.merge_output

    source_files = _resolve_source_files(args.data)
    if not source_files:
        raise SystemExit(f'ERROR: no input files found from: {args.data}')

    roles = ('sensor', 'hits', 'step_deposit', 'corr')
    paths = {r: os.path.join(args.outdir, r, f'{dataset_name}_{r}_{name}.h5') for r in roles}
    logs_dir = os.path.join(args.outdir, 'logs')
    for d in [os.path.dirname(p) for p in paths.values()] + [logs_dir]:
        os.makedirs(d, exist_ok=True)
    summary_path = os.path.join(logs_dir, f'summary_{name}.txt')

    def _track_config(maxg, box):
        return create_track_hits_config(
            max_keys=args.max_keys, hits_chunk_size=args.hits_chunk,
            inter_thresh=args.inter_thresh, box_enabled=box, maxg=maxg)

    detector_config = generate_detector(args.config)

    def _build_sim(tc):
        return DetectorSimulator(
            detector_config,
            track_config=tc,
            total_pad=args.total_pad,
            response_chunk_size=args.response_chunk,
            use_bucketed=args.bucketed,
            max_active_buckets=args.max_buckets,
            include_intrinsic_noise=args.intrinsic,
            include_coherent_noise=args.coherent,
            include_electronics=args.electronics,
            include_track_hits=True,
            include_digitize=not args.no_digitize,
            include_electric_dist=args.sce is not None,
            electric_dist_path=args.sce,
            group_size=args.group_size,
            gap_threshold_mm=args.gap_threshold,
        )

    use_tiered = args.maxg_medium is not None and not args.no_box
    t_create = time.time()
    sim_high = _build_sim(_track_config(args.maxg, not args.no_box))
    sim_medium = _build_sim(_track_config(args.maxg_medium, True)) if use_tiered else None
    simulator = sim_medium or sim_high
    t_create = time.time() - t_create

    cfg = simulator.config
    params = simulator.default_sim_params
    dig_config = getattr(simulator, 'digitization_config', None)
    pedestals = plane_pedestals(cfg, dig_config)
    readout_type = cfg.volumes[0].readout_type

    # Pixel hits keep each sensor cell's largest entry even below hits_threshold
    # (save.select_hits). Every entry has |q| > inter_thresh, so it stores a
    # nonzero charge in units of hits_threshold/16 if this holds.
    if readout_type == 'pixel' and args.inter_thresh < hits_threshold / 32:
        raise SystemExit('ERROR: pixel readout needs --inter-thresh >= '
                         '--hits-threshold / 32 (the stored charge unit is '
                         'hits_threshold / 16)')

    print('=' * 60)
    print(' JAXTPC Batch Simulation')
    print('=' * 60)
    print(f'  Sources:       {len(source_files)}')
    print(f'  Dataset:       {dataset_name}')
    print(f'  Output:        {name}')
    print(f'  Readout:       {readout_type}')
    print(f'  Threshold:     {threshold_adc}')
    print(f'  Hits thresh.:  {hits_threshold}')
    print(f'  Intrinsic:     {"ON" if args.intrinsic else "OFF"}')
    print(f'  Coherent:      {"ON" if args.coherent else "OFF"}')
    print(f'  Electronics:   {"ON" if args.electronics else "OFF"}')
    print(f'  Digitization:  {"OFF" if args.no_digitize else "ON"}')
    print(f'  SCE:           {args.sce or "OFF"}')
    print(f'  Group size:    {args.group_size}')
    print(f'  Total pad:     {args.total_pad:,}')
    print(f'  Bucketed:      {"ON (max_buckets=" + str(args.max_buckets) + ")" if args.bucketed else "OFF"}')
    if args.no_box:
        print('  Track hits:    sort-merge')
    elif use_tiered:
        print(f'  Track hits:    box TIERED (medium={args.maxg_medium:,}, high={args.maxg:,})')
    else:
        print(f'  Track hits:    box (maxg={args.maxg:,})')
    print(f'  Workers:       {args.workers} {"(serial)" if args.workers == 0 else "(threaded)"}')
    print(f'  Device:        {jax.devices()[0]}')
    print(f'  Output base:   {args.outdir}/')
    print(f'\n  Simulator creation: {t_create:.1f}s')

    t_warmup = time.time()
    simulator.warm_up()
    if use_tiered:
        sim_high.warm_up()
    print(f'  JIT warmup:        {time.time() - t_warmup:.1f}s'
          f'{" (2 tiers)" if use_tiered else ""}')

    # ---- Real-data warmup (first event of the first input) ----
    print("  Real-data warmup...", end='', flush=True)
    t0 = time.time()
    try:
        with StepFile(source_files[0]) as ex:
            warmup_dep = ex.load(0, cfg, args.group_size, args.gap_threshold)
        warmup_r, _, warmup_dep = simulator.process_event(warmup_dep, key=jax.random.PRNGKey(0))
        _block(warmup_r)
        del warmup_r, warmup_dep
    except CapacityOverflow as e:
        print(f'\n  Warmup event hit a limit: {str(e)[:140]}')
        print('  Continuing — affected events will be skipped and listed in skipped/.')
    gc.collect()
    print(f" {time.time() - t0:.1f}s\n")

    # ---- Batch timestamp + git provenance ----
    # path and sha256 of the data files the simulator loaded, in every output
    input_record = input_file_record(simulator.input_files)
    batch_timestamp = int(time.time())
    batch_ts_str = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(batch_timestamp))

    git_repo, git_commit, git_dirty = _get_git_info()
    git_info = {}
    if git_repo:
        git_info['git_repo'] = git_repo
    if git_commit:
        git_info['git_commit'] = git_commit
    git_info['git_dirty'] = git_dirty

    print(f'  Batch time:    {batch_timestamp} ({batch_ts_str} UTC)')
    print(f'  Git commit:    {git_commit[:12] if git_commit else "unknown"}'
          f'{"  (dirty)" if git_dirty else ""}')

    key = jax.random.PRNGKey(args.seed)
    total_start = time.time()
    num_workers = args.workers
    # One lock per output file, taken in a fixed order and one at a time, so
    # workers write different files in parallel without deadlock.
    locks = (threading.Lock(), threading.Lock(), threading.Lock(), threading.Lock())

    def save_one_event(files, item):
        """Encode and write one event (sensor, hits, step_deposit, corr). Thread-safe."""
        (event_key, response_payload, track_hits_raw, deposits,
         source_idx, ev_id, entry_attrs) = item
        f_sensor, f_hits, f_depo, f_corr = files
        if _PROFILE_SAVE:
            _tid = threading.get_ident() & 0xFFFF
            _t_enter = _t0 = time.time()
        # to_sparse runs here (off the main thread), pulling the device result
        # to host and thresholding it.
        _sparse = to_sparse(response_payload, cfg, threshold_adc=threshold_adc)
        response_np = {k: {fk: np.asarray(fv) for fk, fv in v.items()}
                       for k, v in _sparse.items()}
        if _PROFILE_SAVE:
            _t_post = time.time() - _t0; _t0 = time.time()

        # numpy, GIL-free: runs in parallel across workers
        hits_data = {}
        for plane_key, raw in track_hits_raw.items():
            hits_data[plane_key] = encode_hits(
                *select_hits(raw, cfg.volumes[plane_key[0]], cfg.num_time_steps,
                              _sparse.get(plane_key), hits_threshold), unit)
        # step_deposit order and volume group numbering, then plane-local hits
        relabels = event_relabels(deposits)
        corr_maps = {}
        for (v, p), enc in list(hits_data.items()):
            hits_data[(v, p)], corr_maps[(v, p)] = plane_local_hits(
                enc, relabels[v][1], ev_id, v, p)
        if _PROFILE_SAVE:
            _t_enc = time.time() - _t0

        writes = (
            lambda: save_event_sensor(f_sensor, event_key, response_np, source_idx,
                                      cfg, pedestals, ev_id, entry_attrs),
            lambda: save_event_hits(f_hits, event_key, hits_data, source_idx,
                                    unit, cfg, ev_id, entry_attrs),
            lambda: save_event_step_deposit(f_depo, event_key, deposits, source_idx,
                                            ev_id, entry_attrs, relabels),
            lambda: save_event_corr(f_corr, event_key, corr_maps, source_idx, cfg,
                                    ev_id, entry_attrs),
        )
        lock_wait, write_time = [], []
        for lock, write in zip(locks, writes):
            t0 = time.time()
            with lock:
                t1 = time.time()
                write()
            lock_wait.append(t1 - t0)
            write_time.append(time.time() - t1)

        if _PROFILE_SAVE:
            print(f'    [SAVE W{_tid:04x}] {event_key}  post={_t_post:.2f}s  '
                  f'enc={_t_enc:.2f}s  lockwait={sum(lock_wait):.2f}s  '
                  f'sen={write_time[0]:.2f}s hits={write_time[1]:.2f}s '
                  f'depo={write_time[2]:.2f}s  '
                  f'total={time.time() - _t_enter:.2f}s', flush=True)

    # The first exception of any save worker. A worker that fails keeps
    # draining the queue (without saving) so the main thread never blocks on
    # it; the main thread raises the error after its next enqueue or at the end.
    save_errors = []
    abort_saves = threading.Event()

    def save_worker(files, save_queue):
        """Worker thread: pull items from queue, encode + save."""
        while True:
            item = save_queue.get()
            try:
                if item is None:
                    return
                if not abort_saves.is_set():
                    save_one_event(files, item)
            except BaseException as exc:
                save_errors.append(exc)
                abort_saves.set()
            finally:
                save_queue.task_done()

    def _raise_save_error():
        if save_errors:
            raise RuntimeError(f'save worker failed: {save_errors[0]!r}') \
                from save_errors[0]

    total_processed = 0
    total_skipped = 0
    tier_medium_count = 0
    tier_high_count = 0
    by_error = defaultdict(int)
    # (entry, event_id, job_id, job_event, reason, detail) of each skipped event
    skipped_rows = []

    def _prepare_source(src_pos, source_path):
        """Event count and ids of one input file."""
        with StepFile(source_path) as ex:
            total_events = ex.n_events
        num_events = min(args.events, total_events) if args.events else total_events
        # A dprod input names every event itself: copy its ids, derive nothing.
        return {'pos': src_pos, 'path': source_path,
                'total_events': total_events, 'num_events': num_events,
                'dprod_ids': _read_dprod_ids(source_path, total_events)}

    def _identity(src, idx, entry_index):
        """(event_id, further entry attributes) of event *idx* of input *src*,
        written as entry *entry_index*: the ids from /dprod/events, else the
        running index over all inputs plus --event-id-offset."""
        attrs = {'source_index': src['pos']}
        ids = src['dprod_ids']
        if ids is not None:
            attrs['job_id'] = int(ids['job_id'][idx])
            attrs['job_event'] = int(ids['job_event'][idx])
            return int(ids['event_id'][idx]), attrs
        return args.event_id_offset + entry_index, attrs

    def _run_events(src, entry_base, files, save_queue):
        """Simulate the events of input *src* and hand them to the savers.
        Event idx becomes entry ``entry_base + idx``."""
        source_path = src['path']
        n_in_file = src['num_events']

        # ── reader prefetch (parallel) ──────────────────
        # N reader threads, each with its OWN extractor (h5py handle), split
        # events round-robin. The heavy part (build_deposit_data grouping) is
        # numpy and releases the GIL, so readers parallelize.
        # A load that fails is handed to the main thread as the event's item
        # (CapacityOverflow skips it, anything else fails the run); a reader
        # that fails outside a load sends (None, exc). Every reader ends with
        # None, and stops once the main thread sets stop_read.
        n_read = max(1, args.read_workers)
        read_q = queue.Queue(maxsize=n_read + 2)
        stop_read = threading.Event()

        def _offer(x):
            while not stop_read.is_set():
                try:
                    read_q.put(x, timeout=0.5)
                    return True
                except queue.Full:
                    pass
            return False

        def _reader(rank):
            try:
                with StepFile(source_path) as ex:
                    for r_idx in range(rank, n_in_file, n_read):
                        try:
                            t0 = time.time()
                            d = ex.load(r_idx, cfg, args.group_size, args.gap_threshold)
                            item = (r_idx, d, time.time() - t0)
                        except Exception as exc:
                            item = (r_idx, exc, 0.0)
                        if not _offer(item):
                            return
            except BaseException as exc:
                _offer((None, exc, 0.0))
            finally:
                _offer(None)

        reader_threads = [threading.Thread(target=_reader, args=(rk,), daemon=True)
                          for rk in range(n_read)]
        for rt in reader_threads:
            rt.start()

        try:
            _consume_events(src, entry_base, files, save_queue, read_q, n_read)
        finally:
            stop_read.set()
            for rt in reader_threads:
                rt.join(timeout=60)

    def _consume_events(src, entry_base, files, save_queue, read_q, n_read):
        """Main-thread loop of _run_events: simulate each event the readers
        deliver; skip it on CapacityOverflow, raise anything else."""
        nonlocal total_processed, total_skipped, tier_medium_count, tier_high_count
        n_in_file = src['num_events']
        n_readers_done = 0
        while True:
            t_wait = time.time()
            item = read_q.get()
            t_wait = time.time() - t_wait
            if item is None:
                n_readers_done += 1
                if n_readers_done >= n_read:
                    break
                continue
            idx, deposits_or_exc, t_load_work = item
            if idx is None:
                raise RuntimeError(f'reader of {src["path"]} failed: '
                                   f'{deposits_or_exc!r}') from deposits_or_exc
            event_key = entry_key(entry_base + idx)
            event_id, entry_attrs = _identity(src, idx, entry_base + idx)
            # the event's noise depends only on (--seed, event id), not on the
            # order the events are read or on how they are grouped into jobs
            subkey = jax.random.fold_in(key, event_id)

            n_deposits = -1
            try:
                if isinstance(deposits_or_exc, Exception):
                    raise deposits_or_exc
                deposits = deposits_or_exc
                n_deposits = sum(v.n_actual for v in deposits.volumes)

                if use_tiered:
                    max_ng = max(len(g2t) for g2t in deposits.group_to_track)
                    high = max_ng > args.maxg_medium
                    active_sim = sim_high if high else sim_medium
                    tier_label = 'H' if high else 'M'
                else:
                    active_sim = simulator
                    tier_label = ''

                t_sim = time.time()
                response_signals, track_hits, deposits = \
                    active_sim.process_event(deposits, key=subkey)
                # block here = per-event sync; the next sim
                # then waits behind the workers' transfers.
                _block(response_signals)
                t_sim = time.time() - t_sim

                # Hand off the raw device result; the workers do
                # to_sparse (the dense host pull) off the main thread.
                item = (event_key, response_signals, track_hits,
                        deposits, idx, event_id, entry_attrs)

                t_save = time.time()
                if num_workers > 0:
                    save_queue.put(item)
                else:
                    save_one_event(files, item)
                t_save = time.time() - t_save

                _tier_str = f'  [{tier_label}]' if tier_label else ''
                print(f'    [{idx+1:3d}/{n_in_file}] '
                      f'event {idx:6d}  {n_deposits:6,} deps  '
                      f'wait={t_wait:.2f}s (load_work={t_load_work:.2f}s)  '
                      f'sim={t_sim:.2f}s  '
                      f'save={t_save:.2f}s  '
                      f'total={t_wait + t_sim + t_save:.1f}s{_tier_str}')
                total_processed += 1
                if tier_label == 'M':
                    tier_medium_count += 1
                elif tier_label == 'H':
                    tier_high_count += 1

                del response_signals

            except CapacityOverflow as e:
                by_error[e.reason] += 1
                total_skipped += 1
                skipped_rows.append((
                    entry_base + idx, event_id, entry_attrs.get('job_id', -1),
                    entry_attrs.get('job_event', -1), e.reason, str(e)[:500]))
                print(f'    [SKIP {idx:6d}] {e.reason}: {str(e)[:140]}')
            _raise_save_error()

            # Per-event gc.collect() starves the GPU (full heap scan, growing
            # over the run). Amortize it: collect every 50 events.
            if (idx + 1) % 50 == 0:
                gc.collect()

    srcs = [_prepare_source(i, p) for i, p in enumerate(source_files)]
    with_ids = {s['dprod_ids'] is not None for s in srcs}
    if len(with_ids) > 1:
        raise SystemExit('ERROR: some inputs carry /dprod/events and some do not')
    if with_ids == {True} and args.event_id_offset:
        raise SystemExit('ERROR: --event-id-offset applies only to inputs '
                         'without /dprod/events')
    n_total = sum(s['num_events'] for s in srcs)
    print(f'  Output:        {len(srcs)} input(s), {n_total} events -> '
          f'{os.path.basename(paths["sensor"])} (+ hits, step_deposit, corr)')

    provenance = {'production_version': args.production_version,
                  'batch_timestamp': batch_timestamp, 'git_info': git_info}
    thr = dict(sensor=threshold_adc, hits=hits_threshold,
               inter=args.inter_thresh, sce=args.sce)
    grp = dict(group_size=args.group_size, gap_threshold_mm=args.gap_threshold)
    with open(args.config) as fy:
        det_yaml = fy.read()

    files = []
    save_queue, workers = None, []
    finished = False
    try:
        for r in roles:
            fo = h5py.File(paths[r], 'w')
            files.append(fo)
            write_config3(fo, r, cfg, params, simulator.recomb_model, dataset_name,
                          source_files, n_total, thr, grp, det_yaml,
                          digitization_config=dig_config, provenance=provenance,
                          pixel_units=simulator.pixel_units)
            write_input_files(fo, input_record)

        if num_workers > 0:
            save_queue = queue.Queue(maxsize=num_workers + 2)
            workers = [threading.Thread(target=save_worker, args=(files, save_queue),
                                        daemon=True) for _ in range(num_workers)]
            for t in workers:
                t.start()
        entry_base = 0
        for src in srcs:
            print('#' * 60)
            print(f' Source {src["pos"] + 1}/{len(srcs)}: {src["path"]}')
            print('#' * 60)
            print(f'  Events:        {src["num_events"]}/{src["total_events"]}'
                  f'{" (ids from /dprod/events)" if src["dprod_ids"] is not None else ""}')
            print(f'  Entries:       {entry_base}–{entry_base + src["num_events"] - 1}')
            _run_events(src, entry_base, files, save_queue)
            entry_base += src['num_events']
        finished = True
    finally:
        # On failure, workers drop what is still queued; either way each one
        # takes a sentinel and exits (a failed worker keeps draining).
        if not finished:
            abort_saves.set()
        for _ in workers:
            try:
                save_queue.put(None, timeout=None if finished else 300)
            except queue.Full:
                break
        for t in workers:
            t.join(timeout=None if finished else 300)
        try:
            if finished:
                _raise_save_error()
                for lock, fo in zip(locks, files):
                    with lock:
                        write_skipped(fo, skipped_rows)
        finally:
            for fo in files:
                fo.close()
    print('  → ' + ', '.join(f'{r}: {os.path.getsize(p) / 2**20:.1f} MB'
                             for r, p in paths.items()))

    total_elapsed = time.time() - total_start

    # ---- Final summary ----
    print('=' * 60)
    print(f'  Done in {total_elapsed:.1f}s')
    print(f'  Sources:          {len(source_files)}')
    print(f'  Events processed: {total_processed}')
    print(f'  Events skipped:   {total_skipped}')
    if use_tiered:
        print(f'  Tier medium:      {tier_medium_count}')
        print(f'  Tier high:        {tier_high_count}')
    for err_type, n in sorted(by_error.items()):
        print(f'    {err_type}: {n}')
    if total_processed > 0:
        print(f'  Average:          {total_elapsed/total_processed:.2f}s/event')
    print('=' * 60)

    with open(summary_path, 'w') as f:
        f.write(f'output={name}\n')
        f.write(f'sources={len(source_files)}\n')
        f.write(f'events_processed={total_processed}\n')
        f.write(f'events_skipped={total_skipped}\n')
        for err_type, n in sorted(by_error.items()):
            f.write(f'skipped_{err_type}={n}\n')
        f.write(f'elapsed_sec={total_elapsed:.1f}\n')
        f.write(f'batch_timestamp={batch_timestamp}\n')
    print(f'  Summary: {summary_path}')


if __name__ == '__main__':
    main()
