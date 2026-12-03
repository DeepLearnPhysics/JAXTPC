"""Stage-2 summaries of run_stage1 output files (calib.stage1.summarize + the closure's truth), cached next to each file
as <file>.sum8.npy (keyed by the file's size and mtime). Missing caches are built in parallel processes."""
import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np


def cached(fp):
    """the cached summaries of fp, or None if missing or stale."""
    cp = fp[:-4] + '.sum8.npy'; st = os.stat(fp)
    if not os.path.exists(cp): return None
    S = np.load(cp, allow_pickle=True).item()
    return S['mu'] if S['key'] == (st.st_size, st.st_mtime_ns) else None


def summaries(fp, LZ):
    """{muon id: summary dict or the reason string} of one run_stage1 output (cached)."""
    S = cached(fp)
    if S is not None: return S
    cp = fp[:-4] + '.sum8.npy'; st = os.stat(fp); key = (st.st_size, st.st_mtime_ns)
    from calib.stage1 import summarize
    from threadpoolctl import threadpool_limits
    out = {}
    for i, rec in np.load(fp, allow_pickle=True).item().items():
        with threadpool_limits(1):                            # multithreaded BLAS: 779^2 Cholesky 1.1 s with 2 threads vs 0.12 s with 1 (measured)
            sm = summarize(rec['fit'], LZ)
        if not isinstance(sm, str):
            f = rec['fit']                                    # data only: image chi2 excess over the noise expectation, in sd
            sm.update(xs_sd=(f['chi2_img'] - f['exp_noise']) / np.sqrt(2 * f['npix']))
            mu = rec['mu']; sm.update(rt_end=np.stack([mu['rt'][0], mu['rt'][-1]]))   # truth: the CRT ends
            if 'p' in mu: sm.update(p=mu['p'])
        out[i] = sm
    tmp = f'{cp[:-4]}.{os.getpid()}.npy'; np.save(tmp, {'key': key, 'mu': out}); os.replace(tmp, cp)
    return out


def load_all(files, LZ, workers=None, log=print):
    """summaries of every file, in order; stale or missing caches rebuilt in parallel (one process per file)."""
    out = [cached(f) for f in files]
    todo = [f for f, S in zip(files, out) if S is None]
    if todo:
        nw = min(len(todo), workers or max(1, len(os.sched_getaffinity(0))))
        log(f'[summaries] building {len(todo)} caches with {nw} processes')
        with ProcessPoolExecutor(nw, mp_context=mp.get_context('fork')) as ex:   # numpy only in the children
            list(ex.map(summaries, todo, [LZ] * len(todo)))
    return [S if S is not None else summaries(f, LZ) for f, S in zip(files, out)]

