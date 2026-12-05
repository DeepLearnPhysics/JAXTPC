"""Stage-2 summaries of run_stage1 output files (calib.stage1.summarize + the closure's truth), cached next to each file
as <file>.sum9.npy (keyed by the file's size and mtime). Missing caches are built in parallel threads (summarize's
charge goes through the simulator's recombination, JAX, which a forked process cannot use; its linear algebra is
numpy, which releases the GIL)."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SUFFIX = '.sum9.npy'


def cached(fp):
    """the cached summaries of fp, or None if missing or stale."""
    cp = fp[:-4] + SUFFIX; st = os.stat(fp)
    if not os.path.exists(cp): return None
    S = np.load(cp, allow_pickle=True).item()
    return S['mu'] if S['key'] == (st.st_size, st.st_mtime_ns) else None


def summaries(fp, frame, rp, E0):
    """{muon id: summary dict or the reason string} of one run_stage1 output (cached). frame, rp, E0: calib.stage1.summarize's."""
    S = cached(fp)
    if S is not None: return S
    cp = fp[:-4] + SUFFIX; st = os.stat(fp); key = (st.st_size, st.st_mtime_ns)
    from calib.stage1 import summarize
    out = {}
    for i, rec in np.load(fp, allow_pickle=True).item().items():
        sm = summarize(rec['fit'], frame, rp, E0)
        if not isinstance(sm, str):
            f = rec['fit']                                    # data only: image chi2 excess over the noise expectation, in sd
            sm.update(xs_sd=(f['chi2_img'] - f['exp_noise']) / np.sqrt(2 * f['npix']))
            mu = rec['mu']; sm.update(rt_end=np.stack([mu['rt'][0], mu['rt'][-1]]))   # truth: the CRT ends
            if 'p' in mu: sm.update(p=mu['p'])
        out[i] = sm
    tmp = f'{cp[:-4]}.{os.getpid()}.{id(out)}.npy'; np.save(tmp, {'key': key, 'mu': out}); os.replace(tmp, cp)
    return out


def load_all(files, frame, rp, E0, workers=None, log=print):
    """summaries of every file, in order; stale or missing caches rebuilt in parallel (one thread per file, single-threaded
    BLAS: a 779^2 Cholesky took 1.1 s with 2 BLAS threads vs 0.12 s with 1, measured)."""
    from threadpoolctl import threadpool_limits
    out = [cached(f) for f in files]
    todo = [f for f, S in zip(files, out) if S is None]
    if todo:
        nw = min(len(todo), workers or max(1, len(os.sched_getaffinity(0))))
        log(f'[summaries] building {len(todo)} caches with {nw} threads')
        with threadpool_limits(1), ThreadPoolExecutor(nw) as ex:
            built = dict(zip(todo, ex.map(lambda f: summaries(f, frame, rp, E0), todo)))
        out = [S if S is not None else built[f] for f, S in zip(files, out)]
    return out
