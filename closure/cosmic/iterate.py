"""Outer stage-1 <-> stage-2 iteration on the globals.

Stage 2 runs on the current stage-1 outputs; the stage-1 simulator globals it returns (lifetime, velocity, diffusions;
relative to the stage-1 linearisation point) re-linearise stage 1 (run_stage1 --fit-scale = previous scale x (1 + phi)),
stage 1 reruns (Slurm array) and stage 2 runs again, from c = 0, phi = 0 (--warm: from the previous field and charge
globals; gain and recombination are stage 2's own, they need no stage-1 rerun). Converged when every stage-1 global
moved by less than --tol x its sd (|phi| itself: the move of the linearisation point) and that stage 2 converged
(run_stage2's convergence status). The charge globals (gain, alpha, beta) do not enter the test: they are not fed
back, and their change from the previous stage 2 (logged) jitters by ~1 sd with the stage-1 re-runs. A stage 2 that
did not converge never ends the loop; it continues to --max-outer. Outer iterations are numbered 0 .. --max-outer, so
--max-outer N runs at most N + 1 stage 2s (and N stage-1 re-runs).

  python3 iterate.py --name it300 --start-data 'out/s1_*.npy' --start-scale lifetime_us=0.9,velocity_cm_us=1.005 \\
      --ids-file ids300.txt --s1-args '--truth <truth.npz> <generator settings>' --s2-args '--truth <truth.npz>' \\
      --s1-res '<sbatch resources>' --s2-res '<sbatch resources>' [--sif <container>] --out-dir out/it300 --log-dir logs

Outputs: <out-dir>/s1it<k>_<task>.npy (stage 1 of outer iteration k), <out-dir>/s2it<k>.npz (stage 2), iterate.log, and
state.json after each step (rerunning the same command resumes from it; the muon ids, --per-task and --s1-args are
stored there and a rerun with different ones is refused). The driver itself only submits and waits (sbatch --wait):
run it as a small CPU job or in the background.
"""
import argparse
import json
import os
import shlex
import subprocess
import time

import numpy as np

S1_GLOB = ('lifetime_us', 'velocity_cm_us', 'diffusion_trans_cm2_us', 'diffusion_long_cm2_us')
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--start-data', default='', help='glob of the iteration-0 stage-1 outputs (or --start-s1)')
ap.add_argument('--start-s1', action='store_true', help='run the iteration-0 stage 1 here, at --start-scale (<out-dir>/s1it0_<task>.npy)')
ap.add_argument('--start-scale', default='', help='the --fit-scale those were made with (k=v,...)')
ap.add_argument('--ids-file', default='', help='muon ids (whitespace separated); default 0 .. --n-muons - 1')
ap.add_argument('--n-muons', type=int, default=1000)
ap.add_argument('--per-task', type=int, default=20)
ap.add_argument('--s1-args', default='')
ap.add_argument('--s2-args', default='')
ap.add_argument('--warm', action='store_true', help='warm-start each stage 2 from the previous one (field + charge globals); default: '
                'fresh (c = 0, phi = 0), which converges from the nominal start (a stage 2 on summaries far from their linearisation '
                'point can return a field that is a poor start)')
ap.add_argument('--s2-init', default='', help='iteration 0 stage 2: start from this stage-2 npz (field and charge globals), with or without --warm')
ap.add_argument('--s1-res', required=True, help='sbatch options of a stage-1 array task (partition, account, GPU, memory, time)')
ap.add_argument('--s2-res', required=True, help='sbatch options of the stage-2 job')
ap.add_argument('--s1-retries', type=int, default=3, help='resubmit stage-1 tasks that ended without output this many times')
ap.add_argument('--s1-max', type=int, default=0, help='at most this many stage-1 array tasks at once (0: no limit)')
ap.add_argument('--max-outer', type=int, default=5, help='last outer iteration index (at most this + 1 stage 2s)')
ap.add_argument('--tol', type=float, default=1 / 3)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--log-dir', required=True)
ap.add_argument('--sif', default=os.environ.get('SIF', ''), help='container image (default $SIF; none: python3 on the node)')
ap.add_argument('--bind', default=os.environ.get('SIF_BIND', ''), help='singularity -B list (default $SIF_BIND)')
ap.add_argument('--jaxcache', default=os.environ.get('JAX_COMPILATION_CACHE_DIR', ''), help='JAX compilation cache dir (default: none)')
ap.add_argument('--dry', action='store_true', help='print the job scripts and submissions, run nothing')
args = ap.parse_args()
OUT = os.path.abspath(args.out_dir); LOGD = os.path.abspath(args.log_dir)
os.makedirs(OUT, exist_ok=True); os.makedirs(LOGD, exist_ok=True)


def log(*a):
    msg = ' '.join(str(x) for x in a)
    print(time.strftime('[%m-%d %H:%M:%S]'), msg, flush=True)
    with open(f'{OUT}/iterate.log', 'a') as f: print(time.strftime('[%m-%d %H:%M:%S]'), msg, file=f)


def kv(s): return {k: float(v) for k, v in (x.split('=') for x in s.split(',') if x)}


ids = [int(v) for v in open(args.ids_file).read().split()] if args.ids_file else list(range(args.n_muons))
STF = f'{OUT}/state.json'
RUN = dict(ids=ids, per_task=args.per_task, s1_args=args.s1_args)     # what the stage-1 task files mean: fixed for a run
if os.path.exists(STF):
    _old = json.load(open(STF)).get('run')
    if _old is not None and _old != RUN:
        _bad = [k_ for k_ in RUN if _old.get(k_) != RUN[k_]]
        raise SystemExit(f'{STF}: this run was started with different {", ".join(_bad)}; use a new --out-dir (or the original arguments)')
IDSF = f'{OUT}/ids.txt'
with open(IDSF, 'w') as f:
    for r in range(0, len(ids), args.per_task): print(' '.join(map(str, ids[r:r + args.per_task])), file=f)
NTASK = -(-len(ids) // args.per_task)
PY = (f'cd {HERE}\n' + (f'export JAX_COMPILATION_CACHE_DIR={args.jaxcache}\n' if args.jaxcache else '')
      + f'git -C {HERE} log --oneline -1\nPYTHONPATH= '
      + ((f'singularity exec --nv ' + (f'-B {args.bind} ' if args.bind else '') + f'{args.sif} ') if args.sif else '') + 'python3')


def run_job(body, res, name, array=None):
    """Submit a job script and wait until it (every array task) has ended."""
    fn = f'{LOGD}/{name}.sh'
    with open(fn, 'w') as f: f.write('#!/bin/bash\nset -euo pipefail\nnvidia-smi -L || true\n' + body + '\n')
    os.chmod(fn, 0o755)
    cmd = ['sbatch', '--wait', '--parsable', '-J', name, '-o', f'{LOGD}/{name}-%A' + ('_%a' if array else '') + '.out'] + shlex.split(res)
    if array: cmd += ['--array', array]
    if args.dry: log('DRY', ' '.join(cmd + [fn]), '\n' + open(fn).read()); return
    log(f'submitting {name}')
    r = subprocess.run(cmd + [fn], capture_output=True, text=True)
    log(f'{name} ended (sbatch rc {r.returncode}): {r.stdout.strip()} {r.stderr.strip()[-400:]}')


def run_s1(j, fs):
    """Stage 1 at --fit-scale fs into <OUT>/s1it<j>_<task>.npy. run_stage1 saves after every muon, so each job writes its
    own part_s1it<j>_<task>.<job id>.npy, resumes from every earlier part file of the task (the muons already fitted are
    kept, not refitted) and renames its part file only when it exits cleanly: a preempted task leaves no s1it file (a
    partial output would pass the existence check). Tasks without output are resubmitted up to --s1-retries times.
    Returns the tasks still missing.
    Preempted tasks end CANCELLED, not requeued, so a missing output after sbatch --wait is the normal case. If a task were
    requeued instead (sbatch --wait can return before a requeued task reruns), the retry would run a duplicate of it: the
    two write different part files (their own job ids) and each renames a complete output, so the later rename wins."""
    out, part = f'{OUT}/s1it{j}_$ID.npy', f'{OUT}/part_s1it{j}_$ID.$SLURM_JOB_ID.npy'
    body = ('ID=$SLURM_ARRAY_TASK_ID\n' + ' '.join([PY, 'run_stage1.py', '--ids', f'$(sed -n "$((ID + 1))p" {IDSF})']
                                                   + (['--fit-scale', fs] if fs else [])
                                                   + [args.s1_args, '--resume', f'"{OUT}/part_s1it{j}_$ID.*.npy"', '--out', part])
            + f'\nmv {part} {out}')
    missing = lambda: [i for i in range(NTASK) if not os.path.exists(f'{OUT}/s1it{j}_{i}.npy')]
    for r in range(1 + args.s1_retries):
        todo = missing()
        if not todo: break
        if r: log(f'stage-1 tasks {todo} without output (preempted?): resubmit ({r}/{args.s1_retries})')
        run_job(body, args.s1_res, f'{args.name}-s1it{j}', array=','.join(map(str, todo)) + (f'%{args.s1_max}' if args.s1_max else ''))
        if args.dry: break
    return missing()


def globals_of(fn):
    z = np.load(fn)
    return [str(n) for n in z['gnames']], z['phi'], np.sqrt(np.diag(z['cov_glob']))


def s2_converged(fn):
    """(converged, reason) of a stage-2 output (run_stage2's Stage2.gn_check status; a file without it: not converged)."""
    z = np.load(fn)
    if 'converged' not in z.files: return False, 'no convergence status in the file'
    return bool(z['converged']), str(z['conv_reason'])


st = json.load(open(STF)) if os.path.exists(STF) else dict(k=0, data=args.start_data, scale=kv(args.start_scale), hist=[],
                                                           prev=args.s2_init or None, prev_is_init=bool(args.s2_init))
st['run'] = RUN
if args.start_s1 and st['k'] == 0 and not os.path.exists(f'{OUT}/s2it0.npz'):   # iteration-0 stage 1 at --start-scale
    miss = run_s1(0, ','.join(f'{n}={v:.7g}' for n, v in st['scale'].items()))
    if miss and not args.dry: log(f'stage-1 (iteration 0) tasks without output: {miss}: stop (rerun to resume)'); raise SystemExit(1)
    st['data'] = f'{OUT}/s1it0_*.npy'; json.dump(st, open(STF, 'w'), indent=1)
if not st['data']: ap.error('--start-data or --start-s1 is required')
while True:
    k = st['k']; s2out = f'{OUT}/s2it{k}.npz'
    if not os.path.exists(s2out):
        warm = ''
        if st['prev'] and (args.warm or st.get('prev_is_init')):   # warm start: field + charge globals (stage-1 globals restart at 0)
            nm, ph, _ = globals_of(st['prev'])
            gi = ','.join(f'{n}={v:.6g}' for n, v in zip(nm, ph) if n not in S1_GLOB)
            warm = f"--init {st['prev']}:c" + (f' --glob-init {gi}' if gi else '')
        body = ' '.join([PY, 'run_stage2.py', '--inputs', shlex.quote(st['data']), '--only-file', IDSF, '--save', s2out, warm, args.s2_args])
        run_job(body, args.s2_res, f'{args.name}-s2it{k}')
        if args.dry: break
        if not os.path.exists(s2out): log(f'stage 2 of outer iteration {k} wrote no {s2out}: stop'); break
    if st.get('s1_pending') != k + 1:                             # (else: resumed while waiting for this iteration's stage 1)
        names, phi, sd = globals_of(s2out)
        moved = {n: abs(v) / s for n, v, s in zip(names, phi, sd) if n in S1_GLOB}   # the globals fed back into stage 1
        # the next linearisation point: the fitted stage-1 globals moved, every other entry of the current scale kept
        eff = {**st['scale'], **{n: st['scale'].get(n, 1.) * (1 + v) for n, v in zip(names, phi) if n in S1_GLOB}}
        s2c, s2why = s2_converged(s2out)
        st['hist'] = [h for h in st['hist'] if h['k'] != k] + [   # (a rerun of a finished run replaces, not repeats, its entry)
            dict(k=k, data=st['data'], scale=st['scale'], phi=dict(zip(names, phi.tolist())), sd=dict(zip(names, sd.tolist())),
                 moved_over_sd=moved, scale_after=eff, s2_converged=s2c, s2_reason=s2why)]
        log(f'outer {k}: phi ' + ' '.join(f'{n} {v:+.5f}+-{s:.5f}' for n, v, s in zip(names, phi, sd)))
        log(f'outer {k}: stage-1 globals moved / sd ' + ' '.join(f'{n} {m:.2f}' for n, m in moved.items())
            + ' | now nominal x ' + ' '.join(f'{n} {v:.5f}' for n, v in eff.items()))
        log(f"outer {k}: stage 2 {'converged' if s2c else 'NOT CONVERGED'}: {s2why}")
        st['prev'] = s2out; st['prev_is_init'] = False
        fed = list(moved)
        if fed and all(moved[n] < args.tol for n in fed):
            if s2c:
                log(f'converged at outer iteration {k}: every stage-1 global ({", ".join(fed)}) moved < {args.tol:.2f} sd')
                st['converged'] = True; json.dump(st, open(STF, 'w'), indent=1); break
            log(f'outer {k}: stage-1 globals moved < {args.tol:.2f} sd but stage 2 did not converge: not declared converged')
        if k >= args.max_outer:
            log('maximum outer iterations reached'); json.dump(st, open(STF, 'w'), indent=1); break
        st['scale'] = eff; st['s1_pending'] = k + 1              # stage 1 at the new linearisation point
    fs = ','.join(f'{n}={v:.7g}' for n, v in st['scale'].items())
    json.dump(st, open(STF, 'w'), indent=1)
    miss = run_s1(k + 1, fs)
    if args.dry: break
    if miss: log(f'stage-1 tasks without output: {miss}: stop (rerun the same command to resume)'); break
    st['data'] = f'{OUT}/s1it{k + 1}_*.npy'; st['k'] = k + 1; st.pop('s1_pending', None)
    json.dump(st, open(STF, 'w'), indent=1)
log('history: ' + json.dumps(st['hist']))
