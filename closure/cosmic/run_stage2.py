"""Closure stage 2: fit the field from run_stage1 outputs with calib.stage2, compare with the truth, bake.

Reports the achieved field error (|D_fit - D_true| on a 12x16x20 grid, p68 and max), the
estimator's CRLB, and the truncation floor (the truth's own projection on the model). Truth enters
only the evaluation and the CRT end points (true ends + crt noise).

  --bake out.h5   write the simulator map of the fit (an HDF5 SCE map, calib.bake), check its interpolation error
                  and that the simulator with it reproduces the field-free image of the exactly traced apparent track

Run: python3 closure/cosmic/run_stage2.py --inputs 'out/s1_*.npy' --truth <truth.npz> --save s2.npz
"""
import argparse
import glob
import os
import re
import time

import numpy as np

import common as C
C.full_precision()
from calib.potential import PotModel, n_coef
from calib import muon as MUON
from calib.charge import recomb_params
from calib.stage2 import Stage2, inv_scaled
from calib.truth import Truth

ap = argparse.ArgumentParser()
ap.add_argument('--inputs', nargs='+', default=[], help='run_stage1 outputs (globs, in order: a muon id in several inputs takes the last one)')
ap.add_argument('--only-file', default='', help='file of muon ids to keep (whitespace separated); others dropped')
ap.add_argument('--pot-deg', type=int, default=16)
ap.add_argument('--floor-um', type=float, default=1.0, help='isotropic point-error floor (float32 conditioning; the stage-1 transverse modes are >= ~0.3 um)')
ap.add_argument('--crt', type=float, default=4.0)
ap.add_argument('--prior', type=float, default=50.0, help='mm per unit-RMS field mode')
ap.add_argument('--recomb', default='modified_box', choices=['modified_box', 'emb'], help="stage 2's charge model: the simulator's recombination")
ap.add_argument('--iters', type=int, default=12, help='max GN iterations (stops earlier at --gn-tol)')
ap.add_argument('--gn-tol', type=float, default=1.0)
ap.add_argument('--track-passes', type=int, default=3)
ap.add_argument('--track-tol', type=float, default=0.1)
ap.add_argument('--chi2-cut', type=float, default=3., help='drop muons with chi2/dof above this after the fit, refit (0: off)')
ap.add_argument('--excess-sd', type=float, default=7., help='drop muons whose stage-1 image chi2 exceeds its noise expectation by more than '
                'this many sd (sqrt(2 pixels); data only: a failed stage-1 fit); 0: off')
ap.add_argument('--init', default='', help='file.npz:key:deg - start from a saved fit (nested basis)')
ap.add_argument('--save', default='')
ap.add_argument('--seed', type=int, default=0, help='seed of the CRT smearing of the data (--crt)')
ap.add_argument('--truth', required=True, help='truth field (calib.truth.make_field)')
ap.add_argument('--globals', default='lifetime_us,velocity_cm_us,diffusion_trans_cm2_us,diffusion_long_cm2_us,gain,alpha,beta',
                help='comma list of global parameters fitted with the field (calib.stage2 globals_): SimParams '
                'fields with stage-1 sensitivities (run_stage1 --sens), gain, recombination parameters (alpha, beta; EMB: beta_90, R); "": none')
ap.add_argument('--glob-sd', type=float, default=1.0, help='prior sd of each global (relative change)')
ap.add_argument('--glob-step', type=float, default=0.1, help='trust region: largest move of a charge global (gain, recombination; log) per Gauss-Newton step; 0: off')
ap.add_argument('--glob-init', default='', help='start values of globals, e.g. gain=0.3,beta=-0.2 (others 0)')
ap.add_argument('--bake', default='')
ap.add_argument('--bake-h', type=float, default=2.5)
args = ap.parse_args()
LX, LY, LZ = C.BOX
_T = [time.time()]


def log(*a):
    print(f'[{time.time() - _T[0]:6.0f}s]', *a, flush=True)


PT = Truth(args.truth, C.BOX, E0=C.E0, T=C.T_K)
MODEL = PotModel(args.pot_deg, C.BOX, E0=C.E0, T=C.T_K)
K = MODEL.K

# ---- truth projection on the model (the floor) and the evaluation grid --------------------------
gf = np.stack(np.meshgrid(np.linspace(0.01, 0.99, 24) * LX, np.linspace(-0.49, 0.49, 32) * LY,
                          np.linspace(0.01, 0.99, 40) * LZ, indexing='ij'), -1).reshape(-1, 3)
c0 = MODEL.fit_E(PT.E(gf), gf)                         # E is linear in c: exact LSQ start
C_FLOOR = MODEL.fit_D(PT.D(gf), gf, c0=c0, iters=6, log=log)
GRID = np.stack(np.meshgrid(np.linspace(0.025, 0.975, 12) * LX, np.linspace(-0.475, 0.475, 16) * LY,
                            np.linspace(0.025, 0.975, 20) * LZ, indexing='ij'), -1).reshape(-1, 3)
DT = PT.D(GRID)
GD = MODEL.DJ(C_FLOOR, GRID)[1].astype(np.float64)       # (Ng, 3, K) at the truth projection


def err(c):
    e = 10 * np.linalg.norm(MODEL.D(c[:K], GRID) - DT, axis=1)
    bad = ~np.isfinite(e)                              # a drift line through a reversed field (an unconstrained corner)
    if bad.any(): e = np.where(bad, np.inf, e); log(f"  [err] {bad.sum()} of {len(e)} grid points: non-finite D (counted as inf)")
    return np.percentile(e, 68), e.max()


def crlb(Finv):
    Finv = Finv[:K, :K]                                  # field block (globals marginalised)
    v = sum(np.einsum('ij,jk,ik->i', GD[:, d], Finv, GD[:, d]) for d in range(3))
    return 10 * np.sqrt(np.percentile(v, 68))


log('truncation floor p68 %.2f mm max %.1f mm' % err(C_FLOOR))


def load_c(spec):
    fn, key, *dg = spec.split(':')
    c = np.zeros(K); c_ = np.load(fn)[key]; m = n_coef(int(dg[0])) if dg else len(c_)
    c[:m] = c_[:m]
    return c


def do_bake(c):
    import tempfile
    import jax.numpy as jnp
    from calib.bake import bake, check, read_map, write_map
    from tools.simulation import DetectorSimulator
    bake(MODEL, c, args.bake, h=args.bake_h, log=log)
    ch = check(MODEL, c, args.bake)
    log(f"[bake] interpolation error vs the exact model: |dD| p68 {ch['D'][0] * 1e3:.1f} um max {ch['D'][1] * 1e3:.1f} um | "
        f"|dE| p68 {ch['E'][0]:.3f} V/cm max {ch['E'][1]:.2f} V/cm")
    # frame check: simulator(true track, baked D, nominal E) == simulator(no SCE, exactly traced apparent track)
    z = read_map(args.bake)
    if not np.all(np.isfinite(z['D'])):
        log('[bake] frame check skipped: the map has non-finite D (the simulator refuses it)'); return
    z['E'] = np.zeros_like(z['E']); z['E'][..., 0] = C.E0
    tmpd = tempfile.mkdtemp()
    nominal_E = write_map(os.path.join(tmpd, 'nominal_E.h5'), z['D'], z['E'], z['lo'], z['step'], z['v0'])
    NSEG = 1620; rngb = np.random.RandomState(11); worst = 0.
    DEDX_CHECK = float(MUON.dedx_along(np.log(C.SPECTRUM['median']), 0.))   # MeV/cm: a muon at the spectrum's median (any value works)
    sims = [DetectorSimulator(C.wire_cfg(), total_pad=NSEG, include_track_hits=False, differentiable=True, n_segments=NSEG,
                              segment_mask_margin_cm=5.0, **kw)
            for kw in ({'include_electric_dist': True, 'electric_dist_path': nominal_E}, {})]
    os.remove(nominal_E); os.rmdir(tmpd)
    for t in range(4):
        a, b = MODEL.lo + rngb.uniform(0.05, 0.95, 3) * MODEL.L, MODEL.lo + rngb.uniform(0.05, 0.95, 3) * MODEL.L
        rt = a + np.linspace(0, 1, NSEG)[:, None] * (b - a); ra = rt + MODEL.D(c, rt)
        de = jnp.full(NSEG, DEDX_CHECK * np.linalg.norm(b - a) / NSEG, jnp.float32); dx = jnp.float32(10 * np.linalg.norm(b - a) / (NSEG - 1))
        Sm = sims[0].forward_segments(sims[0].default_sim_params, jnp.asarray(C.FRAME.to_global_mm(rt), jnp.float32), de, dx)
        Sf = sims[1].forward_segments(sims[1].default_sim_params, jnp.asarray(C.FRAME.to_global_mm(ra), jnp.float32), de, dx)
        worst = max(worst, max(float(jnp.abs(m_ - f_).max() / jnp.abs(f_).max()) for m_, f_ in zip(Sm, Sf)))
    log(f"[bake] simulator with the map vs field-free on the traced apparent track (4 tracks, 3 planes): max |dS|/max|S| {worst:.1e}")


# ---- stage-1 summaries (cached next to each file, closure/cosmic/summaries.py) + the closure's truth ----------------
_T0 = time.time()
ONLY = set(int(v) for v in open(args.only_file).read().split()) if args.only_file else None
files = list(dict.fromkeys(f for p in args.inputs for f in sorted(glob.glob(p)) if re.search(r'_\d+\.npy$', f)))   # in --inputs order (later inputs override ids)
rng = np.random.RandomState(args.seed)
MU, INVALID, NEXCESS = [], {}, 0
from summaries import load_all
RP_SIM = recomb_params(C.wire_cfg(), 'modified_box')     # the stage-1 image model's recombination (the config's)
SUMS = {}
for S_ in load_all(files, C.FRAME, RP_SIM, C.E0, log=log): SUMS.update(S_)   # a muon id in several inputs: the last input's summary
for i, sm in SUMS.items():
    if ONLY is not None and i not in ONLY: continue
    if isinstance(sm, str): INVALID.setdefault(sm, []).append(i); continue
    sm = dict(sm, id=i)
    if args.excess_sd > 0 and sm['xs_sd'] > args.excess_sd: NEXCESS += 1; continue
    sm['crt'] = sm['rt_end'] + args.crt * rng.standard_normal((2, 3))
    MU.append(sm)
N = len(MU)
for why, ids in INVALID.items(): log(f'[stage1] {why}: dropped {len(ids)} muons {sorted(ids)}')
if NEXCESS: log(f'[excess] stage-1 image chi2 excess > {args.excess_sd:g} sd: dropped {NEXCESS} muons')
RECOMB = recomb_params(C.wire_cfg(), args.recomb)
TM = dict(load=time.time() - _T0, mom=0.)


_T1 = time.time()
S2 = Stage2(MODEL, MU, RECOMB, spectrum=C.SPECTRUM, kappa=C.KAPPA, crt_cm=args.crt, floor_um=args.floor_um, prior_mm=args.prior,
            track_passes=args.track_passes, track_tol=args.track_tol, gn_tol=args.gn_tol,
            globals_=[v for v in args.globals.split(',') if v], glob_sd=args.glob_sd, glob_step=args.glob_step, log=log)
TM['prepare'] = time.time() - _T1; _T2 = time.time()
_a = np.array([m['asd'] for m in S2.mu])
log(f"[momentum] each muon's log entry momentum: the spectrum {C.SPECTRUM} given that it crosses the box (prior sd in ln p "
    f"pct 10,50,90 {np.round(np.percentile(_a, [10, 50, 90]), 3)}); then its own scattering evidence after each field step")
if S2.G:
    _Sg = sum(m['Sg'] for m in S2.mu)
    log(f"[globals] {S2.gnames}: the images' own information alone, sd " + ' '.join(f'{1 / np.sqrt(v):.3g}' if v > 0 else 'inf' for v in np.diag(_Sg)))
def _kv(spec): return {k: v for k, v in (kv.split('=') for kv in spec.split(',') if kv)}
log(f"[stage2] {N} muons from {len(files)} files; K = {K} (pot deg {args.pot_deg}); charge: {args.recomb} "
    f"at the fitted field, dE/dx from each muon's CSDA momentum; median point sd {np.median([np.sqrt(np.median(np.diag(m['Cy']))) for m in S2.mu]) * 1e4:.1f} um")

c_init = load_c(args.init) if args.init else np.zeros(K)
if args.init: log(f"[init] {args.init}: field err p68 {err(c_init)[0]:.2f} mm")
if S2.G:
    c_init = np.concatenate([c_init, np.zeros(S2.G)])
    for nm, v in _kv(args.glob_init).items(): c_init[K + S2.gnames.index(nm)] = float(v)
    if args.glob_init: log(f"[globals] start {dict(zip(S2.gnames, c_init[K:]))}")
rep_ = lambda it, c_, ch: log(f"  it {it}: chi2 {ch:.1f}  field err p68 {err(c_)[0]:.2f} mm max {err(c_)[1]:.1f} mm")
c, Fp, chi2, TR = S2.fit(c_init, 0, report=rep_)      # the start: tracks profiled, no field step yet
DIAG = {}

# Each muon's momentum posterior from its scattering (Stage2.momentum_update), after every accepted field step of one
# Gauss-Newton run, which stops once the step is below --gn-tol and the means are stable; then the chi2 cut and a refit.
NUP = [0]


def mom_update(c, TR):
    """Stage2.momentum_update at (c, TR), logged (and compared with the true momenta); returns the warm-started tracks
    and the mean shifts / sd."""
    r = NUP[0]; NUP[0] += 1
    ptrue = np.array([m.get('p', np.nan) for m in S2.mu])
    t_mom = time.time()
    TR, shift, info = S2.momentum_update(c, TR)
    TM['mom'] += time.time() - t_mom
    W, mlp, slp, lfine = info['W'], info['mean'], info['sd'], S2.lgrid
    DIAG.update({f'mcs_mode{r}': info['mode'], f'mcs_d2{r}': info['d2'], f'mcs_nit{r}': info['nit']})
    msg = (f"[mcs] update {r} ({time.time() - t_mom:.1f} s): posterior sd(ln p) pct 10,50,90 {np.round(np.percentile(slp, [10, 50, 90]), 3)}; mean shift / sd pct "
           f"50,95,max {np.round(np.percentile(shift, [50, 95, 100]), 2)}; {info['noinfo'].sum()} muons without scattering information; "
           f"posterior mode at the grid edge for {info['edge'].sum()}")
    if np.isfinite(ptrue).all():
        lt = np.log(ptrue); z = (lt - mlp) / slp
        pit = np.array([W[i, lfine <= lt[i]].sum() for i in range(len(lt))])
        msg += (f"\n[mcs] update {r} vs truth: posterior mean - true ln p: median {np.median(mlp - lt):+.3f} sd {np.std(mlp - lt):.3f}; "
                f"z median {np.median(z):+.2f}, half the 16-84% range {0.5 * np.diff(np.percentile(z, [16, 84]))[0]:.2f}; "
                f"true p inside the central 68% {np.mean(np.abs(pit - 0.5) < 0.34):.2f}, below 16% {np.mean(pit < 0.16):.2f}, above 84% {np.mean(pit > 0.84):.2f}")
    log(msg)
    DIAG.update({f'mcs_ids{r}': np.array([m['id'] for m in S2.mu]), f'p_true{r}': ptrue,
                 f'mcs_mean{r}': mlp, f'mcs_sd{r}': slp, f'mcs_W{r}': W.astype(np.float32)})
    return TR, shift


def hook(c_, TR_):                                                      # after each accepted field step
    TR_, sh = mom_update(c_, TR_)
    return TR_, NUP[0] > 1 and np.percentile(sh, 95) < 0.2


c, F, chi2, TR = S2.gn(c, TR, 3 * args.iters, report=rep_, hook=hook)
Fp = F + S2.prior
if args.chi2_cut > 0:                                   # the cut, now that each muon's scattering is at its own momentum
    kc, TR = S2.cut(args.chi2_cut, TR)
    c, F, chi2, TR = S2.gn(c, TR, args.iters, report=rep_)
    Fp = F + S2.prior; DIAG['mcs_kept'] = kc
ptrue = np.array([m.get('p', np.nan) for m in S2.mu])
_l = np.array([t[2] for t in TR]); _m = f"[fit] per-muon entry momentum (GeV) pct 10,50,90 {np.round(np.exp(np.percentile(_l, [10, 50, 90])), 2)}"
if np.isfinite(ptrue).all(): _m += f" | fitted ln(p/p_true) mean {np.mean(_l - np.log(ptrue)):+.4f} sd {np.std(_l - np.log(ptrue)):.4f}"
log(_m)
DIAG.update(p_true=ptrue, ids=np.array([m['id'] for m in S2.mu]))
log('[fit] per-muon chi2/dof pct (10,50,90,max):', np.round(np.percentile(S2.pm, [10, 50, 90, 100]), 2),
    '| worst ids', [S2.mu[j]['id'] for j in np.argsort(S2.pm)[-8:][::-1]])
N = len(S2.mu)
a68, amax = err(c)
dof = sum(S2.dof(m) for m in S2.mu) - K
GS = S2.gn_status or {}                                # the final field/globals fit's convergence (Stage2.gn_check)
log(f"[converged] {'yes' if GS.get('converged') else 'NO'}: {GS.get('reason', 'no fit')}"
    + (f" | WARNING: {GS['warning']}" if GS.get('warning') else ''))
log(f"== N={N}: achieved p68 {a68:.2f} mm (max {amax:.1f}) | CRLB p68 {crlb(inv_scaled(Fp)):.2f} mm | "
    f"floor p68 {err(C_FLOOR)[0]:.2f} | chi2 {sum(p_ * S2.dof(m) for p_, m in zip(S2.pm, S2.mu)):.0f} vs dof ~{dof}")
if S2.G:
    Ci = inv_scaled(Fp); sdg = np.sqrt(np.diag(Ci)[K:])
    for nm, v, sd in zip(S2.gnames, c[K:], sdg): log(f"[globals] {nm}: phi {v:+.5f} +- {sd:.5f} (relative)")
    log('[globals] correlation:\n' + np.array2string(Ci[K:, K:] / np.outer(sdg, sdg), precision=2, suppress_small=True))
    sel = np.where(sdg > 1e-3)[0]                            # the weakly measured globals (velocity, diffusion are ~1e-5)
    if len(sel) > 1:                                        # their eigen-combinations, best to worst (relative units)
        w_, V_ = np.linalg.eigh(Ci[K:, K:][np.ix_(sel, sel)]); nms = [S2.gnames[i] for i in sel]
        for j in range(len(w_)):
            log(f"[globals] combination {j}: sd {np.sqrt(max(w_[j], 0)):.3g} | " + ' '.join(f'{nm} {v:+.2f}' for nm, v in zip(nms, V_[:, j]) if abs(v) > 0.05)
                + f" | value {V_[:, j] @ c[K:][sel]:+.4f}")
    COV_G = Ci[K:, K:]
    log(f"[globals] field CRLB with the globals fixed: p68 {crlb(inv_scaled(Fp[:K, :K])):.2f} mm")
log(f"[time] load + summaries {TM['load']:.0f} s | Stage2 prepare {TM['prepare']:.0f} s | momentum posteriors {TM['mom']:.0f} s | "
    f"field/globals fits (incl. the cut) {time.time() - _T2 - TM['mom']:.0f} s | total {time.time() - _T[0]:.0f} s")
if args.save: np.savez(args.save, C_FLOOR=C_FLOOR, pot_deg=args.pot_deg, c=c[:K], phi=c[K:], gnames=np.array(S2.gnames),
                       cov_glob=COV_G if S2.G else np.zeros((0, 0)),
                       converged=bool(GS.get('converged', False)), conv_reason=str(GS.get('reason', '')),
                       conv_warning=str(GS.get('warning', '')), conv_stop=str(GS.get('stop', '')),
                       newton_dec=float(GS.get('newton_dec', np.nan)), min_eig=float(GS.get('min_eig', np.nan)),
                       n_floor_field=int(GS.get('n_floor_field', 0)), schur_min_eig=float(GS.get('schur_min_eig', np.nan)),
                       l_fit=np.array([t[2] for t in TR]), **DIAG)
if args.bake: do_bake(c[:K])                           # the field only (c also holds the globals)
