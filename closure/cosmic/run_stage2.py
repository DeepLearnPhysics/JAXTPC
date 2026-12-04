"""Closure stage 2: fit the field from run_stage1 outputs with calib.stage2, compare with the truth, bake.

Reports the achieved field error (|D_fit - D_true| on a 12x16x20 grid, p68 and max), the
estimator's CRLB, and the truncation floor (the truth's own projection on the model). Truth enters
only the evaluation, the CRT end points (true ends + crt noise) and --gen.

  --gen N         ideal inputs straight from the generator (no image, no stage 1; fit --globals gain,alpha,beta)
  --bake out.npz  write the simulator map of the fit, check its interpolation error and that the
                  simulator with it reproduces the field-free image of the exactly traced apparent track

Run: python3 closure/cosmic/run_stage2.py --inputs 'out/s1_*.npy' --truth <truth.npz> --save s2.npz
"""
import argparse
import glob
import re
import time

import numpy as np

import common as C
C.full_precision()
from calib.potential import PotModel, n_coef
from calib import muon as MUON
from calib.stage2 import Stage2, recomb_params, inv_scaled
from calib.truth import Truth

ap = argparse.ArgumentParser()
ap.add_argument('--inputs', nargs='+', default=[], help='run_stage1 outputs (globs, in order: a muon id in several inputs takes the last one)')
ap.add_argument('--gen', type=int, default=0, help='ideal inputs for this many muons straight from the generator (gen_ideal; no stage 1, '
                'so no simulator-global sensitivities: use --globals gain,alpha,beta or "")')
ap.add_argument('--gen-seed', type=int, default=0, help='generator seed')
ap.add_argument('--gen-field', default='model', choices=['model', 'truth'], help='--gen: D and |E| from the truth projection on the model or the truth')
ap.add_argument('--gen-mcs', type=float, default=1.0, help='--gen: scale of the multiple scattering')
ap.add_argument('--gen-landau', default='moyal', choices=['none', 'moyal', 'gauss'], help='--gen: charge fluctuations of the ruler, variance --kappa per cm')
ap.add_argument('--gen-smooth', action='store_true', help='--gen: points as stage 1 delivers them (its spline fit of the curve; stage 2 then models the smoothing)')
ap.add_argument('--gen-noise', action=argparse.BooleanOptionalAction, default=True, help='--gen: point noise N(0, Cy) on the ideal points (the Cy they declare)')
ap.add_argument('--gen-sd-um', type=float, default=24.0, help='transverse point sd of the ideal summaries')
ap.add_argument('--exclude', type=int, nargs='*', default=[], help='muon ids to drop')
ap.add_argument('--exclude-file', default='', help='file of muon ids to drop (whitespace separated)')
ap.add_argument('--only-file', default='', help='file of muon ids to keep (whitespace separated); others dropped')
ap.add_argument('--hit-cm', type=float, default=2.5, help='--gen: ideal point spacing (as stage 1: one point per 2.5 cm knot interval)')
ap.add_argument('--pot-deg', type=int, default=16)
ap.add_argument('--floor-um', type=float, default=1.0, help='isotropic point-error floor (float32 conditioning; the stage-1 transverse modes are >= ~0.3 um)')
ap.add_argument('--kappa', type=float, default=0.048)
ap.add_argument('--crt', type=float, default=4.0)
ap.add_argument('--prior', type=float, default=50.0, help='mm per unit-RMS field mode')
ap.add_argument('--no-recomb', action='store_true', help='collected charge at the nominal field (no |E| dependence)')
ap.add_argument('--recomb', default='modified_box', choices=['modified_box', 'emb'], help="stage 2's charge model: the simulator's recombination")
ap.add_argument('--charge-w', type=float, default=1.0, help='weight of the charge rows (0: charge unused, along-track positions free)')
ap.add_argument('--iters', type=int, default=12, help='max GN iterations (stops earlier at --gn-tol)')
ap.add_argument('--gn-tol', type=float, default=1.0)
ap.add_argument('--track-passes', type=int, default=3)
ap.add_argument('--track-tol', type=float, default=0.1)
ap.add_argument('--chi2-cut', type=float, default=3., help='drop muons with chi2/dof above this after the fit, refit (0: off)')
ap.add_argument('--excess-sd', type=float, default=7., help='drop muons whose stage-1 image chi2 exceeds its noise expectation by more than '
                'this many sd (sqrt(2 pixels); data only: a failed stage-1 fit); 0: off')
ap.add_argument('--subset', type=int, default=0, help='use the first N muons of a fixed random permutation of the ids (nested subsets)')
ap.add_argument('--half', type=int, default=-1, help='0/1: alternate muons of the fixed permutation (disjoint halves)')
ap.add_argument('--min-len', type=float, default=0., help='cm: drop muons with a shorter apparent length')
ap.add_argument('--init', default='', help='file.npz:key:deg - start from a saved fit (nested basis)')
ap.add_argument('--save', default='')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--truth', required=True, help='truth field (calib.truth.make_field)')
ap.add_argument('--crt-noise', type=float, default=-1, help='cm: CRT smearing of the data (default: --crt)')
ap.add_argument('--globals', default='lifetime_us,velocity_cm_us,diffusion_trans_cm2_us,diffusion_long_cm2_us,gain,alpha,beta',
                help='comma list of global parameters fitted with the field (calib.stage2 globals_): SimParams '
                'fields with stage-1 sensitivities (run_stage1 --sens), gain, recombination parameters (alpha, beta; EMB: beta_90, R); "": none')
ap.add_argument('--glob-sd', type=float, default=1.0, help='prior sd of each global (relative change)')
ap.add_argument('--glob-step', type=float, default=0.1, help='trust region: largest move of a charge global (gain, recombination; log) per Gauss-Newton step; 0: off')
ap.add_argument('--glob-init', default='', help='start values of globals, e.g. gain=0.3,beta=-0.2 (others 0)')
ap.add_argument('--glob-prior', default='', help='per-global prior centre:sd overriding N(0, glob_sd^2), e.g. gain=0.0488:1e-6 (sd 1e-6: frozen)')
ap.add_argument('--bake', default='')
ap.add_argument('--bake-h', type=float, default=2.5)
ap.add_argument('--bake-only', action='store_true', help='bake the --init fit (no stage-1 data, no fit)')
args = ap.parse_args()
LX, LY, LZ = C.BOX
_T = [time.time()]


def log(*a):
    print(f'[{time.time() - _T[0]:6.0f}s]', *a, flush=True)


PT = Truth(args.truth, C.BOX, T=C.T_K)
MODEL = PotModel(args.pot_deg, C.BOX, T=C.T_K)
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
    import jax.numpy as jnp
    from calib.bake import bake, check
    from calib.stage1 import to_global_mm
    from tools.simulation import DetectorSimulator
    bake(MODEL, c, args.bake, h=args.bake_h, log=log)
    ch = check(MODEL, c, args.bake)
    log(f"[bake] interpolation error vs the exact model: |dD| p68 {ch['D'][0] * 1e3:.1f} um max {ch['D'][1] * 1e3:.1f} um | "
        f"|dE| p68 {ch['E'][0]:.3f} V/cm max {ch['E'][1]:.2f} V/cm")
    # frame check: simulator(true track, baked D, nominal E) == simulator(no SCE, exactly traced apparent track)
    z = dict(np.load(args.bake)); z['E'] = np.zeros_like(z['E']); z['E'][0] = C.E0
    NSEG = 1620; rngb = np.random.RandomState(11); worst = 0.
    sims = [DetectorSimulator(C.wire_cfg(), total_pad=NSEG, include_track_hits=False, differentiable=True, n_segments=NSEG,
                              segment_mask_margin_cm=5.0, **kw) for kw in ({'sce': z}, {})]
    for t in range(4):
        a, b = MODEL.lo + rngb.uniform(0.05, 0.95, 3) * MODEL.L, MODEL.lo + rngb.uniform(0.05, 0.95, 3) * MODEL.L
        rt = a + np.linspace(0, 1, NSEG)[:, None] * (b - a); ra = rt + MODEL.D(c, rt)
        de = jnp.full(NSEG, 2.1 * np.linalg.norm(b - a) / NSEG, jnp.float32); dx = jnp.float32(10 * np.linalg.norm(b - a) / (NSEG - 1))
        Sm = sims[0].forward_segments(sims[0].default_sim_params, jnp.asarray(to_global_mm(rt, LZ), jnp.float32), de, dx)
        Sf = sims[1].forward_segments(sims[1].default_sim_params, jnp.asarray(to_global_mm(ra, LZ), jnp.float32), de, dx)
        worst = max(worst, max(float(jnp.abs(m_ - f_).max() / jnp.abs(f_).max()) for m_, f_ in zip(Sm, Sf)))
    log(f"[bake] simulator with the map vs field-free on the traced apparent track (4 tracks, 3 planes): max |dS|/max|S| {worst:.1e}")


if args.bake_only:
    do_bake(load_c(args.init)); raise SystemExit(0)

# ---- stage-1 summaries (cached next to each file, closure/cosmic/summaries.py) + the closure's truth ----------------
_T0 = time.time()
exclude = set(args.exclude) | (set(int(v) for v in open(args.exclude_file).read().split()) if args.exclude_file else set())
ONLY = set(int(v) for v in open(args.only_file).read().split()) if args.only_file else None
files = list(dict.fromkeys(f for p in args.inputs for f in sorted(glob.glob(p)) if re.search(r'_\d+\.npy$', f)))   # in --inputs order (later inputs override ids)
rng = np.random.RandomState(args.seed)
MU, INVALID, NSHORT, NEXCESS = [], {}, 0, 0
from summaries import load_all
SUMS = {}
for S_ in load_all(files, LZ, log=log): SUMS.update(S_)   # a muon id in several inputs: the last input's summary
for i, sm in SUMS.items():
    if i in exclude or (ONLY is not None and i not in ONLY): continue
    if isinstance(sm, str): INVALID.setdefault(sm, []).append(i); continue
    sm = dict(sm, id=i)
    if sm['L_app'] < args.min_len: NSHORT += 1; continue
    if args.excess_sd > 0 and sm['xs_sd'] > args.excess_sd: NEXCESS += 1; continue
    sm['crt'] = sm['rt_end'] + (args.crt if args.crt_noise < 0 else args.crt_noise) * rng.standard_normal((2, 3))
    MU.append(sm)
if args.subset:
    perm = {i: r for r, i in enumerate(np.random.RandomState(12345).permutation(100000))}
    MU = sorted(MU, key=lambda m: perm[m['id']])[:args.subset]
if args.half >= 0:
    perm = {i: r for r, i in enumerate(np.random.RandomState(12345).permutation(100000))}
    MU = sorted(MU, key=lambda m: perm[m['id']])[args.half::2]
if args.gen:
    import gen_ideal
    if args.gen_field == 'truth': Dfn, Efn = PT.D, PT.emag                # the true field, or its model projection (positions and charge alike)
    else: Dfn, Efn = (lambda r: MODEL.D(C_FLOOR, r)), (lambda r: np.linalg.norm(MODEL.E(C_FLOOR, r), axis=1).astype(np.float64))
    for i in range(args.gen):
        sm = gen_ideal.make(i, args.gen_seed, Dfn, Efn, mcs=args.gen_mcs, hit_cm=args.hit_cm, sd_um=args.gen_sd_um,
                            landau=args.gen_landau, kappa=args.kappa, smooth=args.gen_smooth)
        if args.gen_noise:
            w_, V_ = np.linalg.eigh(sm['Cy']); sm['y'] = sm['y'] + (V_ @ (np.sqrt(np.clip(w_, 0, None)) * rng.standard_normal(len(w_)))).reshape(-1, 3)
        sm['crt'] = sm['rt_end'] + (args.crt if args.crt_noise < 0 else args.crt_noise) * rng.standard_normal((2, 3))
        MU.append(sm)
    log(f"[gen] {len(MU)} ideal muons, generator seed {args.gen_seed}, field {args.gen_field}, scattering x{args.gen_mcs:g}, point sd {args.gen_sd_um:g} um, ruler fluctuations {args.gen_landau}")
    pp = np.array([m['p'] for m in MU])
    log(f"[gen] momentum from the spectrum: p pct 10,50,90 {np.round(np.percentile(pp, [10, 50, 90]), 2)} GeV, 1/sqrt(<1/p^2>) {1 / np.sqrt(np.mean(pp ** -2.)):.2f} GeV")
N = len(MU)
for why, ids in INVALID.items(): log(f'[stage1] {why}: dropped {len(ids)} muons {sorted(ids)}')
if args.subset: log(f'[subset] first {N} muons of the fixed permutation')
if args.half >= 0: log(f'[half] half {args.half}: {N} muons')
if NSHORT: log(f'[min-len] apparent length < {args.min_len:.0f} cm: dropped {NSHORT} muons')
if NEXCESS: log(f'[excess] stage-1 image chi2 excess > {args.excess_sd:g} sd: dropped {NEXCESS} muons')
RECOMB = recomb_params(C.wire_cfg(), args.recomb)
TM = dict(load=time.time() - _T0, mom=0.)


_T1 = time.time()
S2 = Stage2(MODEL, MU, RECOMB, args.recomb, kappa=args.kappa, crt_cm=args.crt, floor_um=args.floor_um, prior_mm=args.prior,
            no_recomb=args.no_recomb, charge_w=args.charge_w,
            track_passes=args.track_passes, track_tol=args.track_tol, gn_tol=args.gn_tol,
            globals_=[v for v in args.globals.split(',') if v], glob_sd=args.glob_sd, glob_step=args.glob_step, log=log)
TM['prepare'] = time.time() - _T1; _T2 = time.time()
_a = np.array([m['asd'] for m in S2.mu])
log(f"[momentum] each muon's log entry momentum: the spectrum {MUON.SPECTRUM} given that it crosses the box (prior sd in ln p "
    f"pct 10,50,90 {np.round(np.percentile(_a, [10, 50, 90]), 3)}); then its own scattering evidence after each field step")
if S2.G:
    _Sg = sum(m['Sg'] for m in S2.mu)
    log(f"[globals] {S2.gnames}: the images' own information alone, sd " + ' '.join(f'{1 / np.sqrt(v):.3g}' if v > 0 else 'inf' for v in np.diag(_Sg)))
def _kv(spec): return {k: v for k, v in (kv.split('=') for kv in spec.split(',') if kv)}
for nm, v in _kv(args.glob_prior).items():
    ctr, sd = (float(x) for x in v.split(':')); i_ = K + S2.gnames.index(nm)
    S2.c_prior[i_] = ctr; S2.prior[i_, i_] = 1 / sd ** 2
    log(f"[globals] prior on {nm}: N({ctr:g}, {sd:g}^2)")
log(f"[stage2] {N} muons from {len(files)} files; K = {K} (pot deg {args.pot_deg}); charge: {args.recomb} "
    f"{'at the nominal field' if args.no_recomb else 'at the fitted field'}, weight {args.charge_w:g}, dE/dx from each muon's CSDA momentum; median point sd {np.median([np.sqrt(np.median(np.diag(m['Cy']))) for m in S2.mu]) * 1e4:.1f} um")

c_init = load_c(args.init) if args.init else np.zeros(K)
if args.init: log(f"[init] {args.init}: field err p68 {err(c_init)[0]:.2f} mm")
if S2.G:
    c_init = np.concatenate([c_init, np.zeros(S2.G)])
    for nm, v in _kv(args.glob_init).items(): c_init[K + S2.gnames.index(nm)] = float(v)
    if args.glob_init: log(f"[globals] start {dict(zip(S2.gnames, c_init[K:]))}")
rep_ = lambda it, c_, ch: log(f"  it {it}: chi2 {ch:.1f}  field err p68 {err(c_)[0]:.2f} mm max {err(c_)[1]:.1f} mm")
c, Fp, chi2, TR, _ = S2.fit(c_init, 0, 0., report=rep_)      # the start: tracks profiled, no field step yet
DIAG = {}

# Each muon's scattering information on its log entry momentum l: -2 log evidence E_i(l) (REML: all nuisances
# integrated) with the CSDA scattering covariance at l, field and globals at the current fit, from one trace
# (Stage2.ev_setup, calib.mcs). The mode of E_i(l) - 2 log prior (the spectrum given that the muon crosses the box) by
# bounded Newton with exact derivatives; the posterior W_i on calib.muon.L_FINE is a Gaussian at the mode with the
# curvature's sd, on the prior's support. W_i gives l's Gaussian row (mean, sd) and the scattering covariance (the exact
# mixture over W_i). The charge's l dependence (CSDA dE/dx) is in the joint fit itself. The posteriors are updated
# after every accepted field step of one Gauss-Newton run, which stops once the step is below --gn-tol and the means
# are stable; then the chi2 cut and a refit.
lfine = MUON.L_FINE
sd_min = 0.01 / np.sqrt(12)                                             # the fine grid's resolution
MPREV = {m['id']: m['amu'] for m in S2.mu}                              # by id: gn or the cut may drop muons
NUP = [0]


def mom_update(c, TR):
    """the momentum posteriors at (c, TR): installs each muon's scattering mixture and l row; returns the warm-started
    tracks and the mean shifts / sd."""
    r = NUP[0]; NUP[0] += 1
    ptrue = np.array([m.get('p', np.nan) for m in S2.mu])
    t_mom = time.time()
    Lt = S2.set_scoord(TR)                                              # the scattering on the fitted true path lengths
    LP = np.stack([MUON.l_prior(L) for L in Lt])                        # crosses the box: on the true length
    S2.ev_setup(c, TR)                                                  # one trace; the evidence at any l from it
    lo = np.array([lfine[np.isfinite(v)][0] for v in LP]); hi = np.array([lfine[np.isfinite(v)][-1] for v in LP])
    sp_ = MUON.SPECTRUM
    lmo, d2, _, nit = S2.ev_newton(np.array([MPREV[m['id']] for m in S2.mu]), lo, hi, np.log(sp_['median']), sp_['sd'])
    sdl = np.where(d2 > 0, np.sqrt(2 / np.where(d2 > 0, d2, 1)), 0.3)
    DIAG.update({f'mcs_mode{r}': lmo, f'mcs_d2{r}': d2, f'mcs_nit{r}': nit})
    lpost = np.where(np.isfinite(LP), -0.5 * ((lfine[None] - lmo[:, None]) / np.clip(sdl, sd_min, None)[:, None]) ** 2, -np.inf)
    noinfo = ~np.isfinite(lpost).any(1)                                 # no finite evidence where the prior allows: prior only
    lpost[noinfo] = LP[noinfo]
    W = np.exp(lpost - lpost.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
    mlp = W @ lfine; slp = np.sqrt(np.maximum(W @ lfine ** 2 - mlp ** 2, sd_min ** 2))
    TR = S2.set_lm(None, TR, W=W); S2.set_l_prior(mlp, slp)
    TM['mom'] += time.time() - t_mom
    shift = np.abs(mlp - np.array([MPREV[m['id']] for m in S2.mu])) / slp; MPREV.update({m['id']: v for m, v in zip(S2.mu, mlp)})
    iml = np.argmax(lpost, 1); edge = (iml == 0) | (iml == len(lfine) - 1)
    msg = (f"[mcs] update {r} ({time.time() - t_mom:.1f} s): posterior sd(ln p) pct 10,50,90 {np.round(np.percentile(slp, [10, 50, 90]), 3)}; mean shift / sd pct "
           f"50,95,max {np.round(np.percentile(shift, [50, 95, 100]), 2)}; {noinfo.sum()} muons without scattering information; "
           f"posterior mode at the grid edge for {edge.sum()}")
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
