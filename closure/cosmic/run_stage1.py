"""Closure stage 1: simulate cosmic muons through the truth field, fit each with calib.stage1, check the pulls.

Truth (frame F, cm):
  * true path: cosmic chord (cos^2-ish zenith, through the top face) + Highland angle random walk
    at p GeV; the muon leaves where its SCATTERED path crosses a face;
  * apparent path = true + D(true), D traced through the Poisson truth field (calib.truth);
  * charge: the muon's mean dE/dx along its track (calib.muon) with a Moyal (Landau-like) spread per
    charge group, recombined by Modified Box at the local |E| (--gen-alpha, --gen-beta);
  * image = forward_segments(apparent positions, charges) + correlated noise (calib.stage1.Noise).
The deposits are resampled EVENLY along the apparent chord (real ionisation is continuous; point
deposits at even TRUE length land unevenly on the apparent curve, which no fit on its own grid
reproduces at S/N 100-300).

Fit start: the true apparent curve + init_mm noise (--start truth), or truth-free from the image hits (--start hits).
Saves {muon id: {mu: truth, fit: calib.stage1 fit record, pulls: honesty checks}} after every muon.

Run: python3 closure/cosmic/run_stage1.py --muons 20 --first 0 --truth <truth.npz> --out x_0.npy
"""
import argparse
import glob
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

import common as C
C.full_precision()
from calib.stage1 import Stage1, Noise, to_global_mm, perp, spline_matrix, recomb, recomb_inv, recomb_slope
from calib import muon as MUON
from calib.truth import Truth
from tools.simulation import DetectorSimulator

ap = argparse.ArgumentParser()
ap.add_argument('--muons', type=int, default=8)
ap.add_argument('--first', type=int, default=0, help='index of the first muon (array splitting)')
ap.add_argument('--ids', type=int, nargs='*', default=None, help='explicit muon ids (overrides --first/--muons)')
ap.add_argument('--post-window', type=float, default=0.06, help='readout window past max drift (fraction)')
ap.add_argument('--mask-margin', type=float, default=5.0,
                help='cm: keep apparent points past the anode/cathode (true track is inside; SCE pushes it out)')
ap.add_argument('--nseg', type=int, default=12960, help='deposits per muon (generation and fit)')
ap.add_argument('--group', type=int, default=24, help='deposits per charge parameter')
ap.add_argument('--node-cm', type=float, default=2.5, help='spline node spacing')
ap.add_argument('--coarse-cm', default='20,7.5', help='coarse-to-fine: node spacings (cm) fitted first, e.g. 20,7.5; each starts from the previous curve; "": off')
ap.add_argument('--iters', type=int, default=10)
ap.add_argument('--ladders', default=None, help='several coarse-to-fine ladders per start, ";"-separated (e.g. "20,7.5;7.5;" = 20->7.5->node, '
                '7.5->node, node only); every (start, ladder) is fitted and the lowest final image chi2 kept (data only). Default: --coarse-cm')
ap.add_argument('--iters-final', type=int, default=30, help='LM iterations at the final node spacing (0: --iters)')
ap.add_argument('--kappa', type=float, default=0.048, help='cm: Landau ruler variance per cm')
ap.add_argument('--noise', type=float, default=1.0)
ap.add_argument('--init-mm', type=float, default=1.0, help='start: truth + this rms (mm)')
ap.add_argument('--start', default='truth', choices=['truth', 'hits'], help="'hits': truth-free start (calib.hitinit polyline from the thresholded "
                'images, nominal 2.1 MeV/cm charge, length from the polyline)')
ap.add_argument('--hit-thr', type=float, default=5.0, help='--start hits: pixel threshold in noise sd')
ap.add_argument('--end-scan', action=argparse.BooleanOptionalAction, default=True, help='--start hits: place the ends by a 1D image-chi2 scan')
ap.add_argument('--qstart-ux', type=float, default=0.0, help='--start hits: for |direction x| below this, also build the start on the '
                'charge-matched curve (calib.hitinit init=charge) and keep the lower start image chi2 (0: off)')
ap.add_argument('--reg-scan', type=float, default=0.0, help='after each node-spacing stage: scan both ends along the track over '
                '+-this many charge groups (steps of half a group), the group charges re-gridded so each keeps its physical position '
                '(the move LM cannot make: end + every charge together), keep the minimum of image chi2 + charge prior; '
                'after the last stage, refit if an end moved. 0: off')
ap.add_argument('--taps-tol', type=float, default=1e-3, help='precision kernel truncation')
ap.add_argument('--cap-patches', type=int, default=135, help='Stage1 cap_patches: pixel table size per plane, in response patches')
ap.add_argument('--dch', type=int, default=32)
ap.add_argument('--truth', required=True, help='truth field (calib.truth.make_field)')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='')
ap.add_argument('--resume', default='', help='glob of earlier outputs of the same muons and settings: their muons are kept, not refitted')
# generation-only physics (the fit keeps the nominal simulator): model-mismatch tests
ap.add_argument('--fit-scale', default='', help='image model at SimParams x factors, e.g. velocity_cm_us=1.00195,lifetime_us=0.9 '
               '(re-linearisation at a stage-2 estimate); sensitivities are relative to it')
ap.add_argument('--gen-lifetime', type=float, default=1.0, help='images rendered with electron lifetime x this')
ap.add_argument('--gen-velocity', type=float, default=1.0, help='images rendered with drift velocity x this')
ap.add_argument('--gen-diffusion', type=float, default=1.0, help='images rendered with both diffusion coefficients x this')
ap.add_argument('--gen-noise', type=float, default=1.0, help='image noise x this (the fit assumes --noise)')
ap.add_argument('--gen-gain', type=float, default=1.0, help='charge gain x this (all collected charge)')
ap.add_argument('--gen-alpha', type=float, default=0.93, help="images: Modified Box alpha (recombination at the local |E|)")
ap.add_argument('--gen-beta', type=float, default=0.212, help="images: Modified Box beta (kV/cm g/cm^2 / MeV)")
ap.add_argument('--sens', default='lifetime_us,velocity_cm_us,diffusion_trans_cm2_us,diffusion_long_cm2_us',
                help='SimParams fields whose stage-1 sensitivities are exported (Stage1.sensitivity); "": none')
args = ap.parse_args()
SENS = [v for v in args.sens.split(',') if v]
LX, LY, LZ = C.BOX
NSEG, GRP = args.nseg, args.group
assert NSEG % GRP == 0
NG = NSEG // GRP
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


PT = Truth(args.truth, C.BOX, T=C.T_K)
FIT_SCALE = {k: float(v) for k, v in (kv.split('=') for kv in args.fit_scale.split(',') if kv)}
# Velocity is an exact transformation of the image model: at fixed drift time t the model places a deposit at apparent
# x = v_fit t, so the image rendered at the generator velocity is the model's image of the curve stretched by
# S_APP = v_fit / v_gen in x (distance from the anode). The truth start curve and the volume mask live in that frame;
# the stretched curve reaches S_APP x the drift length, so the mask margin grows by (S_APP - 1) LX.
S_APP = FIT_SCALE.get('velocity_cm_us', 1.) / args.gen_velocity
MASK_CM = args.mask_margin + max(S_APP - 1., 0.) * LX
sim = DetectorSimulator(C.wire_cfg(args.post_window), include_track_hits=False, differentiable=True, n_segments=NSEG, iterate_mode='scan',
                        segment_mask_margin_cm=MASK_CM)
noise = Noise(sim.config, args.noise, args.taps_tol)
_P = sim.default_sim_params
PRM_FIT = _P._replace(**{k: getattr(_P, k) * v for k, v in FIT_SCALE.items()})
S1 = Stage1(sim, noise, nseg=NSEG, group=GRP, node_cm=args.node_cm, iters=args.iters, kappa=args.kappa,
            cap_patches=args.cap_patches, dch=args.dch, prm=PRM_FIT, log=log)
NPL = sim.config.volumes[0].n_planes
if FIT_SCALE: log(f'[fit-scale] image model at {FIT_SCALE} x nominal; apparent-x stretch of the start/truth curve {S_APP:.6g}, '
                  f'volume mask margin {MASK_CM:.2f} cm')


def app_mm(ra):                                               # true apparent curve in the fit model's frame (simulator mm)
    return to_global_mm(ra * np.array([S_APP, 1., 1.]), LZ)


PRM_GEN = _P._replace(velocity_cm_us=_P.velocity_cm_us * args.gen_velocity, lifetime_us=_P.lifetime_us * args.gen_lifetime,
                      diffusion_trans_cm2_us=_P.diffusion_trans_cm2_us * args.gen_diffusion,
                      diffusion_long_cm2_us=_P.diffusion_long_cm2_us * args.gen_diffusion)
gen_forward = jax.jit(lambda pos, de, dx: sim.forward_segments(PRM_GEN, pos, de, dx))
if (args.gen_lifetime, args.gen_velocity, args.gen_diffusion, args.gen_noise, args.gen_gain, args.gen_alpha, args.gen_beta) != (1., 1., 1., 1., 1., 0.93, 0.212):
    log(f'[mismatch] images: lifetime x{args.gen_lifetime}, velocity x{args.gen_velocity}, diffusion x{args.gen_diffusion}, '
        f'noise x{args.gen_noise}, gain x{args.gen_gain}, alpha {args.gen_alpha} beta {args.gen_beta}; fit: {FIT_SCALE or "nominal"}')
if args.start == 'hits':
    from calib.hitinit import probe_geometry, hit_start, scan_ends
    _cfg = C.wire_cfg(args.post_window); TICK_MM = _cfg['simulation']['drift']['velocity'] / _cfg['readout']['sampling_rate']
    GEO, _res = probe_geometry(lambda *a: S1.forward(*(jnp.asarray(x) for x in a)), NSEG, TICK_MM)
    log(f'[hits] affine wire/tick map probed: max residual {_res:.3f} (wire/tick units); tick {TICK_MM:.4f} mm')


# ---- truth -------------------------------------------------------------------------------------
def clip(p, u, min_len=50.):
    lo = np.array([0., -LY / 2, 0.]); hi = np.array([LX, LY / 2, LZ])
    t0, t1 = -np.inf, np.inf
    for a in range(3):
        if abs(u[a]) < 1e-12:
            if not lo[a] <= p[a] <= hi[a]: return None
            continue
        ta, tb = sorted(((lo[a] - p[a]) / u[a], (hi[a] - p[a]) / u[a]))
        t0, t1 = max(t0, ta), min(t1, tb)
    return (p + t0 * u, t1 - t0) if t1 - t0 > min_len else None


def muon_p(i, L_cm=0.):
    """entry momentum from the spectrum (calib.muon.SPECTRUM), redrawn until the muon's CSDA range exceeds the chord."""
    rp = np.random.RandomState(700000000 + 1000 * args.seed + i); p = 0.
    sp = MUON.SPECTRUM
    while p < sp['pmin'] or float(MUON.csda_range(np.log(p))) <= L_cm: p = sp['median'] * np.exp(sp['sd'] * rp.standard_normal())
    return p


def make_muon(i, attempt=0):
    rng = np.random.RandomState(1000 * args.seed + i + 100000 * attempt)
    while True:
        cz = rng.uniform() ** 0.25
        sz = np.sqrt(1 - cz * cz); ph = rng.uniform(0, 2 * np.pi)
        u = np.array([sz * np.cos(ph), -cz, sz * np.sin(ph)])
        p = np.array([rng.uniform(-LX, 2 * LX), LY / 2, rng.uniform(-LZ / 2, 1.5 * LZ)]) - u * 300.
        r = clip(p, u)
        if r is not None: break
    p0, L = r
    pmu = muon_p(i, L); lp = np.log(pmu)
    NF = 8 * NSEG                                              # continuous truth, finely sampled in true length
    sf = np.linspace(0., L, NF); dsf = L / (NF - 1)
    e1, e2 = perp(u)
    th2 = np.asarray(MUON.theta2_along(lp, jnp.asarray(0.5 * (sf[1:] + sf[:-1]), jnp.float32)), float)[:, None]
    th = np.cumsum(np.sqrt(th2 * dsf) * rng.standard_normal((NF - 1, 2)), 0)
    m = np.concatenate([np.zeros((1, 2)), np.cumsum(th * dsf, 0)])
    rf = p0 + sf[:, None] * u + m[:, :1] * e1 + m[:, 1:] * e2
    ins = np.all((rf >= np.array([0., -LY / 2, 0.]) - 1e-6) & (rf <= np.array([LX, LY / 2, LZ]) + 1e-6), 1)
    nf = int(np.argmin(ins)) if not ins.all() else NF
    rf, sf = rf[:nf], sf[:nf]; L = float(sf[-1])
    if L < 50.: return make_muon(i, attempt + 1)               # exits within 50 cm: redraw
    af = rf + PT.D(rf)
    Emf = PT.emag(rf)
    A, B = af[0], af[-1]; tf = (af - A) @ (B - A) / ((B - A) @ (B - A))
    tf = np.maximum.accumulate(tf)
    tk = np.linspace(0., 1., NSEG)
    ra = np.stack([np.interp(tk, tf, af[:, k]) for k in range(3)], 1)
    rt = np.stack([np.interp(tk, tf, rf[:, k]) for k in range(3)], 1)
    te = np.concatenate([[0.], 0.5 * (tk[1:] + tk[:-1]), [1.]])
    gl = GRP * L / NSEG
    z = rng.standard_normal(NG)
    z = (-np.log(z ** 2) - (np.euler_gamma + np.log(2))) / (np.pi / np.sqrt(2))   # Moyal, std 1
    qg = np.maximum(1 + np.sqrt(args.kappa / gl) * z, 0.05)
    # collected charge per cell: the local CSDA mean dE/dx at the cell's true path length x fluctuation, recombined by
    # Modified Box at the local field, x true length. The simulator steps all have one dx (apparent-uniform cells,
    # stretched by SCE): the deposit is the one that renders that charge.
    d0 = np.asarray(MUON.dedx_along(lp, jnp.asarray(np.interp(0.5 * (te[1:] + te[:-1]), tf, sf), jnp.float32)), float)
    dedx = d0 * np.repeat(qg, GRP); dx_mm = 10 * L / (NSEG - 1)
    Ec = np.interp(0.5 * (te[1:] + te[:-1]), tf, Emf) / 1000.   # kV/cm per cell
    lt = np.diff(np.interp(te, tf, sf))
    Qc = args.gen_gain * np.maximum(dedx * recomb(dedx, 10., args.gen_alpha, args.gen_beta, E_kVcm=Ec), 0.) * lt
    de = recomb_inv(Qc, dx_mm)
    s_true = np.interp(tk, tf, sf)
    return dict(p0=p0, u=u, L=L, s=s_true, rt=rt, ra=ra, qg=qg, de=de, dx_mm=dx_mm, Qc=Qc, p=pmu, dedx0=float(np.mean(d0)))


def observe(mu, i):
    S = gen_forward(jnp.asarray(to_global_mm(mu['ra'], LZ), jnp.float32), jnp.asarray(mu['de'], jnp.float32),
                    jnp.float32(mu['dx_mm']))
    key = jax.random.PRNGKey(7000 + args.seed)
    obs = [np.asarray(S[pl] + args.gen_noise * noise.sample(jax.random.fold_in(key, 100 * i + pl), pl, S[pl].shape[0]), np.float32)
           for pl in range(NPL)]
    return obs, [np.asarray(x) for x in S]


def pulls(mu, f):
    """Honesty checks: (1) fitted curve vs true apparent curve, transverse, at ~2 cm spacing;
    (2) end points; (3) cumulative charge. Covariances from H^-1 (finite-difference propagation)."""
    th = f['theta']; P = len(th); Cv = np.linalg.inv(f['H'])[:P, :P]
    ag = app_mm(mu['ra'])
    NN, tn = f['NN'], f['tn']; E = np.stack([f['e1'], f['e2']])

    def nodes_np(t):
        A, B = t[0:3], t[3:6]
        off = np.concatenate([np.zeros((1, 2)), t[6:6 + 2 * NN].reshape(NN, 2), np.zeros((1, 2))])
        return A[None] + tn[:, None] * (B - A)[None] + off @ E

    step = max(1, int(round(20.0 / mu['dx_mm'])))
    Q = ag[np.arange(step, NSEG - step, step)]
    SMd = spline_matrix(tn, np.linspace(0., 1., 4 * NSEG))

    def perp_rows(dv):
        a = np.where((np.abs(dv[:, 0]) < 0.9)[:, None], np.array([1., 0, 0]), np.array([0, 1., 0]))
        e1 = np.cross(dv, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        return e1, np.cross(dv, e1)

    def res_seg(a, b):                                     # residual of each check point vs ITS segment
        ab = b - a
        tt = np.clip(np.einsum('ij,ij->i', Q - a, ab) / np.einsum('ij,ij->i', ab, ab), 0, 1)
        dq = Q - (a + tt[:, None] * ab)
        w1, w2 = perp_rows(ab / np.linalg.norm(ab, axis=1, keepdims=True))
        return np.stack([np.einsum('ij,ij->i', dq, w1), np.einsum('ij,ij->i', dq, w2)], 1).ravel()

    Pn = SMd @ nodes_np(th); a_, ab_ = Pn[:-1], Pn[1:] - Pn[:-1]; abab = np.einsum('ij,ij->i', ab_, ab_)
    ks = np.empty(len(Q), int)
    for c0 in range(0, len(Q), 16):                        # nearest segment, frozen for the FD Jacobian
        dqa = Q[c0:c0 + 16][:, None, :] - a_[None]
        tt = np.clip(np.einsum('qij,ij->qi', dqa, ab_) / abab[None], 0, 1)
        ks[c0:c0 + 16] = np.argmin(np.linalg.norm(dqa - tt[..., None] * ab_[None], axis=2), axis=1)
    Sa, Sb = SMd[ks], SMd[ks + 1]
    trans_res = lambda t: res_seg(Sa @ nodes_np(t), Sb @ nodes_np(t))
    r0 = trans_res(th)
    Gm = np.zeros((len(r0), P)); h = 1e-3
    for k in range(6 + 2 * NN):
        e = np.zeros(P); e[k] = h
        Gm[:, k] = (trans_res(th + e) - trans_res(th - e)) / (2 * h)
    Cr = Gm @ Cv @ Gm.T
    sd = np.sqrt(np.diag(Cr))
    ev, EV = np.linalg.eigh(Cr); keep = ev > 1e-9 * ev.max()
    chi_t = float(((EV.T @ r0)[keep] ** 2 / ev[keep]).sum())
    zA = (th[0:3] - ag[0]) / np.sqrt(np.diag(Cv)[0:3]); zB = (th[3:6] - ag[-1]) / np.sqrt(np.diag(Cv)[3:6])
    iq0 = 6 + 2 * NN; Cq = Cv[iq0:, iq0:]
    pf = f['pos_fit']
    true_cum = np.cumsum(mu['de'] * recomb(mu['de'], mu['dx_mm'])); fit_cum = np.cumsum(f['de_fit'] * recomb(f['de_fit'], f['dx_fit']))
    dQ = recomb_slope(f['de_fit'], f['dx_fit'])
    st = max(1, int(round(100.0 / mu['dx_mm']))); mk = np.arange(st, NSEG - 1, st)
    jf = np.argmin(np.linalg.norm(pf[None] - ag[mk][:, None], axis=2), axis=1)
    rc = fit_cum[jf] - true_cum[mk]
    Tm = np.zeros((len(mk), NG)); w = dQ / GRP
    for r_, j in enumerate(jf):
        np.add.at(Tm[r_], np.arange(j + 1) // GRP, w[:j + 1])
    zc = rc / np.sqrt(np.einsum('ij,jk,ik->i', Tm, Cq, Tm))
    return dict(trans_res=r0, trans_sd=sd, chi_trans=chi_t, ndof_trans=int(keep.sum()), zA=zA, zB=zB, cum_res=rc, cum_z=zc)


def regrid_q(pos_old, q_old, pos_new, m):
    """group charges for deposits at pos_new that keep the charge in place: each new deposit takes the charge of the group
    of the nearest old deposit (m past the old ends); a new group is the mean over its deposits."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(pos_old).query(pos_new)
    step = np.median(np.linalg.norm(np.diff(pos_old, axis=0), axis=1))
    qd = np.asarray(q_old, float)[j // GRP]; qd[((j == 0) | (j == len(pos_old) - 1)) & (d > step)] = m
    return qd.reshape(NG, GRP).mean(1)


def inplace(t_old, pos_old, A, B, cv, m):
    """theta with new ends A, B whose curve stays where the old one was (deposits pos_old): node offsets least-squares
    fitted to the old deposits between the new ends (frame e1, e2 of cv), group charges kept in place (regrid_q)."""
    NN, P = cv['NN'], cv['P']; d = B - A; tk = (pos_old - A) @ d / (d @ d); k = (tk > 0) & (tk < 1)
    E = np.asarray(cv['data'][2], float); rel = (pos_old[k] - A - tk[k, None] * d) @ E.T
    SMk = spline_matrix(cv['tn'], tk[k])[:, 1:-1]; off = np.linalg.lstsq(SMk, rel, rcond=None)[0]
    t = np.asarray(t_old, float).copy(); t[0:3], t[3:6], t[6:6 + 2 * NN] = A, B, off.ravel()
    pad = jnp.asarray(np.concatenate([t, np.zeros(cv['Pb'] - P)]), jnp.float32)
    pos = np.asarray(S1._segs(pad, *cv['data'])[0], float)
    t[6 + 2 * NN:P] = regrid_q(pos_old, t_old[6 + 2 * NN:P], pos, m)
    return t, pos


def solve_q(t, cv, KO, L_cm, iters=2):
    """re-solve the group charges (and their prior mean m) at fixed geometry: the image is linear in the charges, so a
    Newton step on the (charges, m) block of image chi2 + charge prior; returns (theta, m)."""
    NN, P = cv['NN'], cv['P']; iq = slice(6 + 2 * NN, P); t = np.asarray(t, float).copy(); m = float(t[iq].mean())
    sr = np.sqrt(S1.kappa / (GRP * L_cm / (NSEG - 1)))
    pad = lambda t_: jnp.asarray(np.concatenate([t_, np.zeros(cv['Pb'] - P)]), jnp.float32)
    for _ in range(iters):
        G, g, _, _ = S1._ne(pad(t), cv['data'], KO); G = np.asarray(G, np.float64)[iq, iq]; g = np.asarray(g, np.float64)[iq]
        sg = sr * m; r = (t[iq] - m) / sg; Jm = -np.ones(NG) / sg
        H = np.zeros((NG + 1, NG + 1)); H[:NG, :NG] = G + np.eye(NG) / sg ** 2; H[:NG, -1] = H[-1, :NG] = Jm / sg; H[-1, -1] = Jm @ Jm
        b = np.concatenate([g + r / sg, [Jm @ r]]); st = -np.linalg.solve(H, b)
        t[iq] += st[:NG]; m += st[-1]
    return t, m


def reg_scan(f, obs, L_cm, KO=None, tag=''):
    """the along-track registration scan (--reg-scan) at fit f: move each end along the track over +-args.reg_scan groups
    (half-group steps; A first with B fixed, then B at the best A) with the curve kept where it is (node offsets refitted
    to the old deposits) and the charges kept in place, the charges then re-solved at that geometry; keep the lowest
    image chi2 + charge prior. Returns (A, B, charges, deposit positions, moved?)."""
    NN = f['NN']; cv = S1.curve_nn(NN, f['e1'], f['e2']); P, data = cv['P'], cv['data']; iq = slice(6 + 2 * NN, P)
    pad = lambda t: jnp.asarray(np.concatenate([t, np.zeros(cv['Pb'] - P)]), jnp.float32)
    if KO is None: KO = tuple(jnp.asarray(noise.apply_K(np.asarray(o, np.float64), pl), jnp.float32) for pl, o in enumerate(obs))
    th0 = np.asarray(f['theta'], float); sr = np.sqrt(S1.kappa / (GRP * L_cm / (NSEG - 1)))
    A, B = th0[:3], th0[3:6]; u = (B - A) / np.linalg.norm(B - A)
    pos0 = np.asarray(S1._segs(pad(th0), *data)[0], float); gl = np.linalg.norm(np.diff(pos0, axis=0), axis=1).sum() / NG

    def cost(t):
        q = t[iq]; m = q.mean()
        return float(np.sum(np.asarray(S1._lo(pad(t), data, KO)[0], np.float64))) + float(np.sum(((q - m) / (sr * m)) ** 2))

    def at(dA, dB):
        t, pos = inplace(th0, pos0, A + dA * gl * u, B + dB * gl * u, cv, th0[iq].mean())
        c = cost(t); ts, _ = solve_q(t, cv, KO, L_cm); cs = cost(ts)
        return (cs, ts, pos) if cs < c else (c, t, pos)
    grid = np.arange(-args.reg_scan, args.reg_scan + 1e-9, 0.5)
    C0 = cost(th0); best = (C0, th0, pos0, 0., 0.)
    for dA in grid:
        if dA == 0: continue
        c, t, pos = at(dA, 0.)
        if c < best[0]: best = (c, t, pos, dA, 0.)
    dA = best[3]
    for dB in grid:
        if dB == 0: continue
        c, t, pos = at(dA, dB)
        if c < best[0]: best = (c, t, pos, dA, dB)
    c, t, pos, dA, dB = best; moved = dA != 0 or dB != 0
    log(f'  {tag} reg-scan: ends moved A {dA:+.1f} B {dB:+.1f} groups ({dA * gl:+.2f} / {dB * gl:+.2f} mm); image+prior {C0:.1f} -> {c:.1f} ({c - C0:+.1f})')
    return t[0:3], t[3:6], t[iq], pos, moved


def save(res):                                               # atomic: a job killed mid-write leaves the previous file
    tmp = args.out[:-4] + f'.tmp{os.getpid()}.npy'; np.save(tmp, res, allow_pickle=True); os.replace(tmp, args.out)


IDS = list(args.ids if args.ids else range(args.first, args.first + args.muons))
RES = {}
for fp in sorted(glob.glob(args.resume)) if args.resume else []:   # muons already fitted by earlier jobs of this task
    try: R0 = np.load(fp, allow_pickle=True).item()
    except Exception as e: log(f'[resume] {fp}: unreadable ({type(e).__name__}), skipped'); continue
    new = {i: r for i, r in R0.items() if i in IDS and i not in RES}; RES.update(new)
    log(f'[resume] {fp}: {len(new)} muons kept {sorted(new)}')
for i in IDS:
    if i in RES: continue
    t0 = time.time()
    mu = make_muon(i)
    try:                                                      # one bad muon must not cost the batch
        obs, S = observe(mu, i)
        rng = np.random.RandomState(50000 + i)
        ag = app_mm(mu['ra'])
        if args.start == 'hits':
            A0, B0, ag0, L0, hi = hit_start(obs, GEO, TICK_MM, NSEG, thr=args.hit_thr, rng=rng)
            if L0 > 700.: raise RuntimeError(f'hit start longer than the box diagonal ({L0:.0f} cm)')
            m0 = 2.1 * L0 / (NSEG - 1) * GRP                        # nominal MIP, MeV per group
            q0 = np.full(NG, m0); jit = None
            _KO = [None]
            def _c2(p_):
                c_, _KO[0] = S1.start_chi2(obs, p_[0], p_[-1], L0, p_, q0, _KO[0]); return c_
            _ux = abs((B0 - A0)[0]) / np.linalg.norm(B0 - A0)
            if _ux < args.qstart_ux:                                # near-isochronous: also the charge-matched start; keep the lower start chi2
                _q = hit_start(obs, GEO, TICK_MM, NSEG, thr=args.hit_thr, rng=np.random.RandomState(50000 + i), init='charge')
                _ch, _cq = _c2(ag0), _c2(_q[2])
                log(f'  muon {i} [hits]: |u_x| {_ux:.3f}: start chi2 polyline {_ch:.0f}, charge-matched {_cq:.0f} -> '
                    + ('charge-matched' if _cq < _ch else 'polyline'))
                if _cq < _ch:
                    A0, B0, ag0, L0, hi = _q
                    m0 = 2.1 * L0 / (NSEG - 1) * GRP; q0 = np.full(NG, m0); _KO[0] = None   # the charge start at its own length
            starts = [(A0, B0, ag0, L0)]
            if args.end_scan:                                       # second start: ends at the minimum of the start's image chi2
                ag1, dA_, dB_ = scan_ends(_c2, ag0, NSEG)
                starts.append((ag1[0].copy(), ag1[-1].copy(), ag1, np.linalg.norm(np.diff(ag1, axis=0), axis=1).sum() / 10))
                log(f'  muon {i} [hits]: end scan moved A {dA_:+.1f} mm, B {dB_:+.1f} mm (second start)')
            dtr = np.linalg.norm(ag0[:, None, :] - ag[None, ::4, :], axis=-1).min(1)   # start vs true apparent curve (diagnostic)
            log(f'  muon {i} [hits]: {hi["K"]} nodes, hits per plane {hi["nhits"]}, residual rms {hi["rms_mm"]:.2f} mm | '
                f'vs truth: ends {np.linalg.norm(A0 - ag[0]):.1f}/{np.linalg.norm(B0 - ag[-1]):.1f} mm, curve p50/max {np.median(dtr):.1f}/{dtr.max():.1f} mm, '
                f'length {L0:.1f} vs {mu["L"]:.1f} cm')
        else:
            A0 = ag[0] + args.init_mm * rng.standard_normal(3); B0 = ag[-1] + args.init_mm * rng.standard_normal(3)
            m0 = float(np.mean(mu['de'])) * GRP                         # MeV per group
            q0 = mu['de'].reshape(NG, GRP).sum(1) if args.init_mm == 0 else np.full(NG, m0)
            ag0, L0 = ag, (mu['L'] if S_APP == 1 else np.linalg.norm(np.diff(ag, axis=0), axis=1).sum() / 10); jit = lambda sh: args.init_mm * rng.standard_normal(sh)
            starts = [(A0, B0, ag0, L0)]
        c_true = 0.                                           # <O-S, K(O-S)> at the true deposits (diagnostic)
        for pl, (o, s) in enumerate(zip(obs, S)):
            o, s = np.asarray(o, np.float64), np.asarray(s, np.float64); ko = noise.apply_K(o, pl)
            c_true += float(np.sum(o * ko)) - 2 * float(np.sum(s * ko)) + noise.quad_K(s, pl)
        ladders = [[float(v) for v in ld.split(',') if v.strip()] + [args.node_cm]
                   for ld in (args.ladders.split(';') if args.ladders is not None else [args.coarse_cm])]
        best = None; nfit = len(starts) * len(ladders)
        for js, st_ in enumerate(starts):                     # several starts x ladders: keep the lowest final image chi2
            for jl, levels in enumerate(ladders):
                A0, B0, pts, L0 = st_; q_, m_ = q0, m0
                rng_j = np.random.RandomState(50000 + i); rng_j.standard_normal(6)   # the same node jitter for every ladder (after A0, B0's draws)
                jit_ = (lambda sh: args.init_mm * rng_j.standard_normal(sh)) if jit is not None else None
                for k, nc in enumerate(levels):               # the start jitter goes on the first (coarsest) nodes only
                    S1.node_cm = nc
                    if args.iters_final: S1.iters = args.iters_final if k == len(levels) - 1 else args.iters
                    f = S1.fit(obs, A0, B0, L0, pts, q_, m_, tag=f'muon {i} [{nc:g} cm]' if len(levels) > 1 else f'muon {i}',
                               off_jitter=jit_ if k == 0 else None)
                    th = f['theta']; A0, B0 = th[:3], th[3:6]; q_, m_ = th[6 + 2 * f['NN']:], f['m']; pts = f['pos_fit']
                    if args.reg_scan > 0:
                        A0, B0, q_, pts, mv = reg_scan(f, obs, L0, tag=f'muon {i} [{nc:g} cm]')
                        if mv and k == len(levels) - 1:     # the last stage: refit from the registered state
                            f = S1.fit(obs, A0, B0, L0, pts, q_, m_, tag=f'muon {i} [{nc:g} cm, registered]')
                f['ladder'] = ','.join(f'{v:g}' for v in levels)
                if nfit > 1: log(f'  muon {i}: start {js} ladder {f["ladder"]} final image chi2 {f["chi2_img"]:.1f}')
                if best is None or f['chi2_img'] < best['chi2_img']: best = f
        f = best
        if SENS: f['sens'] = S1.sensitivity(f, obs, SENS)
        log(f'  muon {i}: chi2 at the TRUE deposits {c_true:.1f}; fit start {f["chi2_start"]:.1f}')
        pz = pulls(mu, f)
    except Exception as e:
        log(f'== muon {i}: FAILED {type(e).__name__}: {str(e)[:160]}')
        continue
    tz = pz['trans_res'] / pz['trans_sd']
    log(f'== muon {i}: L {mu["L"]:.0f} cm, NN {f["NN"]} | image chi2 {f["chi2_img"]:.0f} vs pixels {f["npix"]} '
        f'(noise expectation {f["exp_noise"]:.0f}, excess {f["chi2_img"] - f["exp_noise"]:+.0f}) | transverse: pull rms {np.sqrt(np.mean(tz ** 2)):.2f}, '
        f'chi2 {pz["chi_trans"]:.0f}/{pz["ndof_trans"]}, sd median {np.median(pz["trans_sd"]):.3f} mm | '
        f'ends z {np.round(np.concatenate([pz["zA"], pz["zB"]]), 1).tolist()} | cum charge z rms '
        f'{np.sqrt(np.mean(pz["cum_z"] ** 2)):.2f}, mean z {np.mean(pz["cum_z"]):+.2f} | {time.time() - t0:.0f} s')
    f['fit_scale'] = FIT_SCALE
    RES[i] = dict(mu=mu, fit=f, pulls=pz)
    if args.out: save(RES)
if args.out: save(RES)
log(f'done: {len(RES)} muons saved to {args.out}')
