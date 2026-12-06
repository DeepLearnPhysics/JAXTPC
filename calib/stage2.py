"""Stage 2: the field coefficients c (and global parameters) from all muons' stage-1 summaries (GPU, float32).

Per muon (frame F, cm), with the stage-1 summary (y, Cy: apparent points; Q, CQ: cumulative collected charge at
them) and CRT end points:
  * the muon's log entry momentum l (GeV; a nuisance) sets its physics along the track (calib.muon: CSDA energy loss with
    the PDG muon table): the mean dE/dx at each point and the scattering angle density;
  * point k sits at true path length s_k (a nuisance per point) from the entry along the track:
    q_k = p0 + s_k u + MCS offsets (Gamma kappa in a fixed transverse frame, kappa ~ N(0, I), Gamma Gamma' = the
    scattering covariance at the CSDA momentum along the track, at the muon's 'lm', see set_lm); with a stage-1 summary
    (knots 'tn') the points are stage 1's spline fit of the scattered path, so their offsets are A x (the path's offsets
    on a fine grid), A = calib.stage1.smoothing_operator: Gamma Gamma' = A C A' (the CRT ends stay true path points);
  * apparent point y_k = q_k + D(q_k; c);
  * collected charge between consecutive points dQ_k = M(q_k) (s_k - s_{k-1}): M = gain x <d R(d, E(q_k), angle)>, the
    simulator's own recombination (tools.recombination.compute_quanta, any model) averaged over the per-group dE/dx
    fluctuations d = dedx(l, s_k) x Moyal (variance kappa per cm, the generator's); E from the SAME field c. The rows are
    whitened by the stage-1 charge covariance plus the Landau variance;
  * the muon's own scattering information on l (set_l_prior: a Gaussian row, from the scattering evidence in l);
  * CRT: true entry/exit points (sd ``crt_cm``), the exit tied to the last point.
Every derivative of M (in l, s, E, the globals) is by autodiff. Gauss-Newton on c with every muon's nuisances (track p0,
u, l; s; kappa) profiled: per muon the whitened system [residual | nuisances | field] is reduced by QR of the nuisance
block, giving F = Wp' Wp, g = Wp' rp, chi2 = rp' rp, summed over muons on the device. The scattering offsets are
integrated out rather than maximised (the Laplace marginal: + log det of their curvature block, whose field gradient
is added to g): profiling them biases the field. The tracks are moved by Levenberg-Marquardt passes on the exact
traced field before each field step.

Muons are grouped in buckets of equal padded point count nb (padding inert: zero data rows, identity priors) and
processed in batches; D and its Jacobians stay on the device.
"""
import os
import time

import numpy as np
import scipy.linalg as SL
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from calib import muon as MUON
from calib import mcs as MCS
from calib.charge import collected, model_of
from calib.frame import perp, perp_v, perp_j
from calib.stage1 import smoothing_operator
from tools.physics import safe_norm, track_field_angle

NT = 6                                                    # track nuisances: p0 (3), u (2), l (the muon's log entry momentum, GeV)
ALONG_CM = 20e-4                                          # point sd along the track (conditioning; see prepare)
# globals whose image information is absorbed by stage 1's free group charges (the electron lifetime only rescales the
# collected charge along the track), so their profiled image information is residue. Measured with stage 1's float64 Gram
# sensitivity (PSD) on the 50-muon closure stage-1 set: Sphi_ll / Hpp_ll summed 3.3e-6 (per muon median 5.1e-6, p10 1e-6,
# p90 1e-4; velocity 0.19, the diffusions 0.73, 0.81), and per muon it does not grow with |u_x| (Spearman -0.19), as a
# within-group attenuation signal would. Their information comes from the charge rows (jq) only.
NO_IMAGE = ('lifetime_us',)
L_FREE_SD = 3.0                                           # 'free' l: sd in ln p (keeps l defined where dE/dx saturates)


def per_muon(fn, items):
    """[fn(x) for x in items] in a thread pool with single-threaded BLAS (small per-muon matrices: BLAS threads only cost,
    measured 3.7x on 4 cores; numpy releases the GIL in its kernels)."""
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1), ThreadPoolExecutor(min(16, max(1, len(os.sched_getaffinity(0))))) as ex:
        return list(ex.map(fn, items))


EIG_FLOOR = 1e-6                                          # smallest curvature eigenvalue kept in the Jacobi-scaled Newton system


def scaled_eig(A):
    """(d, w, V): Jacobi scaling d = diag(A)^-1/2 and the eigen-decomposition of d A d (callers floor w at EIG_FLOOR).
    The field prior's eigenvalues span 1e-15 .. 1e-7 while the globals' information reaches 2e9 (unscaled condition ~1e19);
    and F, accumulated in float32 on the device, is not exactly positive semi-definite in the directions the data and the
    prior hardly constrain (scaled eigenvalues down to < 0 measured): there the curvature is floored (a modified Newton
    step: those directions keep the descent sign, never inverted)."""
    d = 1 / np.sqrt(np.abs(np.diag(A)))
    w, V = np.linalg.eigh(A * np.outer(d, d))
    return d, w, V


def inv_scaled(A):
    """A^-1 (scaled, floored: scaled_eig)."""
    d, w, V = scaled_eig(A)
    return (V / np.maximum(w, EIG_FLOOR)) @ V.T * np.outer(d, d)


def bucket(n, step=64):
    return int(step * np.ceil(n / step))


def batch_size(nb, K, budget=1.2e9):
    per = (6 * nb + 10) * (3 * nb + 10 + K) * 4 * 5          # A, Q, Wp, temporaries (float32)
    return int(max(4, min(128, budget // per)))


def track_points(st, tr):
    """Model points q (nb, 3) of one muon at its track (line at path lengths s + MCS offsets)."""
    p0, u, a, s, k = tr[:5]
    nb = st['mask'].shape[0]
    e1, e2 = st['E'][0], st['E'][1]; G = st['Gm'][:nb]
    return p0 + s[:, None] * u + (G @ k[:nb + 2])[:, None] * e1 + (G @ k[nb + 2:])[:, None] * e2


class Charge:
    """Mean collected charge per true cm, M(a, E, u; phi, gl) = gain x <d R(d, |E|, angle(u, E))>, MeV/cm, with the
    simulator's recombination (calib.charge.collected: tools.recombination.compute_quanta) and parameters ``recomb_params``
    (ModifiedBoxParams / EMBParams: the model is their type). Globals (logarithmic, x exp(phi)): 'gain' and any field of
    recomb_params (alpha, beta; alpha, beta_90, R for EMB). d = dedx0 exp(a) x calib.muon.landau_factor(z, kappa, gl), z over
    nq quantiles of the standardised Moyal (the per-group dE/dx fluctuations of the closure generator, variance ``kappa`` per
    cm; gl the charge-group length, cm). The track-field angle is tools.physics.track_field_angle. ``stats``: the group
    charge's mean and relative variance at the nominal globals (recombination compresses the dE/dx fluctuations: the
    variance of d R(d), not of d, is the charge rows' Landau term)."""

    def __init__(self, gnames, recomb_params, *, kappa, dedx0=2.1, nq=256):
        from scipy.special import ndtri
        self.rp, self.model, self.dedx0, self.kappa = recomb_params, model_of(recomb_params), dedx0, kappa
        self.own = ['gain'] + list(recomb_params._fields)
        self.ig = gnames.index('gain') if 'gain' in gnames else -1
        self.ip = [(gnames.index(n), n) for n in recomb_params._fields if n in gnames]
        self.zq = jnp.asarray(MUON.moyal_std(ndtri((np.arange(nq) + 0.5) / nq)), jnp.float32)
        rp = recomb_params

        def mean_q(a, E, u, prm, gl):                     # <d R(d)> over the Landau quantiles, and the d R(d) values
            d = dedx0 * jnp.exp(a) * MUON.landau_factor(self.zq, kappa, gl, xp=jnp)
            q = collected(d, 1.0, safe_norm(E), prm, phi=track_field_angle(u, E))
            return jnp.mean(q), q

        def M(a, E, u, phi, gl):
            prm = rp._replace(**{n: getattr(rp, n) * jnp.exp(phi[i]) for i, n in self.ip})
            g = jnp.exp(phi[self.ig]) if self.ig >= 0 else 1.
            return g * mean_q(a, E, u, prm, gl)[0]
        self.M = M

        def stats(a, E, u, gl):                           # mean and relative variance of the group charge per cm (nominal globals)
            m, q = mean_q(a, E, u, rp, gl)
            return m, jnp.var(q) / m ** 2
        self.stats = jax.jit(stats)
        # value and derivatives in (a, E, phi) at many points: a (n,), E (n, 3), gl scalar
        self.vg = jax.vmap(jax.value_and_grad(M, (0, 1, 3)), (0, 0, None, None, None))
        la = lambda l, s: jnp.log(MUON.dedx_along(l, s) / dedx0)   # log dE/dx scale at path length s from the entry
        self.la = la
        self.la_g = jax.vmap(jax.value_and_grad(la, (0, 1)), (None, 0))   # (la, (d/dl, d/ds)) at the points s


def make_kernel(charge, G=0):
    """kernel(nb, with_field) -> jitted batched per-muon system (see module docstring). charge: Charge; G > 0: G global
    columns after the field's (Stage2 'globals')."""
    cache = {}

    def kernel(nb, with_field, marg=False):          # marg: + log det of the kappa block and its d/dJr; with_field 'ev': calib.mcs reduction
        key = (nb, with_field, marg)
        if key in cache: return cache[key]
        nk = 2 * (nb + 2)

        def assemble(st, tr, ref, crt, phi, wf=with_field):  # wf: with the field columns; phi: the globals
            p0, u, a, s, k, rb, rc = tr                     # rb, rc: float64-formed residual bases (host)
            qr, Dr, Jr, Er = ref[:4]
            msk = st['mask']; valid = st['valid']; n = st['n']
            qb = track_points(st, tr)
            Dq = Dr + jnp.einsum('nab,nb->na', Jr, qb - qr)
            JD = jnp.eye(3, dtype=u.dtype)[None] + Jr
            e1, e2 = perp_j(u)
            last = jax.nn.one_hot(n - 1, nb, dtype=u.dtype)
            se = s @ last + st['step'] / 2
            z = jnp.zeros((nb, 1), u.dtype)
            # points: y - q - D(q)
            r_h = (rb - Dq) * msk[:, None]
            Je1, Je2, Ju = JD @ e1, JD @ e2, JD @ u
            Jt_h = jnp.stack([JD[:, :, 0], JD[:, :, 1], JD[:, :, 2], s[:, None] * Je1, s[:, None] * Je2,
                              jnp.zeros_like(Ju)], -1)
            Js_h = Ju[:, :, None] * jnp.eye(nb, dtype=u.dtype)[:, None, :]
            Gm = st['Gm']                                   # (nb + 2, nb + 2): rows points 0..nb-1, CRT nb, nb+1
            f1, f2 = st['E'][0], st['E'][1]                 # MCS offsets: fixed frame (independent of u)
            Jk_h = jnp.concatenate([(JD @ f1)[:, :, None] * Gm[:nb, None, :], (JD @ f2)[:, :, None] * Gm[:nb, None, :]], -1)
            parts = [r_h[..., None], Jt_h, Js_h, Jk_h]
            if wf:
                parts.append(ref[4])
                if G: parts.append(-st['Jgy'])
            Xh = (jnp.concatenate(parts, -1) * msk[:, None, None]).reshape(3 * nb, -1)
            # CRT
            I3 = jnp.eye(3, dtype=u.dtype); z3 = jnp.zeros(3, u.dtype)
            Jt_c = jnp.stack([jnp.concatenate([I3, jnp.stack([z3, z3, z3], 1)], 1),
                              jnp.concatenate([I3, jnp.stack([se * e1, se * e2, z3], 1)], 1)])
            Js_c = jnp.stack([jnp.zeros((3, nb), u.dtype), u[:, None] * last[None, :]])
            Jk_c = jnp.concatenate([f1[None, :, None] * Gm[nb:, None, :], f2[None, :, None] * Gm[nb:, None, :]], -1)
            parts = [rc[..., None], Jt_c, Js_c, Jk_c]
            if wf: parts.append(jnp.zeros((2, 3, ref[4].shape[-1]), u.dtype))
            if wf and G: parts.append(jnp.zeros((2, 3, G), u.dtype))
            Xc = jnp.concatenate(parts, -1).reshape(6, -1) * valid
            # charge: dQ_k - M_k (s_k - s_{k-1}); padding points: s_k ~ N(0, 1)
            sp = jnp.concatenate([jnp.zeros(1, u.dtype), s[:-1]])
            dsk = s - sp
            lak, (dll, dls) = charge.la_g(a, s)             # a: l, the log entry momentum
            Mk, (dMa, dME, dMp) = charge.vg(lak, Er, u, phi, st['gl'])
            if G:                                           # stage-1 globals: the collected charge they imply moves by
                fq = jnp.exp(-st['jq'] @ phi[:G])           # (1 + jq phi): applied to the prediction (a data-proportional
                Mk, dMa, dME, dMp = Mk * fq, dMa * fq, dME * fq[:, None], dMp * fq[:, None]   # Jacobian would bias phi)
            Dif = jnp.eye(nb, dtype=u.dtype) - jnp.eye(nb, k=-1, dtype=u.dtype)
            rq = st['dQ'] - Mk * dsk
            parts = [rq[:, None], jnp.zeros((nb, 5), u.dtype), (dMa * dll * dsk)[:, None],
                     Mk[:, None] * Dif + jnp.diag(dMa * dls * dsk), jnp.zeros((nb, nk), u.dtype)]
            if wf:
                parts.append(dsk[:, None] * jnp.einsum('na,nak->nk', dME, ref[5]))
                if G: parts.append(dsk[:, None] * (dMp[:, :G] - Mk[:, None] * st['jq']))
            Xq = jnp.concatenate(parts, -1) * msk[:, None]
            pad = (1 - msk)[:, None] * jnp.concatenate([-s[:, None], jnp.zeros((nb, NT), u.dtype), jnp.eye(nb, dtype=u.dtype),
                                                         jnp.zeros((nb, Xq.shape[1] - 1 - NT - nb), u.dtype)], -1)
            Xq = st['Lq'] @ (Xq + pad)
            return Xh, Xc / crt, Xq

        def build(Xw, Xq, k, lam, a, asd, damp=not with_field):   # rows [whitened data | charge | kappa prior | l prior (| damping)]; a: l minus its prior mean
            ncol = Xw.shape[1]; kc = 1 + NT + nb + nk
            P = jnp.zeros((nk, ncol), Xw.dtype)
            P = P.at[:, 1 + NT + nb:kc].set(jnp.eye(nk, dtype=Xw.dtype))
            P = P.at[:, 0].set(-k)                          # kappa ~ N(0, I): prior residual at the stored kappa
            Pa = jnp.zeros((1, ncol), Xw.dtype).at[0, 0].set(-a / asd).at[0, NT].set(1 / asd)   # l ~ N(amu, asd^2)
            A = jnp.concatenate([Xw, Xq, P, Pa])
            if damp:                                        # Marquardt damping of the track step (track passes only)
                cn = jnp.sqrt(jnp.sum(A[:, 1:1 + NT] ** 2, 0))
                Dm = jnp.zeros((NT, ncol), Xw.dtype).at[:, 1:1 + NT].set(jnp.sqrt(lam) * jnp.diag(cn))
                A = jnp.concatenate([A, Dm])
            return A

        def systems(st, tr, ref, crt, lam, phi, wf, damp):
            Xh, Xc, Xq = jax.vmap(lambda a_, b_, c_: assemble(a_, b_, c_, crt, phi, wf))(st, tr, ref)
            Xw = jnp.concatenate([solve_triangular(st['Ly'], Xh, lower=True), Xc], 1)    # batched whitening
            return jax.vmap(lambda *z_: build(*z_, damp=damp))(Xw, Xq, tr[4], lam, tr[2] - st['amu'], st['asd'])

        def batched(st, tr, ref, crt, lam, phi):
            kc = 1 + NT + nb + nk; nt_ = NT + nb
            A = systems(st, tr, ref, crt, lam, phi, with_field, not with_field)
            ok = jnp.all(jnp.isfinite(A), axis=(1, 2))         # non-finite system (e.g. a trace through a wild field): zeroed, chi2 inf
            A = jnp.where(ok[:, None, None], A, 0.)             # (GPU QR can stall on non-finite input)
            rw = A[:, :, 0]
            # nuisance columns ordered [kappa | track | s]: the first nk columns of Q span the MCS offsets,
            # so the residual after them is the kappa-profiled chi2 at the current track (what the track
            # steps minimise and are accepted by)
            Nm = jnp.concatenate([A[:, :, 1 + nt_:kc], A[:, :, 1:1 + nt_]], 2)
            Q, R = jax.lax.map(jnp.linalg.qr, Nm)           # sequential: vmapped GPU QR is slow at these sizes
            qt = jnp.einsum('bmn,bm->bn', Q, rw)
            rk = rw - jnp.einsum('bmn,bn->bm', Q[:, :, :nk], qt[:, :nk])
            chi0 = jnp.sum(rk * rk, 1)
            x = jax.vmap(lambda R_, q_: solve_triangular(R_, q_, lower=False))(R, qt)
            dt = jnp.concatenate([x[:, nk:], x[:, :nk]], 1)  # back to [track | s | kappa]
            rp = rw - jnp.einsum('bmn,bn->bm', Q, qt)
            chi = jnp.where(ok, jnp.sum(rp * rp, 1), jnp.inf); chi0 = jnp.where(ok, chi0, jnp.inf)
            if not with_field: return dt, chi, chi0
            Wc = A[:, :, kc:]
            Wp = Wc - jnp.einsum('bmn,bnk->bmk', Q, jnp.einsum('bmn,bmk->bnk', Q, Wc))
            ldf = ld = jnp.where(ok, 2 * jnp.sum(jnp.log(jnp.abs(jnp.diagonal(R, axis1=1, axis2=2))), 1), 0.)   # logdet of the full nuisance curvature
            # chi2 by row block [points 3nb | CRT 6 | charge nb | kappa prior nk (+ l prior)] (logged)
            e = [0, 3 * nb, 3 * nb + 6, 4 * nb + 6, rp.shape[1]]
            cb = jnp.stack([jnp.sum(rp[:, e[i]:e[i + 1]] ** 2) for i in range(4)])
            if not marg: return dt, chi, jnp.einsum('bmk,bml->kl', Wp, Wp), jnp.einsum('bmk,bm->k', Wp, rp), chi0, ld, cb, ldf
            # d ld / d Jr: ld = log det of the kappa block (first nk columns), d ld / d N = 2 Q R^-T, back through the (linear in JD) assembly
            def nm_of(Jr_):
                ref_ = (ref[0], ref[1], Jr_, ref[3])
                A_ = systems(st, tr, ref_, crt, lam, phi, False, False)
                return jnp.concatenate([A_[:, :, 1 + nt_:kc], A_[:, :, 1:1 + nt_]], 2)
            tri_inv = lambda R_: jax.vmap(lambda r_: solve_triangular(r_, jnp.eye(r_.shape[-1], dtype=r_.dtype), lower=False))(R_)
            dlog = lambda Q_, R_: 2 * jnp.einsum('bmn,bkn->bmk', Q_, tri_inv(R_))    # d log det(N'N) / dN = 2 Q R^-T
            ld = jnp.where(ok, 2 * jnp.sum(jnp.log(jnp.abs(jnp.diagonal(R[:, :nk, :nk], axis1=1, axis2=2))), 1), 0.)
            ct = jnp.concatenate([dlog(Q[:, :, :nk], R[:, :nk, :nk]), jnp.zeros_like(Nm[:, :, nk:])], 2)
            dJr = jax.vjp(nm_of, ref[2])[1](ct)[0]
            return dt, chi, jnp.einsum('bmk,bml->kl', Wp, Wp), jnp.einsum('bmk,bm->k', Wp, rp), chi0, ld, cb, dJr, ldf
        def ev_reduce(st, tr, ref, crt, phi):
            # the scattering evidence's fixed part (calib.mcs): system at zero MCS offsets with Gamma = I and l free,
            # data rows (all but the kappa prior's), track + s columns reduced, then the offset columns
            nt_ = NT + nb; kc = 1 + nt_ + nk
            Bt = st['mask'].shape[0]
            st = dict(st, Gm=jnp.broadcast_to(jnp.eye(nb + 2, dtype=jnp.float32), (Bt, nb + 2, nb + 2)),
                      asd=jnp.full_like(st['asd'], L_FREE_SD))
            tr = tr[:4] + (jnp.zeros_like(tr[4]),) + tr[5:]
            A = systems(st, tr, ref, crt, jnp.zeros(Bt, jnp.float32), phi, False, False)
            D = jnp.concatenate([A[:, :4 * nb + 6], A[:, -1:]], 1)
            ok = jnp.all(jnp.isfinite(D), axis=(1, 2)); D = jnp.where(ok[:, None, None], D, 0.)
            r0, Nn, Mf = D[:, :, 0], D[:, :, 1:1 + nt_], D[:, :, 1 + nt_:kc]
            Q, R = jax.lax.map(jnp.linalg.qr, Nn)
            ldN = 2 * jnp.sum(jnp.log(jnp.abs(jnp.diagonal(R, axis1=1, axis2=2))), 1)
            r1 = r0 - jnp.einsum('bmn,bn->bm', Q, jnp.einsum('bmn,bm->bn', Q, r0))
            M1 = Mf - jnp.einsum('bmn,bnk->bmk', Q, jnp.einsum('bmn,bmk->bnk', Q, Mf))
            Qm, Rm = jax.lax.map(jnp.linalg.qr, M1)
            bq = jnp.einsum('bmn,bm->bn', Qm, r1)
            rq = r1 - jnp.einsum('bmn,bn->bm', Qm, bq)
            return Rm, bq, jnp.sum(rq * rq, 1), ldN, ok
        cache[key] = jax.jit(ev_reduce if with_field == 'ev' else batched)
        return cache[key]
    return kernel


def gn_check(A, dec, gn_tol, K, stop='decrement', gnames=()):
    """Convergence status of a Gauss-Newton stop. A = F + prior (the curvature the step was solved with), dec = the last
    Newton decrement, K = the number of field coefficients (the rest are globals), stop = why the loop ended ('decrement':
    dec < gn_tol; 'line search': no decrease down to t 1/64; 'iterations': the limit; 'no descent': a non-positive or
    non-finite decrement).
    The test lives in the system the step is solved in (Stage2.newton_step): Jacobi-scaled A in float64, curvature
    eigenvalues below EIG_FLOOR treated as the floor. Converged iff stop == 'decrement', 0 <= dec < gn_tol and the globals
    are determined given the field: S = A_gg - A_gf A_ff^-1 A_fg of the scaled A (A_ff's eigenvalues floored at EIG_FLOOR)
    has smallest eigenvalue >= EIG_FLOOR. In the scaled system S_jj = 1 - R_j^2, the fraction of global j's curvature the
    field does not explain, so a global degenerate with the field or with other globals fails the test. Field-only
    directions below the floor (eigenvalues of the scaled A_ff: e.g. an unconstrained corner of the field with few muons;
    their sign is float32 noise) do not block convergence: they are reported in `warning`.
    Returns a dict: converged, reason, warning, stop, newton_dec, min_eig (scaled A), n_floor_field (scaled A_ff eigenvalues
    below the floor), schur_min_eig (globals Schur block of the scaled A; inf without globals), schur_top (its weakest
    global)."""
    A = np.asarray(A, np.float64); A = 0.5 * (A + A.T); n = len(A)
    d = np.sqrt(np.abs(np.diag(A))); d = np.where(d > 0, d, 1.)
    As = A / np.outer(d, d)
    ev = np.linalg.eigvalsh(As)
    wf, Uf = np.linalg.eigh(As[:K, :K])
    fl = wf < EIG_FLOOR                                       # field-only directions below the floor
    names = list(gnames) + [f'g{j}' for j in range(len(gnames), n - K)]
    sch, stop_g = np.inf, ''
    if n > K:                                                 # S = A_gg - A_gf A_ff^-1 A_fg (scaled; A_ff floored as in the step)
        X = Uf.T @ As[:K, K:]; S = As[K:, K:] - X.T @ (X / np.maximum(wf, EIG_FLOOR)[:, None]); S = 0.5 * (S + S.T)
        w_, U_ = np.linalg.eigh(S); sch = float(w_[0]); stop_g = names[int(np.argmax(np.abs(U_[:, 0])))]
    schur_ok = sch >= EIG_FLOOR
    why = []
    if stop == 'iterations': why.append('iteration limit reached')
    if stop == 'line search': why.append('line search found no decrease')
    if stop == 'no descent': why.append(f'Newton decrement {dec:.4g} not positive')
    if not schur_ok: why.append(f'globals not determined given the field: min eigenvalue of their Schur block {sch:.3g} '
                                f'< {EIG_FLOOR:g} (weakest: {stop_g})')
    conv = stop == 'decrement' and bool(np.isfinite(dec)) and 0 <= dec < gn_tol and schur_ok
    if conv: why = [f'Newton decrement {dec:.4g} < {gn_tol:g}, globals Schur block well conditioned (min {sch:.3g})']
    warn = ''
    if fl.any():
        top = int(np.argmax(np.abs(Uf[:, 0])))
        warn = (f'{int(fl.sum())} field mode(s) below the curvature floor {EIG_FLOOR:g} (min scaled eigenvalue {wf[0]:.3g}, '
                f'largest entry c{top}): undetermined by the data and the prior')
    return dict(converged=bool(conv), reason='; '.join(why), warning=warn, stop=stop, newton_dec=float(dec),
                min_eig=float(ev[0]), n_floor_field=int(fl.sum()), schur_min_eig=sch, schur_top=stop_g)


class Stage2:
    """Profiled Gauss-Newton for the field of ``model`` (calib.potential.PotModel) from ``muons``:
    stage-1 summaries (calib.stage1.summarize) each with 'crt' (2, 3) cm, frame F.

    Prior on c: an isotropic Gaussian on the field, centred at 0, ``prior_mm`` rms per unit-RMS field mode,
    measured with dD/dc at c = 0 on a fixed grid. ``floor_um``: isotropic point-error floor added to Cy (and ALONG_CM along the track, see prepare).
    Charge (see the module docstring): ``recomb_params`` the simulator's recombination (calib.charge.recomb_params; the model
    is their type); ``kappa`` the Landau ruler variance per cm (the generator's); ``charge_w`` scales the charge rows' weight
    (0: charge unused). ``spectrum``: the momentum spectrum at the box entry (calib.muon: dict(median, sd, pmin)); each
    muon's log entry momentum l starts from it restricted to momenta that cross the box (calib.muon.l_prior), on its grid
    self.lgrid = calib.muon.l_grid(spectrum): l's prior row is that distribution's mean and sd, its scattering covariance the
    mixture over it (exact second moment); momentum_update replaces it with the muon's posterior from its own scattering.
    ``no_recomb``: M at the nominal field (no |E| dependence). The scattering offsets are always integrated out (the Laplace
    marginal, module docstring).

    ``globals_``: global parameters fitted jointly with c, appended to it (relative changes phi): stage-1 simulator
    parameters (SimParams field names, relative: x (1 + phi); each muon's summaries carry their sensitivities Jy, JQ and the
    image's direct information Sphi, gphi from calib.stage1.Stage1.sensitivity) and the charge model's own ('gain',
    recombination parameters; logarithmic: x exp(phi)). Objective + sum_i (2 gphi.phi + phi'Sphi phi). Prior: N(0, glob_sd^2).
    """

    def __init__(self, model, muons, recomb_params, *, spectrum, kappa, crt_cm=4.0,
                 floor_um=1.0, prior_mm=50.0, no_recomb=False, charge_w=1.0,
                 track_passes=3, track_tol=0.1, gn_tol=1.0, globals_=(), glob_sd=1.0, glob_step=0.1, log=print):
        self.model, self.K, self.log = model, model.K, log
        self.gnames = list(globals_); self.G = G = len(self.gnames); self.KG = model.K + G
        self.gn_status = None                                 # set by gn (gn_check): converged flag + reason
        self.glob_step = glob_step                            # trust region on the charge globals per step (newton_step)
        self.charge = Charge(self.gnames, recomb_params, kappa=kappa)
        self.lo, self.hi = model.lo, model.hi
        self.crt, self.kappa, self.no_recomb, self.charge_w = crt_cm, kappa, no_recomb, charge_w
        self.track_passes, self.track_tol, self.gn_tol = track_passes, track_tol, gn_tol
        self.spectrum, self.lgrid = spectrum, MUON.l_grid(spectrum)
        E0v = np.array([model.E0, 0., 0.], np.float32)
        self._E0v = jnp.asarray(E0v)
        t0 = time.time()
        self.mu = per_muon(lambda m: self.prepare(m, floor_um), muons)
        self._lmean = {m['id']: m['amu'] for m in self.mu}   # each muon's current l mean, by id (gn or a cut may drop muons)
        log(f'[stage2] {len(self.mu)} muons prepared: {time.time() - t0:.1f} s')
        LX, LY, LZ = model.L
        self.grid = np.stack(np.meshgrid(np.linspace(0.025, 0.975, 12) * LX, np.linspace(-0.475, 0.475, 16) * LY,
                                         np.linspace(0.025, 0.975, 20) * LZ, indexing='ij'), -1).reshape(-1, 3)
        Jg = model.DJ(np.zeros(self.K), self.grid)[1]
        self.prior = np.zeros((self.KG, self.KG))
        self.prior[:self.K, :self.K] = sum(Jg[:, d, :].T.astype(np.float64) @ Jg[:, d, :] for d in range(3)) / len(self.grid) / (prior_mm / 10) ** 2
        self.prior[self.K:, self.K:] = np.eye(G) / glob_sd ** 2
        self.kern = make_kernel(self.charge, G)
        self.phi = np.zeros(G)
        self._chol = jax.jit(lambda C: jax.lax.map(jnp.linalg.cholesky, C))
        self._qf = jax.jit(jax.vmap(track_points))
        self.B = None
        self.ref_ok = False
        self.pm = np.zeros(len(self.mu))                      # per-muon chi2/dof at the last field pass
        self.ld = np.zeros(len(self.mu))                      # per-muon logdet of the nuisance curvature
        self.dt = None                                        # per-bucket last nuisance steps

    # ---- per-muon static data ---------------------------------------------------------------------
    @staticmethod
    def scatter_spec(lm, w=None):
        """a muon's scattering momentum: log entry momentum lm, or (w: weights on the array lm) the mixture over it
        (negligible weights, < 1e-9 of the total, dropped). Returns (nodes, weights) for calib.mcs.theta2_mix."""
        lm = np.atleast_1d(np.asarray(lm, float))
        if w is None: return lm, np.ones(len(lm)) / len(lm)
        w = np.asarray(w, float); k = w > 1e-9 * w.sum()
        return lm[k], w[k] / w[k].sum()

    def charge_cov(self, m):
        """whitening Lq of the muon's charge increments: stage-1 charge covariance + Landau (variance of the group charge per cm
        at the muon's mean dE/dx at its l prior centre, nominal field, the start track's direction: Var(c) gl ds per point)."""
        la = float(self.charge.la(np.float32(m['amu']), np.float32(m['L_app'] / 2)))
        u = jnp.asarray(self.init_track(m)[1], jnp.float32)
        M0, rv = (float(v) for v in self.charge.stats(np.float32(la), self._E0v, u, np.float32(m['gl'])))
        n = m['n']; Dif = np.eye(n) - np.eye(n, k=-1); ds0 = np.diff((np.arange(n) + 0.5) * m['step'], prepend=0.)
        Cq = Dif @ m['CQ'] @ Dif.T + np.diag(rv * m['qbar'] ** 2 * m['gl'] * ds0)
        m['Lq'] = SL.lapack.dtrtri(np.linalg.cholesky(Cq), lower=1)[0] * self.charge_w
        m['M0'] = M0

    def prepare(self, sm, floor_um):
        """per-muon static data."""
        m = dict(sm); n = m['n']
        # along the track the point covariance is singular (a point is defined by its apparent path length); ALONG_CM there keeps
        # the float32 normal equations conditioned and is far below the charge ruler's own resolution (Landau ~ mm per point),
        # while across the track only floor_um is added (inflating it would bias the scattering evidence)
        tg = np.gradient(m['y'], axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        Cy = m['Cy'] + (floor_um * 1e-4) ** 2 * np.eye(3 * n)
        Cy.reshape(n, 3, n, 3)[np.arange(n), :, np.arange(n), :] += ALONG_CM ** 2 * tg[:, :, None] * tg[:, None, :]
        m['Cy'] = Cy.astype(np.float32)
        step = m['L_app'] / n; s0 = (np.arange(n) + 0.5) * step              # apparent path length of the points
        Dif = np.eye(n) - np.eye(n, k=-1)
        dQ = Dif @ m['Q']; ds0 = np.diff(s0, prepend=0.)
        se = np.concatenate([s0, [0., s0[-1] + step / 2]])
        if 'tn' in m:                                         # stage-1 spline points: the smoothing of the scattered path
            m['As'], m['tf'] = smoothing_operator(m['tn'], n); m['sf'] = m['tf'] * m['L_app']
        lw = np.exp(MUON.l_prior(m['L_app'], self.spectrum)); l0 = float(lw @ self.lgrid)   # the spectrum, given that it crosses the box
        asd = float(np.sqrt(lw @ (self.lgrid - l0) ** 2)); lm = float(MUON.scattering_l(self.lgrid, lw))
        m.update(dQ=dQ, step=step, amu=l0, asd=asd, se=se, lm=lm, l0=l0)
        self.charge_cov(m)
        m['G0'], m['mid'] = MCS.basis(m)                      # scattering factor basis (Gm: on the device, build)
        m.update(s0=m['Q'] / m['qbar'], sc=self.scatter_spec(self.lgrid, lw))
        if 'E' not in m: m['E'] = np.stack(perp(self.init_track(m)[1]))   # fixed transverse frame of the MCS offsets
        if self.G:                                            # global columns in self.gnames order (charge globals: stage 2's own)
            Jgy = np.zeros((n, 3, self.G)); jq = np.zeros((n, self.G)); Sg = np.zeros((self.G, self.G)); gg = np.zeros(self.G)
            sn = list(m.get('sens_names', []))
            miss = [nm for nm in self.gnames if nm not in self.charge.own and nm not in sn]
            assert not miss, (f"muon {m.get('id')}: no stage-1 sensitivity for globals {miss} (run_stage1 --sens; "
                              f"ideal inputs without stage 1 carry none: fit only {list(self.charge.own)})")
            ix = [(a, sn.index(nm)) for a, nm in enumerate(self.gnames) if nm not in self.charge.own]
            for a, b_ in ix:
                Jgy[:, :, a] = m['Jy'][:, :, b_]; jq[:, a] = (Dif @ m['JQ'][:, b_]) / np.maximum(dQ, 1e-3 * m['qbar'] * step)   # relative
                if self.gnames[a] in NO_IMAGE: continue
                gg[a] = m['gphi'][b_]
                for a2, b2 in ix:
                    if self.gnames[a2] not in NO_IMAGE: Sg[a, a2] = m['Sphi'][b_, b2]
            m.update(Jgy=Jgy, jq=jq, Sg=Sg, gg=gg)
        return m

    def set_l_prior(self, amu, asd):
        """per-muon Gaussian information on the log entry momentum l: N(amu_j, asd_j^2) (e.g. the muon's own scattering
        evidence in l); asd <= 0: free (sd L_FREE_SD). Rebuilds the device buckets."""
        for m, mu_, sd_ in zip(self.mu, np.broadcast_to(amu, len(self.mu)), np.broadcast_to(asd, len(self.mu))):
            m['amu'], m['asd'] = float(mu_), float(sd_) if sd_ > 0 else L_FREE_SD
        per_muon(self.charge_cov, self.mu)
        self.B = None

    def set_scoord(self, TR):
        """put each muon's scattering coordinates on its fitted TRUE path lengths (the track nuisances s of TR; prepare's
        apparent ones are shorter by the field's compression, which biases the momentum low): points at s_k, the smoothing
        grid by linear interpolation in the chord parameter, the exit CRT at s_n + half a step. Rebuilds the factor bases
        (the factors themselves: at the next set_lm). Returns the true path lengths (for the prior's crosses-the-box cut)."""
        Lt = np.zeros(len(self.mu))
        for j, m in enumerate(self.mu):
            n = m['n']; sk = np.asarray(TR[j][3], float); tk = (np.arange(n) + 0.5) / n
            s_end = sk[-1] + 0.5 * (sk[-1] - sk[-2]); s_beg = max(0., sk[0] - 0.5 * (sk[1] - sk[0]))
            if 'As' in m:
                m['sf'] = np.interp(m['tf'], np.concatenate([[0.], tk, [1.]]), np.concatenate([[s_beg], sk, [s_end]]))
            m['se'] = np.concatenate([sk, [0., s_end]]); Lt[j] = s_end
        per_muon(lambda m: m.update(zip(('G0', 'mid'), MCS.basis(m))), self.mu)
        if self.B is not None:
            for nb, b in self.B.items():
                g0, mid = self._basis_arrays(b['js'], nb, b['nt']); b['g0'], b['mid'] = jnp.asarray(g0), jnp.asarray(mid)
        return Lt

    def _basis_arrays(self, js, nb, nt):
        Wb = max(len(self.mu[j]['mid']) for j in js)
        g0 = np.zeros((nt, nb + 2, 2 * Wb), np.float32); mid = np.zeros((nt, Wb), np.float32)
        for s_, j in enumerate(js):
            m = self.mu[j]; w_ = len(m['mid']); g0[s_, :m['n'] + 2, :2 * w_] = m['G0']; mid[s_, :w_] = m['mid']
        return g0, mid

    @staticmethod
    def init_track(m):
        """Start: line through the points' principal axis, oriented and anchored by the CRT entry; path lengths from the
        charge (Q / qbar), log entry momentum l0."""
        y = m['y']; yc = y.mean(0)
        u = np.linalg.svd(y - yc, full_matrices=False)[2][0]
        if u @ (m['crt'][1] - m['crt'][0]) < 0: u = -u
        return m['crt'][0].copy(), u, float(m['l0']), np.array(m.get('s0', np.zeros(m['n']))), np.zeros((2, m['n'] + 2))

    def init_tracks(self):
        return [self.init_track(m) for m in self.mu]

    def dof(self, m):
        """rows 3n points + 6 CRT + n charge + nk kappa prior + 1 l prior, minus nuisances NT + n (s) + nk (kappa)"""
        return 3 * m['n'] + 7 - NT

    # ---- device buckets ---------------------------------------------------------------------------
    def build(self):
        groups = {}
        for j, m in enumerate(self.mu): groups.setdefault(bucket(m['n']), []).append(j)
        self.B = {}
        for nb, js in sorted(groups.items()):
            Bt = min(batch_size(nb, self.K), 1 << int(np.ceil(np.log2(len(js)))))
            nt = int(np.ceil((len(js) + 1) / Bt)) * Bt                 # >= 1 inert padding row (batch filler)
            g0, mid = self._basis_arrays(js, nb, nt)
            perm = np.tile(np.arange(nb + 2), (nt, 1)); gmask = np.zeros((nt, nb + 2, nb + 2), np.float32)
            st = dict(y=np.zeros((nt, nb, 3)), mask=np.zeros((nt, nb)),
                      Gm=np.zeros((nt, nb + 2, nb + 2)), Lq=np.tile(np.eye(nb), (nt, 1, 1)), crt=np.zeros((nt, 2, 3)),
                      step=np.ones(nt), n=np.ones(nt, np.int32), valid=np.zeros(nt), gl=np.ones(nt), asd=np.ones(nt), amu=np.zeros(nt),
                      E=np.tile(np.stack(perp(np.array([0., 0., 1.]))), (nt, 1, 1)), dQ=np.zeros((nt, nb)),
                      Jgy=np.zeros((nt, nb, 3, self.G)), jq=np.zeros((nt, nb, self.G)))
            Cy = np.tile(np.eye(3 * nb, dtype=np.float32), (nt, 1, 1))
            for s_, j in enumerate(js):
                m = self.mu[j]; n = m['n']
                rows = np.r_[np.arange(n), nb, nb + 1]
                st['y'][s_, :n] = m['y']; st['mask'][s_, :n] = 1; st['dQ'][s_, :n] = m['dQ']
                perm[s_] = np.r_[np.arange(n), n + 2 + np.arange(nb - n), n, n + 1]; gmask[s_][np.ix_(rows, np.arange(n + 2))] = 1
                st['Lq'][s_, :n, :n] = m['Lq']; st['crt'][s_] = m['crt']
                st['E'][s_] = m['E']; st['step'][s_] = m['step']; st['n'][s_] = n; st['valid'][s_] = 1; st['gl'][s_] = m['gl']
                st['amu'][s_], st['asd'][s_] = m['amu'], m['asd']
                if self.G: st['Jgy'][s_, :n] = m['Jgy']; st['jq'][s_, :n] = m['jq']
                Cy[s_, :3 * n, :3 * n] = m['Cy']
            host = {k: st[k] for k in ('y', 'mask', 'crt', 'step', 'n', 'valid', 'Gm', 'E', 'Jgy')}   # float64
            host['y0'] = st['y'].copy()
            st = {k: jnp.asarray(v if v.dtype == np.int32 else v.astype(np.float32)) for k, v in st.items()}
            st['Ly'] = self._chol(jnp.asarray(Cy)); del Cy
            idx = np.concatenate([s_ * nb + np.arange(self.mu[j]['n']) for s_, j in enumerate(js)])
            self.B[nb] = dict(js=js, nt=nt, Bt=Bt, st=st, idx=idx, ref=None, host=host,
                              st_mask=np.asarray(st['mask'], np.float64),
                              g0=jnp.asarray(g0), mid=jnp.asarray(mid), perm=jnp.asarray(perm), gmask=jnp.asarray(gmask))
            self._gm_bucket(nb)
        self.ref_ok = False
        if self.G:
            self.Sg = sum((m['Sg'] for m in self.mu), np.zeros((self.G, self.G))); self.gg = sum((m['gg'] for m in self.mu), np.zeros(self.G))
        self.set_phi(self.phi, force=True)

    def set_phi(self, phi, force=False):
        """Global parameters phi: the points y of every muon at phi (linear in the stage-1 sensitivities; their charge
        sensitivity enters the prediction, see make_kernel)."""
        phi = np.asarray(phi, float)
        if not force and np.array_equal(phi, self.phi): return
        self.phi = phi.copy()
        if self.B is None: return
        for b in self.B.values():
            h = b['host']
            h['y'] = h['y0'] + np.einsum('tnag,g->tna', h['Jgy'], phi)
        self.ref_ok = False

    @property
    def phij(self):
        """the globals as the device kernels take them (float32, length >= 1)."""
        return jnp.asarray(self.phi if self.G else np.zeros(1), jnp.float32)

    # ---- per-muon scattering momentum -------------------------------------------------------------------
    def set_lm(self, lm, TR=None, W=None):
        """each muon's scattering covariance (CSDA along the track): at log entry momentum lm (scalar or per muon), or
        (W: (N, len(self.lgrid)) weights, e.g. the posterior) the mixture over self.lgrid, its label lm then
        calib.muon.scattering_l. With TR, returns the tracks with kappa rescaled by the change of the offsets' amplitude
        (~ 1 / p, a warm start)."""
        old = np.array([m['lm'] for m in self.mu])
        if W is None:
            lm = np.broadcast_to(np.asarray(lm, float), len(self.mu))
            sp = [self.scatter_spec(v) for v in lm]
        else:
            lm = np.array([MUON.scattering_l(self.lgrid, w) for w in W])
            sp = [self.scatter_spec(self.lgrid, w) for w in W]
        self._set_scatter(sp, lm)
        if TR is None: return None
        return [(t[0], t[1], t[2], t[3], t[4] * np.exp(lm[j] - old[j])) for j, t in enumerate(TR)]

    def _set_scatter(self, sp, lm):
        """install per-muon scattering specs (scatter_spec) and their labels lm; recompute the factors on the device."""
        for m, v, l_ in zip(self.mu, sp, lm): m['sc'] = v; m['lm'] = float(l_)
        if self.B is not None:
            for nb in self.B: self._gm_bucket(nb)

    def _gm_bucket(self, nb):
        """the scattering factors Gm of bucket nb from each muon's spec (calib.mcs.gamma_mix), device + host."""
        b = self.B[nb]; js = b['js']; nt, Bt = b['nt'], b['Bt']
        Kn = max(len(self.mu[j]['sc'][0]) for j in js)
        nodes = np.zeros((nt, Kn), np.float32); w = np.zeros((nt, Kn), np.float32); w[:, 0] = 1.
        for s_, j in enumerate(js):
            nd, ww = self.mu[j]['sc']; nodes[s_, :len(nd)] = nd; w[s_] = 0; w[s_, :len(ww)] = ww
        Gr = np.concatenate([np.asarray(MCS.gamma_mix(b['g0'][r0:r0 + Bt], b['mid'][r0:r0 + Bt], jnp.asarray(nodes[r0:r0 + Bt]),
                                                       jnp.asarray(w[r0:r0 + Bt])), np.float64) for r0 in range(0, nt, Bt)])
        # orthogonal columns (U S of the factor's SVD, as an eigen-factor of the covariance): the triangular factor gives the
        # same covariance but a noisier float32 kernel (measured: finite-difference log det noise ~3x)
        Gm = np.zeros((nt, nb + 2, nb + 2))

        def orth(sj):
            s_, j = sj; n = self.mu[j]['n']; U, S_, _ = np.linalg.svd(Gr[s_, :n + 2, :n + 2])
            Gm[s_][np.ix_(np.r_[np.arange(n), nb, nb + 1], np.arange(n + 2))] = U * S_
        per_muon(orth, list(enumerate(js)))
        b['host']['Gm'] = Gm; b['st']['Gm'] = jnp.asarray(Gm, jnp.float32)

    # ---- the scattering evidence from one trace (calib.mcs) ----------------------------------------------
    def ev_setup(self, c, TR):
        """trace every muon at (c, tracks TR) and reduce its system to the scattering evidence's fixed part (calib.mcs):
        afterwards ev_eval / ev_newton give -2 log evidence (REML) at any l without re-tracing."""
        t0 = time.time()
        if self.B is None: self.build()
        c = np.asarray(c, float)
        if len(c) == self.K and self.G: c = np.concatenate([c, self.phi])
        if self.G: self.set_phi(c[self.K:])
        TRB = {nb: self.tracks(nb, TR) for nb in self.B}
        self.refs(c[:self.K], TRB, jc=False)
        bad = np.zeros(len(self.mu), bool)
        for nb, b in self.B.items():
            f = self.kern(nb, 'ev'); Bt, nt = b['Bt'], b['nt']; js = np.array(b['js'])
            tr0 = TRB[nb]; base = self.base(nb, tr0[:4] + (np.zeros_like(tr0[4]),))
            outs = []
            for r0 in range(0, nt, Bt):
                rb = np.arange(r0, min(r0 + Bt, nt)); ix = jnp.asarray(rb)
                fx = jnp.asarray(rb[:, None] * nb + np.arange(nb))
                outs.append(f({k: v[ix] for k, v in b['st'].items()}, tuple(jnp.asarray(a[rb], jnp.float32) for a in tr0 + base),
                              tuple(a[fx] for a in b['ref'][:4]), np.float32(self.crt), self.phij))
            b['ev'] = [jnp.concatenate([o[i] for o in outs]) for i in range(4)]
            bad[js] = ~np.asarray(jnp.concatenate([o[4] for o in outs]))[:len(js)]
        self.ev_bad = bad
        jax.block_until_ready([b['ev'] for b in self.B.values()])
        self.log(f'  [ev-setup] {len(self.mu)} muons traced and reduced ({bad.sum()} non-finite): {time.time() - t0:.1f} s')

    def _ev_map(self, fn, L, sel=None):
        """fn(red, g0, mid, perm, l) batched over each bucket's muons (only those with sel, default all); L (N, ...) per-muon
        l values -> list of outputs (N, ...) (inf where not evaluated or non-finite)."""
        L = np.asarray(L, np.float32); res = None; sel = np.ones(len(self.mu), bool) if sel is None else sel
        for nb, b in self.B.items():
            js = np.array(b['js']); Bt, nt = b['Bt'], b['nt']
            rows = np.where(sel[js])[0]
            if not len(rows): continue
            outs = []
            for r0 in range(0, len(rows), Bt):
                rb = rows[r0:r0 + Bt]; rb = np.concatenate([rb, np.full(Bt - len(rb), nt - 1)]); ix = jnp.asarray(rb)   # nt - 1: an inert row
                Lb = np.full((Bt,) + L.shape[1:], np.median(L), np.float32); m_ = rb < len(js); Lb[m_] = L[js[rb[m_]]]
                o = fn(tuple(a[ix] for a in b['ev']), b['g0'][ix], b['mid'][ix], b['perm'][ix], jnp.asarray(Lb))
                outs.append(o if isinstance(o, tuple) else (o,))
            cat = [np.asarray(jnp.concatenate([o[i] for o in outs]), np.float64)[:len(rows)] for i in range(len(outs[0]))]
            if res is None: res = [np.full((len(self.mu),) + v.shape[1:], np.inf) for v in cat]
            for r_, v in zip(res, cat): r_[js[rows]] = v
        for r_ in res: r_[self.ev_bad] = np.inf
        return res

    def ev_eval(self, lgrid):
        """-2 log scattering evidence (REML) at the l values lgrid ((G,) common or (G, N) per muon) -> (N, G),
        from the ev_setup reduction (no re-tracing)."""
        t0 = time.time(); lgrid = np.asarray(lgrid, float)
        L = np.broadcast_to(lgrid.T if lgrid.ndim == 2 else lgrid[None, :], (len(self.mu), lgrid.shape[0]))
        out = self._ev_map(MCS.ev_grid, L)[0]
        self.log(f'  [ev-eval] {L.shape[1]} l values per muon: {time.time() - t0:.1f} s')
        return out

    def momentum_update(self, c, TR):
        """each muon's momentum posterior at (c, tracks TR) from its scattering: -2 log evidence E_i(l) (REML, ev_setup) on
        the fitted true path lengths (set_scoord) plus the spectrum's -2 log prior given that the muon crosses the box
        (calib.muon.l_prior on its true length); its mode by ev_newton, the posterior W_i on self.lgrid a Gaussian at the mode
        with the curvature's sd, on the prior's support (no curvature there, or no finite evidence: the prior alone). Installs
        each muon's scattering mixture over W_i (set_lm) and l's Gaussian row (set_l_prior). Returns (tracks warm-started at the
        new scattering amplitude, |mean shift| / sd per muon, a dict of per-muon diagnostics)."""
        lg, sp = self.lgrid, self.spectrum
        sd_min = MUON.L_STEP / np.sqrt(12)                    # the grid's resolution
        Lt = self.set_scoord(TR)
        LP = np.stack([MUON.l_prior(L, sp) for L in Lt])
        self.ev_setup(c, TR)
        lo = np.array([lg[np.isfinite(v)][0] for v in LP]); hi = np.array([lg[np.isfinite(v)][-1] for v in LP])
        prev = np.array([self._lmean.get(m['id'], m['amu']) for m in self.mu])
        lmo, d2, _, nit = self.ev_newton(prev, lo, hi, np.log(sp['median']), sp['sd'])
        curv = d2 > 0
        sdl = np.sqrt(2 / np.where(curv, d2, 1.))
        lpost = np.where(np.isfinite(LP), -0.5 * ((lg[None] - lmo[:, None]) / np.maximum(sdl, sd_min)[:, None]) ** 2, -np.inf)
        noinfo = ~curv | ~np.isfinite(lpost).any(1)
        lpost[noinfo] = LP[noinfo]
        W = np.exp(lpost - lpost.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
        mlp = W @ lg; slp = np.sqrt(np.maximum(W @ lg ** 2 - mlp ** 2, sd_min ** 2))
        TR = self.set_lm(None, TR, W=W); self.set_l_prior(mlp, slp)
        shift = np.abs(mlp - prev) / slp
        self._lmean.update({m['id']: v for m, v in zip(self.mu, mlp)})
        iml = np.argmax(lpost, 1)
        return TR, shift, dict(mode=lmo, d2=d2, nit=nit, mean=mlp, sd=slp, W=W, noinfo=noinfo,
                               edge=(iml == 0) | (iml == len(lg) - 1), ids=np.array([m['id'] for m in self.mu]))

    def ev_newton(self, l0, lo, hi, pmu, psd, iters=12, tol=1e-3):
        """per-muon mode of -2 log posterior g(l) = E(l) + ((l - pmu) / psd)^2 on [lo, hi] (E: the scattering evidence,
        ev_setup; the Gaussian: the spectrum's log-normal in l) by damped, bounded Newton with exact derivatives (nested
        forward-mode through the factor and the evidence QRs). Returns (mode, g'' at the mode (2 / sd^2 of the Laplace
        posterior; <= 0: not convex there), g at the mode, iterations used). l0, lo, hi: (N,)."""
        t0 = time.time(); N = len(self.mu)
        l = np.clip(np.asarray(l0, float), lo, hi); act = ~self.ev_bad.copy()
        gb = np.full(N, np.inf); lb = l.copy(); d2b = np.zeros(N); step = np.zeros(N); nit = np.zeros(N, int)
        pr = lambda v: ((v - pmu) / psd) ** 2
        for it in range(iters):
            if not act.any(): break
            f, d1, d2 = self._ev_map(MCS.ev_d012, l, act)
            g = f + pr(l); g1 = d1 + 2 * (l - pmu) / psd ** 2; g2 = d2 + 2 / psd ** 2
            better = act & (g <= gb)
            worse = act & ~better                                      # overshoot: halve the step back from the best point
            gb[better], lb[better], d2b[better] = g[better], l[better], g2[better]
            newt = np.where(g2 > 0, -g1 / np.where(g2 > 0, g2, 1.), -np.sign(g1) * 0.3)
            st_ = np.clip(newt, -0.5, 0.5)
            step = np.where(better, st_, 0.5 * step)
            nxt = np.clip(lb + step, lo, hi)
            nit[act] += 1
            done = act & better & (np.abs(nxt - l) < tol)
            done |= act & worse & (np.abs(step) < tol)
            l = np.where(act, nxt, l); act &= ~done
        self.log(f'  [ev-newton] {N} muons: {iters if act.any() else it} iterations ({act.sum()} not converged): {time.time() - t0:.1f} s')
        return lb, d2b, gb, nit

    def base(self, nb, tr):
        """float64 residual bases of bucket nb at tracks tr: points y - p0 - s u - offsets, CRT ends
        (the device adds the field terms; forming y - q there in float32 would
        cost ~0.3 um of round-off at 500 cm, comparable to the chi2 changes the track steps are judged by)."""
        b = self.B[nb]; p0, u, a, s, k = tr; h = b['host']
        sq0 = s * h['mask']
        e1, e2 = h['E'][:, 0], h['E'][:, 1]
        o1 = np.einsum('tij,tj->ti', h['Gm'], k[:, :nb + 2]); o2 = np.einsum('tij,tj->ti', h['Gm'], k[:, nb + 2:])
        off = o1[..., None] * e1[:, None] + o2[..., None] * e2[:, None]
        rb = (h['y'] - p0[:, None] - sq0[..., None] * u[:, None] - off[:, :nb]) * h['mask'][..., None]
        se = sq0[np.arange(b['nt']), h['n'] - 1] + h['step'] / 2
        rc = (np.stack([h['crt'][:, 0] - p0, h['crt'][:, 1] - p0 - se[:, None] * u], 1) - off[:, nb:]) * h['valid'][:, None, None]
        return rb, rc

    def tracks(self, nb, TR):
        """host track arrays (nt, ...) of bucket nb from the list TR (padding: a harmless unit track)."""
        b = self.B[nb]; nt = b['nt']
        p0 = np.zeros((nt, 3)); u = np.tile([0., 0., 1.], (nt, 1)); a = np.zeros(nt); s = np.zeros((nt, nb))
        k = np.zeros((nt, 2 * (nb + 2)))
        for s_, j in enumerate(b['js']):
            n = self.mu[j]['n']; p0[s_], u[s_], a[s_] = TR[j][0], TR[j][1], TR[j][2]; s[s_, :n] = TR[j][3]
            k[s_, :n + 2] = TR[j][4][0]; k[s_, nb + 2:nb + 4 + n] = TR[j][4][1]
        return p0, u, a, s, k

    def refs(self, c, TRB, jc, sel=None):
        """trace D, dD/dr, E (and dD/dc, dE/dc if jc) at the current model points of every muon (or of the muons
        with sel[j]) on the device."""
        K = self.K
        for nb, b in self.B.items():
            nt = b['nt']; idx = b['idx']
            if sel is not None:
                keep = np.concatenate([np.full(self.mu[j]['n'], sel[j]) for j in b['js']])
                if not keep.any(): continue
                idx = idx[keep]
            tr = tuple(jnp.asarray(a, jnp.float32) for a in TRB[nb])
            qb = self._qf(b['st'], tr).reshape(nt * nb, 3)
            if b['ref'] is None or sel is None:                # fresh buffers (old dD/dc freed first)
                b['ref'] = None
                outs = [jnp.zeros((nt * nb, 3), jnp.float32), jnp.zeros((nt * nb, 3, 3), jnp.float32),
                        jnp.tile(jnp.array([self.model.E0, 0., 0.], jnp.float32), (nt * nb, 1)),
                        jnp.zeros((nt * nb, 3, K), jnp.float32) if jc else None, jnp.zeros((nt * nb, 3, K), jnp.float32) if jc else None]
                q_ = jnp.zeros((nt * nb, 3), jnp.float32)
            else:
                q_, *outs = b['ref']
                if jc and outs[3] is None:
                    outs[3] = jnp.zeros((nt * nb, 3, K), jnp.float32); outs[4] = jnp.zeros((nt * nb, 3, K), jnp.float32)
            ixj = jnp.asarray(idx)
            Qs = qb[ixj]; q_ = q_.at[ixj].set(Qs)
            outs = self.model.trace_into(c, Qs, idx, outs, jc)
            if self.no_recomb:
                outs[2] = jnp.tile(jnp.array([self.model.E0, 0., 0.], jnp.float32), (nt * nb, 1))
                outs[4] = None if outs[4] is None else jnp.zeros_like(outs[4])
            b['ref'] = [q_] + outs
        jax.block_until_ready([v for v in (b['ref'] for b in self.B.values()) if v is not None])
        self.ref_ok = True

    # ---- normal equations with the tracks profiled -------------------------------------------------
    def accumulate(self, c, TR, passes):
        """Field normal equations (F, g, chi2) at c, and the updated tracks. Track passes: Levenberg-
        Marquardt per muon on the exact traced field; a muon is stepped only while its step's predicted
        chi2 gain is >= track_tol (the field pass profiles the remaining track step linearly), and only
        muons whose track changed are re-traced. A step is kept only if the chi2 at the new track is
        not higher; otherwise the muon goes back to its previous track and its damping rises x10."""
        t_start = time.time()
        if self.B is None: self.build()
        K, KG, G = self.K, self.KG, self.G; MU = self.mu; N_ = len(MU)
        c = np.asarray(c, float)
        if len(c) == K and G: c = np.concatenate([c, self.phi])
        if G: self.set_phi(c[K:])
        cf = c[:K]
        TRB = {nb: self.tracks(nb, TR) for nb in self.B}
        tm = dict(trace=0., track=0., field=0.)

        def timed(key, fn, *a, **kw):
            t0 = time.time(); out = fn(*a, **kw); tm[key] += time.time() - t0
            return out
        timed('trace', self.refs, cf, TRB, jc=passes == 0)
        CH0 = np.zeros(N_); CHI = np.zeros(N_); PMa = np.zeros(N_); NS = np.array([m['n'] for m in MU])
        DT = self.dt = {nb: np.zeros((len(b['js']), NT + nb + 2 * (nb + 2))) for nb, b in self.B.items()}
        LAM = np.zeros(N_, np.float32); LD = self.ld = np.zeros(N_); LDF = self.ldf = np.zeros(N_)

        CB = [jnp.zeros(4, jnp.float32)]

        def run(field, sel=None):
            F = jnp.zeros((KG, KG), jnp.float32); g = jnp.zeros(KG, jnp.float32); chi2 = 0.
            for nb, b in self.B.items():
                js = np.array(b['js']); rows = np.arange(len(js)) if sel is None else np.where(sel[js])[0]
                if not len(rows): continue
                f = self.kern(nb, field, True); Bt = b['Bt']; nt = b['nt']; pad = nt - 1          # pad: an inert row
                ref = b['ref'] if field else b['ref'][:4]
                lam = np.zeros(nt, np.float32); lam[:len(js)] = LAM[js]
                base = self.base(nb, TRB[nb])
                outs = []
                for r0 in range(0, len(rows), Bt):
                    rb = rows[r0:r0 + Bt]; rb = np.concatenate([rb, np.full(Bt - len(rb), pad)]); ix = jnp.asarray(rb)
                    fx = jnp.asarray(rb[:, None] * nb + np.arange(nb))
                    out = f({k: v[ix] for k, v in b['st'].items()}, tuple(jnp.asarray(a[rb], jnp.float32) for a in TRB[nb] + base),
                            tuple(a[fx] for a in ref), np.float32(self.crt), jnp.asarray(lam[rb]), self.phij)
                    if field:
                        F = F + out[2]; g = g + out[3]; CB[0] = CB[0] + out[6]
                        b['dJr'] = b['dJr'].at[fx.reshape(-1)].set(out[7].reshape(-1, 3, 3))
                    outs.append((out[0], out[1], out[4] if field else out[2]) + ((out[5], out[-1]) if field else ()))
                cat = [np.asarray(jnp.concatenate([o[i] for o in outs]), np.float64)[:len(rows)] for i in range(len(outs[0]))]
                dt, ch, c0 = cat[:3]
                if field: LD[js[rows]] = cat[3]; LDF[js[rows]] = cat[4]
                CH0[js[rows]] = c0; CHI[js[rows]] = ch; DT[nb][rows] = dt
                if field: PMa[js[rows]] = ch / (3 * NS[js[rows]] + 7 - NT); chi2 += ch.sum()
            return np.asarray(F, np.float64), np.asarray(g, np.float64), chi2

        def step(nb, sel):                                         # apply the track steps of bucket nb to rows sel
            p0, u, a, s, k = TRB[nb]; d = DT[nb][sel]
            e1, e2 = perp_v(u[sel])
            u2 = u[sel] + d[:, 3:4] * e1 + d[:, 4:5] * e2
            p0[sel] += d[:, :3]; u[sel] = u2 / np.linalg.norm(u2, axis=1, keepdims=True); a[sel] += d[:, 5]
            s[sel] += d[:, NT:NT + nb] * self.B[nb]['st_mask'][sel]
            k[sel] += d[:, NT + nb:]

        def restore(sel):                                          # muons sel back to their previous track
            for nb, b in self.B.items():
                js = np.array(b['js']); m_ = len(js); s_ = sel[js]
                for a, pa in zip(TRB[nb], prev[nb]): a[:m_][s_] = pa[:m_][s_]

        prev = {nb: tuple(a.copy() for a in TRB[nb]) for nb in self.B}
        hasp = np.zeros(N_, bool); prevc = np.zeros(N_)
        worse = lambda: hasp & ~(np.isfinite(CH0) & (CH0 <= prevc * (1 + 1e-6)))
        act = np.ones(N_, bool); stale = np.full(N_, passes > 0)     # stale: dD/dc not at the current track
        for ip in range(passes):
            if not act.any(): break
            timed('track', run, False, act)
            rej = act & worse()
            acc = act & ~rej & (CH0 - CHI >= self.track_tol)
            for nb, b in self.B.items():
                js = np.array(b['js']); m_ = len(js)
                acc[js] &= np.all(np.isfinite(DT[nb]), 1)
                for a, pa in zip(TRB[nb], prev[nb]): pa[:m_][acc[js]] = a[:m_][acc[js]]
                step(nb, np.where(acc[js])[0])
            restore(rej)
            LAM[rej] = np.maximum(10 * LAM[rej], 1e-3); LAM[acc] = np.where(LAM[acc] > 1e-6, LAM[acc] / 10, 0.)
            hasp[act & ~acc] = False; hasp[acc] = True; prevc[acc] = CH0[acc]
            act = acc | rej; stale |= act
            if act.any(): timed('trace', self.refs, cf, TRB, jc=False, sel=act)
        if stale.any(): timed('trace', self.refs, cf, TRB, jc=True, sel=stale)
        def field_pass():
            CB[0] = jnp.zeros(4, jnp.float32)
            for b in self.B.values(): b['dJr'] = jnp.zeros((b['nt'] * max(b['st']['mask'].shape[1], 1), 3, 3), jnp.float32)
            return timed('field', run, True)
        F, g, chi2 = field_pass()
        bad = worse()
        if bad.any():                                              # last trial step worse: back to the verified track, full
            restore(bad); timed('trace', self.refs, cf, TRB, jc=True, sel=bad)     # pass again (subtracting the bad muons' terms is inf - inf
            F, g, chi2 = field_pass()                              # when their system was non-finite)
        self.cb = np.asarray(CB[0], np.float64)
        gld = np.zeros(KG)                                         # Laplace marginal: + sum log det, its field gradient
        for b in self.B.values():
            ixj = jnp.asarray(b['idx']); gld[:K] += np.asarray(self.model.jr_vjp(cf, b['ref'][0][ixj], b['dJr'][ixj]), np.float64)
        g = g - 0.5 * gld; chi2 = chi2 + LD.sum(); self.gld = gld
        self.parts = dict(zip(('points', 'crt', 'charge', 'kprior'), self.cb.tolist()), logdet=float(LD.sum()))
        if G:                                                      # the images' own information on the globals
            F[K:, K:] += self.Sg; g[K:] -= self.gg + self.Sg @ self.phi
            self.parts['image'] = float(2 * self.gg @ self.phi + self.phi @ self.Sg @ self.phi)
            chi2 += self.parts['image']
        TRo = list(TR)
        for nb, b in self.B.items():
            p0, u, a, s, k = TRB[nb]
            for s_, j in enumerate(b['js']):
                n = MU[j]['n']
                TRo[j] = (p0[s_].copy(), u[s_].copy(), float(a[s_]), s[s_, :n].copy(), np.stack([k[s_, :n + 2], k[s_, nb + 2:nb + 4 + n]]))
        self.pm = PMa
        self.log(f'  [accumulate] {passes} track passes, {int(stale.sum())} muons re-traced, {int(bad.sum())} reverted: '
                 f'{time.time() - t_start:.0f} s (trace {tm["trace"]:.0f}, track passes {tm["track"]:.0f}, field pass {tm["field"]:.0f})')
        return F, g, chi2, TRo

    def gn(self, c, TR, iters, report=None, hook=None):
        """Gauss-Newton on c with the tracks profiled; backtracking line search along the Newton step.
        report(it, c, chi2): optional progress line. hook(c, TR) -> (TR, stable): called after every accepted step (e.g. the
        momentum posteriors); it may change the objective, which is then re-evaluated at c, and the fit stops only once the
        hook reports stable (and the step is below gn_tol or finds no decrease). Returns c, F, chi2, tracks. Muons whose chi2
        is not finite are dropped (logged): one would make the objective infinite and stop the fit.
        Sets self.gn_status (gn_check): converged only if the fit stopped on 0 <= Newton decrement < gn_tol with F + prior
        positive definite; a non-positive decrement, an indefinite F + prior, a stalled line search or the iteration limit
        are reported as not converged. The optimisation itself is unchanged."""
        def acc(c, TR):
            F, g, chi2, TR = self.accumulate(c, TR, self.track_passes)
            bad = ~np.isfinite(self.pm)
            if bad.any():
                self.log(f"[gn] dropping {bad.sum()} muons with non-finite chi2: ids {[self.mu[j]['id'] for j in np.where(bad)[0]]}")
                keep = np.where(~bad)[0]; self.mu = [self.mu[j] for j in keep]; self.B = None; TR = [TR[j] for j in keep]
                F, g, chi2, TR = self.accumulate(c, TR, self.track_passes)
            return F, g, chi2, TR
        F, g, chi2, TR = acc(c, TR)
        P = self.prior; obj = chi2 + c @ P @ c
        stable = hook is None; stop, dec = 'iterations', np.nan
        for it in range(iters + 1):
            if report: report(it, c, chi2)
            self.log('    objective parts: ' + ' '.join(f'{k} {v:.1f}' for k, v in self.parts.items()) + f' prior {c @ P @ c:.1f}')
            if it == iters: stop = 'iterations'; break
            b = g - P @ c; dc = self.newton_step(F + P, b); dec = dc @ b          # Newton decrement
            stop = 'decrement'
            if self.G:
                self.log(f"    globals {np.round(c[self.K:], 5).tolist()} -> step {np.round(dc[self.K:], 5).tolist()} | Newton decrement {dec:.4g}")
                Cg = inv_scaled(F + P)[self.K:, self.K:]; w_, V_ = np.linalg.eigh(Cg)
                self.log(f"    globals marginal sd {np.sqrt(np.clip(np.diag(Cg), 0, None)).round(5).tolist()} | weakest combination sd {np.sqrt(max(w_[-1], 0)):.3g}: "
                         + ' '.join(f'{n_} {v:+.2f}' for n_, v in zip(self.gnames, V_[:, -1]) if abs(v) > 0.05))
            if not np.isfinite(dec) or dec <= 0:               # not a descent direction: numerical failure, never convergence
                self.log(f"    WARNING: Newton decrement {dec:.3g} not positive: stop")
                stop = 'no descent'; break
            ok = dec >= self.gn_tol
            if not ok: self.log(f"    converged (Newton decrement {dec:.3g} < {self.gn_tol:g})")
            else:
                t = 1.
                while t >= 1 / 64:
                    c2 = c + t * dc
                    F2, g2, chi22, TR2 = self.accumulate(c2, TR, self.track_passes); ob2 = chi22 + c2 @ P @ c2
                    self.log(f"    t {t:g}: dobj {ob2 - obj:+.1f} (quadratic model {-dec * t * (2 - t):+.1f}) | parts " + ' '.join(f'{k} {v:.1f}' for k, v in self.parts.items()))
                    if ob2 < obj: break
                    t /= 2
                ok = ob2 < obj
                if not ok: self.log("    no decrease down to t 1/64"); stop = 'line search'
                else: c, F, g, chi2, TR, obj = c2, F2, g2, chi22, TR2, ob2
            if not ok and stable: break
            if hook is not None:
                TR, stable = hook(c, TR)
                F, g, chi2, TR = acc(c, TR); obj = chi2 + c @ P @ c
        if iters == 0:                                        # no step taken (e.g. the start's profiling): nothing to report
            self.gn_status = dict(converged=False, reason='no iterations run', warning='', stop='none', newton_dec=np.nan,
                                  min_eig=np.nan, n_floor_field=0, schur_min_eig=np.nan, schur_top='')
            return c, F, chi2, TR
        self.gn_status = st = gn_check(F + P, dec, self.gn_tol, self.K, stop, self.gnames)
        self.log(f"    [gn] {'converged' if st['converged'] else 'NOT CONVERGED'}: {st['reason']}")
        if st['warning']: self.log(f"    [gn] WARNING: {st['warning']}")
        return c, F, chi2, TR

    def newton_step(self, A, b):
        """Gauss-Newton step A^-1 b, with a trust region on the charge model's own globals (gain, recombination; logarithmic):
        their model is strongly non-linear along its nearly degenerate combination, where an undamped step can reach
        unphysical values. If any of them would move by more than glob_step, Levenberg-Marquardt damping lam diag(A) on
        their block (a positive-definite modification: still a descent direction) is raised until the largest move is
        glob_step."""
        Ds, w0, V0 = scaled_eig(A)                            # Jacobi-scaled, curvature floored (scaled_eig)
        nfl = int((w0 < EIG_FLOOR).sum())
        if nfl: self.log(f"    curvature floor: {nfl} scaled eigenvalues < {EIG_FLOOR:g} (min {w0[0]:.3g}) not stepped")

        def solve(M_):
            d_, w_, V_ = scaled_eig(M_) if M_ is not A else (Ds, w0, V0)
            keep = w_ >= EIG_FLOOR                            # directions the data and prior determine; none other is stepped
            return d_ * (V_ @ np.where(keep, (V_.T @ (d_ * b)) / np.where(keep, w_, 1.), 0.))
        dc = solve(A)
        ic = np.array([self.K + i for i, n in enumerate(self.gnames) if n in self.charge.own], int)
        if not len(ic) or self.glob_step <= 0 or np.abs(dc[ic]).max() <= self.glob_step: return dc
        D = np.zeros(len(b)); D[ic] = np.diag(A)[ic]
        lo, hi = 0., 1.
        while np.abs(solve(A + hi * np.diag(D))[ic]).max() > self.glob_step: hi *= 10
        for _ in range(40):
            lam = np.sqrt(lo * hi) if lo > 0 else hi / 1e3
            if np.abs(solve(A + lam * np.diag(D))[ic]).max() > self.glob_step: lo = lam
            else: hi = lam
            if lo > 0 and hi / lo < 1.05: break
        d2 = solve(A + hi * np.diag(D))
        self.log(f"    trust region on the charge globals: undamped step {np.round(dc[ic], 4).tolist()} -> {np.round(d2[ic], 4).tolist()} (lam {hi:.3g})")
        return d2

    def fit(self, c0=None, iters=12, report=None):
        """Field fit from c0 (default 0) at the start tracks (init_tracks). Returns c, F (+ prior: the inverse covariance),
        chi2, tracks."""
        c = np.zeros(self.KG)
        if c0 is not None: c0 = np.asarray(c0, float); c[:len(c0)] = c0
        if self.G: self.set_phi(c[self.K:])
        c, F, chi2, TR = self.gn(c, self.init_tracks(), iters, report)
        return c, F + self.prior, chi2, TR

    def cut(self, chi2_cut, TR):
        """drop the muons with chi2/dof (at the last field pass) above chi2_cut; returns the kept indices and their tracks."""
        keep = np.where(self.pm <= chi2_cut)[0]
        self.log(f"[cut] chi2/dof > {chi2_cut:g}: dropping {len(self.mu) - len(keep)} muons")
        self.mu = [self.mu[j] for j in keep]; self.B = None
        return keep, [TR[j] for j in keep]
