"""Stage 1: per-muon apparent-curve and charge fit to the wire image, with NO field.

The image of a muon depends on the drift field only through WHERE its charge lands (the apparent
curve) and HOW MUCH lands (charge per length: dE/dx x recombination R(|E|)). So each muon is
fitted on its own, field-free: a natural cubic spline in apparent space (end points + transverse
node offsets every ``node_cm``) and a charge per group of ``group`` segments, by Levenberg-
Marquardt on the exact chi2 of the correlated wire noise (calib/banded_gn.py with the noise
PRECISION as the separable kernel), with a Gaussian (Landau-width) prior on the group charges.

``summarize`` turns a fit into what stage 2 needs (the stage-1 -> stage-2 schema):
    y    (n, 3)   apparent points, one per spline knot interval (midpoints), along the curve, frame F, cm
    Cy   (3n, 3n) their covariance (from the stage-1 Hessian), cm^2
    Q    (n,)     cumulative collected charge (MeV of deposit x recombination) up to each point
    CQ   (n, n)   its covariance
    qbar, gl      mean collected charge per apparent cm; charge-group length (cm)
    with sensitivities: Jy (n, 3, G), JQ (n, G), Sphi, gphi (Stage1.sensitivity)
    n, L_app      point count, apparent length (cm)
    tn   (n + 1,) the spline knots in the chord parameter t in [0, 1]: when the true curve is not a spline (scattering
                  below the knot spacing), y estimates the spline fit of it, smoothing_operator(tn, n) @ curve, not the curve

Geometry: one volume with its anode at global x = 0 and the drift volume at x < 0 (drift_direction
+1), y and z centred (the closure detector). Frame F (cm): x = distance from the anode, y centred, z in [0, LZ].
"""
import os
import time

import numpy as np
import scipy.fft as sp_fft
import scipy.linalg as SL
from scipy.ndimage import correlate1d
import jax
import jax.numpy as jnp

from calib import banded_gn as BG
from tools.noise import load_noise_params, _get_noise_spectrum_shape, _generate_noise_for_plane

_NCPU = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 1
SENS_REFINE = 8                                   # Stage1.sensitivity: PCG steps refining the profiling of theta


def to_global_mm(r, LZ):                                       # frame F (cm) -> simulator (mm)
    return np.stack([-10 * r[:, 0], 10 * r[:, 1], 10 * (r[:, 2] - LZ / 2)], 1)


def to_F(p_mm, LZ):                                            # simulator (mm) -> frame F (cm)
    return np.stack([-p_mm[..., 0] / 10, p_mm[..., 1] / 10, p_mm[..., 2] / 10 + LZ / 2], -1)


def perp(u):
    a = np.array([1., 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1., 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def recomb(de, dx_mm, alpha=0.93, beta=0.212, rho=1.396, E_kVcm=0.5):
    """Modified-box survival R(dE/dx) at the nominal field (the simulator's configuration)."""
    xi = beta * (de / (dx_mm / 10.0)) / (rho * E_kVcm)
    return np.log(alpha + xi) / xi


def recomb_inv(Q, dx_mm, alpha=0.93, beta=0.212, rho=1.396, E_kVcm=0.5):
    """Deposit (MeV) in a step dx_mm whose collected charge de * recomb(de, dx_mm) is Q."""
    k = rho * E_kVcm * (dx_mm / 10.0) / beta
    return k * (np.exp(Q / k) - alpha)


def recomb_slope(de, dx_mm, h=1e-4):
    return ((de + h) * recomb(de + h, dx_mm) - (de - h) * recomb(de - h, dx_mm)) / (2 * h)


def smoothing_operator(tn, n, m=4):
    """What summarize's points estimate when the true curve is not a spline: A (n, M) maps a curve's transverse offsets at
    M = m n points tf uniform in the chord parameter t to the points' offsets, by the least-squares natural-spline fit
    (stage 1's deposits are uniform in t and its transverse model is this spline; the line is reproduced exactly). The
    image weights the deposits about equally, so plain least squares (checked against the truth on the closure). m = 4: A C A' within 2e-5 (max relative) of the 1620-deposit grid. Returns (A, tf)."""
    tf = np.linspace(0., 1., m * n); tk = (np.arange(n) + 0.5) / n
    Sf = spline_matrix(tn, tf)                               # full column rank (m >= 2 points per knot interval)
    return spline_matrix(tn, tk) @ np.linalg.solve(Sf.T @ Sf, Sf.T), tf


def spline_matrix(tn, ts):
    """Natural cubic spline through knots tn, evaluated at ts, as a linear map (len(ts), len(tn))."""
    n = len(tn); h = np.diff(tn)
    A = np.zeros((n, n)); Bm = np.zeros((n, n))
    A[0, 0] = A[-1, -1] = 1.0
    i = np.arange(1, n - 1)
    A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
    Bm[i, i - 1], Bm[i, i], Bm[i, i + 1] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    Mk = np.linalg.solve(A, Bm)                              # second derivatives = Mk @ y
    k = np.clip(np.searchsorted(tn, ts, side='right') - 1, 0, n - 2)
    t = (ts - tn[k]) / h[k]; hk = h[k]
    S = np.zeros((len(ts), n))
    S[np.arange(len(ts)), k] += 1 - t; S[np.arange(len(ts)), k + 1] += t
    c0 = hk ** 2 / 6 * ((1 - t) ** 3 - (1 - t)); c1 = hk ** 2 / 6 * (t ** 3 - t)
    S += c0[:, None] * Mk[k] + c1[:, None] * Mk[k + 1]
    return S


class Noise:
    """Correlated wire noise: the closure spectrum with one series rms per plane (median wire
    length), so the precision kernel (inverse circulant covariance along time) is exact."""

    def __init__(self, cfg, scale=1.0, taps_tol=1e-4):
        self.NT = NT = cfg.num_time_steps
        nx_, ny_, nz_, ef, es = load_noise_params(cfg.noise_spectrum_path)
        self.spn = np.asarray(_get_noise_spectrum_shape(NT, ef, es, 1e6 / cfg.time_step_us), np.float64)
        npl = cfg.volumes[0].n_planes
        self.sig_s = [float(np.median(np.asarray(cfg.volumes[0].wire_lengths_m[pl], np.float64) * nz_ + ny_)) * scale
                      for pl in range(npl)]
        self.sig_w = float(nx_) * scale
        self.taps = [self._precision_taps(pl, taps_tol) for pl in range(npl)]
        self._kf = {}

    def cov_kernel(self, pl):
        """Autocovariance along time of one wire's noise (circular, length NT)."""
        c = np.fft.irfft(self.spn ** 2, n=self.NT); c = c / c[0]
        out = self.sig_s[pl] ** 2 * c; out[0] += self.sig_w ** 2
        return out

    def _precision_taps(self, pl, tol):
        prec = np.real(np.fft.ifft(1.0 / np.real(np.fft.fft(self.cov_kernel(pl)))))   # circulant inverse
        k = np.fft.fftshift(prec); mid = self.NT // 2
        keep = np.nonzero(np.abs(k) > tol * np.abs(k).max())[0]
        R = int(max(mid - keep.min(), keep.max() - mid))
        return np.arange(-R, R + 1), k[mid - R: mid + R + 1]

    def sample(self, key, pl, nw):
        return _generate_noise_for_plane(key, nw, self.NT, jnp.asarray(self.spn, jnp.float32),
                                         jnp.full(nw, self.sig_s[pl], jnp.float32), self.sig_w)

    def apply_K(self, img, pl):
        """out[:, n] = sum_o t_o img[:, n + o] (zero outside the window), float64."""
        o, t = self.taps[pl]
        R = int(o[-1])
        img = np.asarray(img, np.float64)
        if R <= 40:
            return correlate1d(img, np.asarray(t, np.float64), axis=1, mode='constant', cval=0.0)
        n = sp_fft.next_fast_len(self.NT + 2 * R)
        if (pl, n) not in self._kf:                          # correlation = convolution with reversed taps
            k = np.zeros(n); k[:R + 1] = t[R::-1]; k[n - R:] = t[:R:-1]
            self._kf[(pl, n)] = sp_fft.rfft(k)
        F = sp_fft.rfft(img, n=n, axis=1, workers=_NCPU)
        return sp_fft.irfft(F * self._kf[(pl, n)], n=n, axis=1, workers=_NCPU)[:, :img.shape[1]]

    def quad_K(self, a, pl):
        """<a, K a> (float64) over the wire rows where a != 0 (K acts along time only)."""
        a = np.asarray(a, np.float64); ar = a[np.any(a != 0, axis=1)]
        return float(np.sum(ar * self.apply_K(ar, pl))) if ar.size else 0.0

    def expected_chi2(self, shapes):
        """<chi2> of pure noise over planes of these shapes under the truncated precision."""
        return sum(int(np.prod(s)) * float(sum(t * self.cov_kernel(pl)[o_ % self.NT] for o_, t in zip(*self.taps[pl])))
                   for pl, s in enumerate(shapes))


class Stage1:
    """theta = [A (3), B (3), node offsets (NN, 2) along fixed e1/e2, group charges (NG)], mm/MeV.

    The jitted normal equations / loss take the per-muon data (spline matrix, index maps, K O) as
    ARGUMENTS and theta padded to a bucket of ``pbucket`` parameters, so XLA compiles once per
    bucket, not once per muon. Padding = extra node-offset slots after the charges whose spline
    columns are exactly zero: they move nothing and only G[:P, :P], g[:P] are used.
    """

    def __init__(self, sim, noise, nseg=12960, group=24, node_cm=2.5, iters=10, kappa=0.048,
                 cap_patches=135, dch=32, pbucket=None, prm=None, log=print):
        """prm: simulator parameters the image model uses (default the simulator's own); the sensitivities are
        relative changes about it. cap_patches: size of the per-plane pixel table of the band loss, in response
        patches (kW x kH pixels each); a fit that overflows it logs a warning."""
        assert nseg % group == 0
        self.sim, self.noise, self.log = sim, noise, log
        self.NSEG, self.GRP, self.NG = nseg, group, nseg // group
        self.node_cm, self.iters, self.kappa = node_cm, iters, kappa
        self.pbucket = pbucket or 2 * dch
        self.PRM = PRM = sim.default_sim_params if prm is None else prm
        self.cap = cap = cap_patches * max(m.kW * m.kH for m in sim.patch_meta)
        npl = sim.config.volumes[0].n_planes
        KERN = tuple(((jnp.zeros(1, jnp.int32), jnp.ones(1, jnp.float32)),
                      (jnp.asarray(o, jnp.int32), jnp.asarray(t, jnp.float32))) for o, t in noise.taps)
        NRM = tuple(1.0 for _ in range(npl))
        WEND = jnp.ones(nseg).at[0].set(0.5).at[-1].set(0.5)    # end deposits: half cells
        NSEG, GRP, NG = nseg, group, self.NG

        def segs(th, SMp, tnp, Ej, ioff, iq0):
            NNb = SMp.shape[1] - 2
            A, B = th[0:3], th[3:6]
            off = jnp.concatenate([jnp.zeros((1, 2)), th[ioff].reshape(NNb, 2), jnp.zeros((1, 2))])
            P_ = A[None] + tnp[:, None] * (B - A)[None] + off @ Ej
            pos = SMp @ P_
            dx = jnp.sum(jnp.linalg.norm(pos[1:] - pos[:-1], axis=1)) / (NSEG - 1)
            de = jnp.repeat(jax.lax.dynamic_slice(th, (iq0,), (NG,)), GRP) / GRP * WEND
            return pos, de, dx

        def local(th, data):
            return sim.forward_segments_local(PRM, *segs(th, *data))

        self._segs = jax.jit(segs)
        self._segs_fn = segs
        self._sens = {}
        self._ne = jax.jit(lambda th, data, KO: BG.normal_equations(
            sim, PRM, lambda t: local(t, data), th, jnp.eye(th.shape[0], dtype=jnp.float32), KO, NRM, KERN, cap, dch))
        self._lo = jax.jit(lambda th, data, KO: BG.loss(sim, PRM, lambda t: local(t, data), th, KO, NRM, KERN, cap))
        self.forward = jax.jit(lambda pos, de, dx: sim.forward_segments(PRM, pos, de, dx))

    def curve(self, A0, B0, L_cm):
        """Parametrisation of one muon: node count, frame, padded spline data."""
        NN = max(1, int(round(L_cm / self.node_cm)) - 1)
        d = B0 - A0; e1, e2 = perp(d / np.linalg.norm(d))
        return self.curve_nn(NN, e1, e2)

    def curve_nn(self, NN, e1, e2):
        NSEG, NG = self.NSEG, self.NG
        P = 6 + 2 * NN + NG
        tn = np.linspace(0., 1., NN + 2)
        SM = np.asarray(jnp.asarray(spline_matrix(tn, np.linspace(0., 1., NSEG)), jnp.float32))
        Pb = -(-P // self.pbucket) * self.pbucket
        NNb = NN + (Pb - P + 1) // 2; Pb = 6 + 2 * NNb + NG
        SMp = np.zeros((NSEG, NNb + 2), np.float32)             # rows: A, real nodes, pad nodes, B
        SMp[:, :NN + 1] = SM[:, :NN + 1]; SMp[:, -1] = SM[:, NN + 1]
        tnp = np.ones(NNb + 2, np.float32); tnp[:NN + 1] = tn.astype(np.float32)[:NN + 1]
        ioff = np.concatenate([6 + np.arange(2 * NN), P + np.arange(2 * (NNb - NN))]).astype(np.int32)
        data = (jnp.asarray(SMp), jnp.asarray(tnp), jnp.asarray(np.stack([e1, e2]), jnp.float32),
                jnp.asarray(ioff), jnp.int32(6 + 2 * NN))
        return dict(NN=NN, e1=e1, e2=e2, P=P, Pb=Pb, tn=tn, data=data)

    def start_chi2(self, obs, A0, B0, L_cm, init_points, q0, KO=None):
        """Image chi2 (up to the constant <O, K O>) of the start configuration fit() would build. KO: the
        whitened observation (per plane), reused across calls."""
        cv = self.curve(A0, B0, L_cm); P, data = cv['P'], cv['data']
        idx = np.linspace(0, self.NSEG - 1, cv['NN'] + 2).round().astype(int)
        rel = init_points[idx] - (A0 + np.outer(cv['tn'], B0 - A0))
        off0 = np.stack([rel @ cv['e1'], rel @ cv['e2']], 1)[1:-1]
        th = np.concatenate([A0, B0, off0.ravel(), q0, np.zeros(cv['Pb'] - P)])
        if KO is None: KO = tuple(jnp.asarray(self.noise.apply_K(np.asarray(o, np.float64), pl), jnp.float32) for pl, o in enumerate(obs))
        Lb, _ = self._lo(jnp.asarray(th, jnp.float32), data, KO)
        return float(np.sum(np.asarray(Lb, np.float64))), KO

    def fit(self, obs, A0, B0, L_cm, init_points, q0, m0, off_jitter=None, tag=''):
        """Fit one muon image ``obs`` (per plane (nw, nt)). Start: end points A0, B0 (global mm),
        node offsets from ``init_points`` (NSEG, 3, global mm; + off_jitter(shape) if given),
        group charges q0 (NG,) and their prior mean m0, MeV. L_cm (a length estimate) sets the
        node count and the charge-prior width. Returns the fit record (theta, its information matrix H incl.
        the charge prior, the fitted deposits) used by ``summarize``."""
        NSEG, NG, GRP = self.NSEG, self.NG, self.GRP
        cv = self.curve(A0, B0, L_cm); P, data = cv['P'], cv['data']
        pad = lambda t: jnp.asarray(np.concatenate([np.asarray(t, np.float64), np.zeros(cv['Pb'] - P)]), jnp.float32)
        idx = np.linspace(0, NSEG - 1, cv['NN'] + 2).round().astype(int)
        d = B0 - A0; rel = init_points[idx] - (A0 + np.outer(cv['tn'], d))
        off0 = np.stack([rel @ cv['e1'], rel @ cv['e2']], 1)[1:-1]
        if off_jitter is not None: off0 = off0 + off_jitter(off0.shape)
        th = np.concatenate([A0, B0, off0.ravel(), q0])
        obs64 = [np.asarray(o, np.float64) for o in obs]
        KO = tuple(jnp.asarray(self.noise.apply_K(o, pl), jnp.float32) for pl, o in enumerate(obs64))
        OKO = sum(float(np.sum(o * np.asarray(k, np.float64))) for o, k in zip(obs64, KO))

        def ne(th_):
            G_, g_, _, U_ = self._ne(pad(th_), data, KO)
            return np.asarray(G_, np.float64)[:P, :P], np.asarray(g_, np.float64)[:P], int(U_)

        def chi2_img(th_):
            Lb, U = self._lo(pad(th_), data, KO)
            return float(np.sum(np.asarray(Lb, np.float64))) + OKO, int(U)

        # charge prior (Gaussian approx. of the Landau spread): q_g ~ N(m, (sig_rel m)^2), m free
        sig_rel = np.sqrt(self.kappa / (GRP * L_cm / (NSEG - 1)))
        iq = slice(6 + 2 * cv['NN'], P)

        def prior(th_, m_):
            sg = sig_rel * m_
            return (th_[iq] - m_) / sg, np.eye(NG) / sg, -np.ones(NG) / sg

        def info(G, r_, Jq, Jm):                              # (P+1) information matrix incl. the prior
            H = np.zeros((P + 1, P + 1)); H[:P, :P] = G
            H[iq, iq] += Jq.T @ Jq; H[iq, -1] += Jq.T @ Jm; H[-1, iq] += Jm @ Jq; H[-1, -1] += Jm @ Jm
            return H

        m_ = m0; lam = 1e-3
        c_img, U = chi2_img(th)
        r_, _, _ = prior(th, m_); c_tot = c_img + r_ @ r_
        c_start = c_img
        hist = []; last_ne = None; t0 = time.time()
        for it in range(self.iters):
            G, g, Une = ne(th); last_ne = (th, G, Une)
            r_, Jq, Jm = prior(th, m_)
            H = info(G, r_, Jq, Jm); b = np.zeros(P + 1); b[:P] = g
            b[iq] += Jq.T @ r_; b[-1] += Jm @ r_
            ok = False
            for _ in range(8):
                Dg = np.diag(H).copy(); Dg[Dg <= 0] = 1.0
                step = -np.linalg.solve(H + lam * np.diag(Dg), b)
                th2, m2 = th + step[:P], m_ + step[-1]
                c2, U2 = chi2_img(th2)
                r2, _, _ = prior(th2, m2); t2 = c2 + r2 @ r2
                if t2 < c_tot:
                    th, m_, c_img, c_tot, U = th2, m2, c2, t2, U2; lam = max(lam / 5, 1e-9); ok = True; break
                lam *= 10
            hist.append((c_img, c_tot, lam))
            if U > self.cap: self.log(f'  WARNING {tag}: pixel table overflow U {U} > cap {self.cap}')
            self.log(f'  {tag} it {it}: chi2 image {c_img:.1f} total {c_tot:.1f} lam {lam:.0e} U {U} {"" if ok else "(no decrease)"}')
            if not ok or (len(hist) > 1 and hist[-2][1] - c_tot < 0.05): break
        # information matrix at the solution; when the last iteration made no step, theta is the point
        # the last normal equations were built at: reuse them (deterministic)
        if last_ne is not None and last_ne[0] is th:
            G, U = last_ne[1], last_ne[2]
        else:
            G, _, U = ne(th)
        r_, Jq, Jm = prior(th, m_)
        H = info(G, r_, Jq, Jm)
        pos, de_fit, dx_fit = (np.asarray(x) for x in self._segs(pad(th), *data))
        self.log(f'  {tag}: {len(hist)} iterations in {time.time() - t0:.0f} s')
        return dict(theta=th, m=m_, H=H, NN=cv['NN'], e1=cv['e1'], e2=cv['e2'], tn=cv['tn'], A0=A0, B0=B0,
                    chi2_img=c_img, chi2_start=c_start, chi2_prior=float(r_ @ r_),
                    npix=sum(int(np.prod(o.shape)) for o in obs), exp_noise=self.noise.expected_chi2([o.shape for o in obs]),
                    U=U, hist=np.array(hist), pos_fit=pos, de_fit=de_fit, dx_fit=float(dx_fit))


    def sensitivity(self, f, obs, names):
        """Stage-1 export for global simulator parameters phi_j (relative: SimParams field names[j] = nominal x (1 + phi_j)),
        at phi = 0, from the fit record f and its image obs:
          dth (P+1, G)  d theta_hat / d phi (implicit function theorem on f['H'], the fit's information matrix);
          S (G, G), g (G,)  the image's own information on phi with theta profiled: chi2_min(phi) ~ chi2_min(0) + 2 g.phi + phi'S phi
                            (S: Gram matrix of the profiled tangent images in float64, PSD by construction; refine: S_jj
                            after each profiling refinement step / at its start).
        With these, stage 2 sees each muon's summaries as functions of phi (calib.stage2 'globals')."""
        cv = self.curve_nn(f['NN'], f['e1'], f['e2']); P, data = cv['P'], cv['data']
        assert P == len(f['theta']), (P, len(f['theta']))
        G = len(names); key = tuple(names)
        # velocity: at fixed drift time a velocity change only stretches the apparent x, which the curve absorbs; the
        # raw tangent is ~all stretch and its residual is lost in float32. So phi_v is taken with the apparent x
        # co-moving (x -> x (1 + phi_v)): the tangent holds only the residual effect, and the stretch is added back
        # analytically to the summaries (summarize: dy/dphi_v += y_x).
        iv = names.index('velocity_cm_us') if 'velocity_cm_us' in names else -1
        if key not in self._sens:
            PRM, sim, segs = self.PRM, self.sim, self._segs_fn

            def img(phi, th_, data_):
                prm = PRM._replace(**{n: getattr(PRM, n) * (1 + phi[j]) for j, n in enumerate(names)})
                pos, de, dx = segs(th_, *data_)
                if iv >= 0:                                    # velocity co-moves the apparent x (drift time fixed)
                    pos = pos * jnp.array([1., 0., 0.]) * phi[iv] + pos
                    dx = jnp.sum(jnp.linalg.norm(pos[1:] - pos[:-1], axis=1)) / (self.NSEG - 1)
                return sim.forward_segments(prm, pos, de, dx)

            def tang(th_, data_):                              # model image and its phi tangents (G, nw, nt) per plane
                S0, jv = jax.linearize(lambda p: img(p, th_, data_), jnp.zeros(G, jnp.float32))
                return S0, jax.lax.map(jv, jnp.eye(G, dtype=jnp.float32))

            def cross(th_, data_, KT):                         # J_theta' K t_j, (G, Pb)
                _, vjp = jax.vjp(lambda t: img(jnp.zeros(G, jnp.float32), t, data_), th_)
                return jax.lax.map(lambda ct: vjp(ct)[0], KT)

            def resid(th_, data_, D):                          # profiled tangents r_j = t_j + J_theta D_j, (G, nw, nt) per plane
                _, jv = jax.linearize(lambda p, t: img(p, t, data_), jnp.zeros(G, jnp.float32), th_)
                return jax.lax.map(lambda a: jv(a[0], a[1]), (jnp.eye(G, dtype=jnp.float32), D))

            def jth(th_, data_, D):                            # J_theta D_j, (G, nw, nt) per plane
                _, jv = jax.linearize(lambda t: img(jnp.zeros(G, jnp.float32), t, data_), th_)
                return jax.lax.map(jv, D)
            self._sens[key] = (jax.jit(tang), jax.jit(cross), jax.jit(resid), jax.jit(jth))
        tang, cross, resid, jth = self._sens[key]
        th = jnp.asarray(np.concatenate([f['theta'], np.zeros(cv['Pb'] - P)]), jnp.float32)
        S0, T = tang(th, data)
        S0 = [np.asarray(s, np.float64) for s in S0]; T = [np.asarray(t, np.float64) for t in T]
        KT = [np.stack([self.noise.apply_K(t[j], pl) for j in range(G)]) for pl, t in enumerate(T)]
        Hpp = sum(np.einsum('jwt,kwt->jk', t, k) for t, k in zip(T, KT))
        g = sum(np.einsum('jwt,wt->j', k, s - np.asarray(o, np.float64)) for k, s, o in zip(KT, S0, obs))
        Hsp = np.asarray(cross(th, data, tuple(jnp.asarray(k, jnp.float32) for k in KT)), np.float64)[:, :P].T
        b = np.zeros((P + 1, G)); b[:P] = Hsp
        H = 0.5 * (f['H'] + f['H'].T)
        dth = -np.linalg.solve(H, b)
        # profiled gradient: the fit stops at a finite Newton decrement, and phi couples to theta (velocity: the whole
        # curve), so g is taken at the quadratic model's stationary theta: g + dth' g_theta (image + charge prior)
        KO = tuple(jnp.asarray(self.noise.apply_K(np.asarray(o, np.float64), pl), jnp.float32) for pl, o in enumerate(obs))
        Gi, gi, _, _ = self._ne(th, data, KO)
        Gi, gi = np.asarray(Gi, np.float64)[:P, :P], np.asarray(gi, np.float64)[:P]
        iq = slice(6 + 2 * f['NN'], P); w = np.sqrt(np.clip(np.diag(H)[iq] - np.diag(Gi)[iq], 0, None))   # 1 / prior sd
        r = (f['theta'][iq] - f['m']) * w
        gt = np.zeros(P + 1); gt[:P] = gi; gt[iq] += w * r; gt[-1] = -(w * r).sum()
        # the direct term on phi: the IMAGE's information with theta profiled, without stage 1's charge prior (a
        # regulariser of the summaries: the charge pattern along the track is stage 2's ruler model, so the prior must
        # not inform phi). dth keeps the objective that produced the summaries.
        Gs = 0.5 * (Gi + Gi.T); Gs = Gs + 1e-9 * np.diag(np.diag(H)[:P])     # charge groups without image support
        Ai = np.linalg.solve(Gs, Hsp)
        # S as a Gram matrix: the profiled tangent images r_j = t_j + J_theta D_j (D: the theta that absorbs phi_j),
        # S_jk = <r_j, K r_k>, g_j = <K r_j, model - obs>, in float64 on the host. PSD by construction (K PSD) and second
        # order in an error of D. The explicit Schur complement Hpp - Hsp' Gs^-1 Hsp cancels two nearly equal terms (the
        # charges absorb most of phi's effect; ~2e5 measured) assembled in float32, and went non-PSD.
        # D minimises each column's <r_j, K r_j> (separable in j): the lower of the starts -Gs^-1 Hsp and -H^-1 Hsp, then
        # preconditioned conjugate gradients with an exact line search on the quadratic (J p from a theta-only tangent,
        # never as a difference of large images): each step can only lower S_jj, whatever the accuracy of the float32
        # Gs. Preconditioner: the fit's information matrix (image + charge prior; the float32 image-only Gs can be
        # indefinite and give ascent directions).
        Kf = lambda X: [np.stack([self.noise.apply_K(x[j], pl) for j in range(G)]) for pl, x in enumerate(X)]
        ip = lambda X, Y: sum(np.einsum('jwt,jwt->j', x, y) for x, y in zip(X, Y))          # per-column <x_j, y_j>
        Hp_ = H[:P, :P].copy()
        for e_ in range(30):                                  # (a fit without a minimum: shift until PD; only a preconditioner)
            try: Hc = SL.cho_factor(Hp_); break
            except np.linalg.LinAlgError: Hp_ = Hp_ + 1e-6 * np.diag(np.abs(np.diag(H[:P, :P]))) * 10 ** e_

        def start(D_):
            R_ = [np.asarray(r, np.float64) for r in resid(th, data, jnp.asarray(D_, jnp.float32))]; KR_ = Kf(R_)
            return R_, KR_, ip(R_, KR_)
        D = np.zeros((G, cv['Pb'])); D[:, :P] = -Ai.T; R, KR, s1 = start(D)
        D2 = np.zeros((G, cv['Pb'])); D2[:, :P] = -SL.cho_solve(Hc, Hsp).T; R2, KR2, s2 = start(D2)
        use2 = s2 < s1                                        # per column: the lower start
        D[use2] = D2[use2]; R = [np.where(use2[:, None, None], b_, a_) for a_, b_ in zip(R, R2)]
        KR = [np.where(use2[:, None, None], b_, a_) for a_, b_ in zip(KR, KR2)]
        Sjj = [ip(R, KR)]; zq_old = p_old = None
        for _ in range(SENS_REFINE):
            q = np.asarray(cross(th, data, tuple(jnp.asarray(k, jnp.float32) for k in KR)), np.float64)[:, :P]   # J' K r_j, (G, P)
            z = SL.cho_solve(Hc, q.T).T; zq = np.sum(z * q, 1)
            pd = -z if p_old is None else -z + np.maximum(zq / zq_old, 0)[:, None] * p_old                     # PCG (Fletcher-Reeves)
            Pp = np.zeros((G, cv['Pb'])); Pp[:, :P] = pd
            JP = [np.asarray(x, np.float64) for x in jth(th, data, jnp.asarray(Pp, jnp.float32))]; KJP = Kf(JP)
            den = ip(JP, KJP); al = np.where(den > 0, -np.sum(q * pd, 1) / np.where(den > 0, den, 1), 0.)
            al = np.maximum(al, 0.)                                                                       # descent only
            D[:, :P] += al[:, None] * pd; R = [r + al[:, None, None] * jp for r, jp in zip(R, JP)]
            KR = [k + al[:, None, None] * kj for k, kj in zip(KR, KJP)]
            Sjj.append(ip(R, KR)); zq_old, p_old = zq, pd
        S_g = sum(np.einsum('jwt,kwt->jk', r, k) for r, k in zip(R, KR)); S_g = 0.5 * (S_g + S_g.T)
        g_g = sum(np.einsum('jwt,wt->j', k, s - np.asarray(o, np.float64)) for k, s, o in zip(KR, S0, obs))
        return dict(names=list(names), iv=iv, dth=dth, S=S_g, g=g_g, refine=(np.array(Sjj[1:]) / Sjj[0]).tolist(),
                    S_prior=Hpp + b.T @ dth, g_prior=g + dth.T @ gt, g_raw=g, Hpp=Hpp,
                    newton_dec=float(gt @ np.linalg.solve(H, gt)))


def summarize(f, LZ):
    """Stage-2 summary of one stage-1 fit (see module docstring), or a string saying why the fit
    cannot be used: no minimum (Hessian not positive definite) or unphysical deposits."""
    try:                                     # covariance = H^-1: valid only at a minimum. Symmetrized: stage 1
        LH = np.linalg.cholesky(0.5 * (f['H'] + f['H'].T))   # assembles H in float32 (asymmetry ~1e-8 x cond ~1e7)
    except np.linalg.LinAlgError:
        return 'Hessian not positive definite (no minimum)'
    if f['de_fit'].min() <= 0:               # recombination needs dE > 0
        return 'fitted energy deposit <= 0 (unphysical)'
    th, NN, tn = f['theta'], f['NN'], f['tn']; E = np.stack([f['e1'], f['e2']])
    P = len(th)
    NSEG = len(f['de_fit']); GRP = NSEG // (P - 6 - 2 * NN)
    L_app = np.linalg.norm(np.diff(f['pos_fit'], axis=0), axis=1).sum() / 10
    # one point per knot interval (midpoints): the spline has 2 NN + 4 transverse degrees of freedom, so more points than
    # NN + 1 would make the transverse point covariance singular (exactly known combinations, weighted at stage 2's floor)
    nh = NN + 1
    tk = (np.arange(nh) + 0.5) / nh
    jk = np.round(tk * (NSEG - 1)).astype(int)                # deposit index of each point
    Sk = spline_matrix(tn, tk)
    NJ = np.zeros((NN + 2, 3, 6 + 2 * NN))                    # nodes = NJ @ theta[:6+2NN]
    for a in range(3):
        NJ[:, a, a] = 1 - tn; NJ[:, a, 3 + a] = tn
    for j in range(NN):
        NJ[j + 1, :, 6 + 2 * j] = E[0]; NJ[j + 1, :, 7 + 2 * j] = E[1]
    Jy = np.einsum('kn,nap->kap', Sk, NJ)                     # (nh, 3, 6+2NN)
    y_mm = np.einsum('kap,p->ka', Jy, th[:6 + 2 * NN])
    # cumulative collected charge at each point (deposits up to it), linearised in the group charges
    de, dxf = f['de_fit'], f['dx_fit']
    Qseg = de * recomb(de, dxf)
    dQ = recomb_slope(de, dxf)
    w = np.ones(NSEG); w[0] = w[-1] = 0.5
    iq0 = 6 + 2 * NN
    JQ = np.zeros((nh, P))
    for r_, j in enumerate(jk):
        np.add.at(JQ[r_], iq0 + np.arange(j + 1) // GRP, dQ[:j + 1] * w[:j + 1] / GRP)
    Q = np.cumsum(Qseg)[jk]
    # joint covariance of (y (3nh, mm), Q (nh)): Cz = Jall H^-1 Jall^T = W^T W, W = L^-1 [Jall^T; 0]
    Jall = np.zeros((4 * nh, P)); Jall[:3 * nh, :6 + 2 * NN] = Jy.reshape(3 * nh, -1); Jall[3 * nh:] = JQ
    W = SL.solve_triangular(LH, np.vstack([Jall.T, np.zeros((len(LH) - P, 4 * nh))]), lower=True)
    Cz = W.T @ W
    sg = np.tile([-0.1, 0.1, 0.1], nh)                        # frame F (cm): x flips sign, all / 10
    Cy = Cz[:3 * nh, :3 * nh] * np.outer(sg, sg)              # full rank across the track; along it only the end points move
    qbar = Q[-1] / (L_app * (nh - 0.5) / nh)                  # mean collected charge per apparent cm
    out = dict(y=to_F(y_mm, LZ), Cy=Cy, Q=Q, CQ=Cz[3 * nh:, 3 * nh:], n=nh, L_app=L_app,
               qbar=qbar, gl=L_app * GRP / NSEG, tn=tn)   # collected MeV per apparent cm, charge-group length (cm), knots
    if 'sens' in f:                                           # d(y, Q)/d phi of the global simulator parameters (Stage1.sensitivity)
        sn = f['sens']; dz = Jall @ sn['dth'][:P]             # (4 nh, G)
        Jy = (dz[:3 * nh] * sg[:, None]).reshape(nh, 3, -1)
        if sn.get('iv', -1) >= 0: Jy[:, 0, sn['iv']] += out['y'][:, 0]   # the co-moving apparent x (Stage1.sensitivity)
        out.update(Jy=Jy, JQ=dz[3 * nh:], sens_names=list(sn['names']), Sphi=sn['S'], gphi=sn['g'])
    return out
