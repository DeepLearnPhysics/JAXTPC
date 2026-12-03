"""Ideal stage-2 inputs straight from the muon generator (no image, no stage 1), any seed.

True paths generated as in run_stage1.make_muon (cosmic chord, CSDA scattering; its own RNG streams), then
the summary stage 1 would ideally produce: points at (k + 0.5)/n of the apparent chord, exactly on
the apparent curve y = r + D(r); the exact cumulative collected charge (CSDA dE/dx along the track with ``landau``
fluctuations per group, 'moyal' or 'gauss' with variance kappa per cm, or 'none'; Modified Box at the local |E| and dE/dx);
a transverse point sd ``sd_um``. Momentum: calib.muon.SPECTRUM, given that the muon crosses the box (CSDA range > its chord
length, as calib.muon.l_prior; own RNG stream; returned as 'p'); energy loss and scattering along the track (calib.muon).
``mcs`` scales the scattering offsets. ``smooth``: the points are stage 1's spline fit of the apparent curve instead
(knots 'tn' = linspace(0, 1, n + 1) in the chord parameter, least squares over NSEG deposits uniform in it: the transverse
offsets go through calib.stage1.spline_matrix; along the chord the point stays at its parameter), as stage 1 delivers them.
"""
import numpy as np
import jax.numpy as jnp

import common as C
from calib.stage1 import recomb, spline_matrix  # noqa: E402
from calib import muon as MUON  # noqa: E402

LX, LY, LZ = C.BOX
NSEG = 1620                                                    # sets the fine sampling of the true path (8 NSEG points)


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


def perp(u):
    a = np.array([1., 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1., 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def make(i, seed, Dfn, emag, mcs=1.0, hit_cm=2.0, sd_um=24.0, attempt=0, landau='moyal', kappa=0.048, smooth=False):
    rng = np.random.RandomState(1000 * seed + i + 100000 * attempt)
    while True:
        cz = rng.uniform() ** 0.25
        sz = np.sqrt(1 - cz * cz); ph = rng.uniform(0, 2 * np.pi)
        u = np.array([sz * np.cos(ph), -cz, sz * np.sin(ph)])
        p = np.array([rng.uniform(-LX, 2 * LX), LY / 2, rng.uniform(-LZ / 2, 1.5 * LZ)]) - u * 300.
        r = clip(p, u)
        if r is not None: break
    p0, L = r
    rp = np.random.RandomState(700000000 + 1000 * seed + i); p_GeV = 0.; sp = MUON.SPECTRUM
    while p_GeV < sp['pmin'] or float(MUON.csda_range(np.log(p_GeV))) <= L: p_GeV = sp['median'] * np.exp(sp['sd'] * rp.standard_normal())
    NF = 8 * NSEG
    sf = np.linspace(0., L, NF); dsf = L / (NF - 1)
    e1, e2 = perp(u)
    th2 = np.asarray(MUON.theta2_along(np.log(p_GeV), jnp.asarray(0.5 * (sf[1:] + sf[:-1]), jnp.float32)), float)[:, None]
    th = np.cumsum(np.sqrt(th2 * dsf) * rng.standard_normal((NF - 1, 2)), 0)
    m = mcs * np.concatenate([np.zeros((1, 2)), np.cumsum(th * dsf, 0)])
    rf = p0 + sf[:, None] * u + m[:, :1] * e1 + m[:, 1:] * e2
    ins = np.all((rf >= np.array([0., -LY / 2, 0.]) - 1e-6) & (rf <= np.array([LX, LY / 2, LZ]) + 1e-6), 1)
    nf = int(np.argmin(ins)) if not ins.all() else NF
    rf, sf = rf[:nf], sf[:nf]
    if sf[-1] < 50.: return make(i, seed, Dfn, emag, mcs, hit_cm, sd_um, attempt + 1, landau, kappa, smooth)
    af = rf + Dfn(rf)
    d_ = np.asarray(MUON.dedx_along(np.log(p_GeV), jnp.asarray(sf, jnp.float32)), float)
    if landau != 'none':                                        # per-group dE/dx fluctuation, BEFORE recombination (own RNG stream:
        rl = np.random.RandomState(500000000 + 1000 * seed + i); gl = 3 * sf[-1] / NSEG     # the paths stay those of the no-Landau run)
        z = rl.standard_normal(NSEG // 3 + 1)
        if landau == 'moyal': z = (-np.log(z ** 2) - (np.euler_gamma + np.log(2))) / (np.pi / np.sqrt(2))
        q = 1 + np.sqrt(kappa / gl) * z
        if landau == 'moyal': q = np.maximum(q, 0.05)           # run_stage1's clip
        d_ = d_ * q[np.minimum((sf / gl).astype(int), len(q) - 1)]
    fEf = d_ * recomb(d_, 10., E_kVcm=emag(rf) / 1000.)          # collected MeV per cm: Modified Box at the local |E| and dE/dx
    Qf = np.concatenate([[0.], np.cumsum(dsf * 0.5 * (fEf[1:] + fEf[:-1]))])
    A, B = af[0], af[-1]; tf = np.maximum.accumulate((af - A) @ (B - A) / ((B - A) @ (B - A)))
    L_app = np.linalg.norm(np.diff(af, axis=0), axis=1).sum()
    n = max(5, int(L_app / hit_cm)); tk = (np.arange(n) + 0.5) / n
    rk = np.stack([np.interp(tk, tf, rf[:, a]) for a in range(3)], 1)
    y = rk + Dfn(rk)                                            # exactly on the (model's) apparent curve
    if smooth:                                                  # stage 1's spline fit of the apparent curve
        u_ = (B - A) / np.linalg.norm(B - A); Et = np.stack(perp(u_)); tg = np.linspace(0., 1., NSEG)
        keep = np.concatenate([[True], np.diff(tf) > 0])
        og = np.stack([np.interp(tg, tf[keep], (af[keep] - A) @ Et[a]) for a in range(2)], 1)
        tn = np.linspace(0., 1., n + 1)
        nodes = np.linalg.lstsq(spline_matrix(tn, tg), og, rcond=None)[0]
        y = y - np.outer((y - A) @ Et[0], Et[0]) - np.outer((y - A) @ Et[1], Et[1]) + (spline_matrix(tn, tk) @ nodes) @ Et
    Qk = np.interp(tk, tf, Qf)
    qbar = Qk[-1] / (L_app * (n - 0.5) / n)
    tg = np.gradient(y, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    Cy = np.zeros((3 * n, 3 * n))
    for k in range(n):
        Cy[3 * k:3 * k + 3, 3 * k:3 * k + 3] = (sd_um * 1e-4) ** 2 * (np.eye(3) - np.outer(tg[k], tg[k]))
    m = m[:nf]
    return dict(id=i, n=n, y=y, Cy=Cy, Q=Qk, CQ=1e-6 * qbar ** 2 * np.eye(n), L_app=L_app, qbar=qbar, gl=3 * sf[-1] / NSEG,
                rt_end=np.stack([rf[0], rf[-1]]), scat=10 * np.abs(m).max(), E=np.stack([e1, e2]), p=p_GeV,
                **(dict(tn=np.linspace(0., 1., n + 1)) if smooth else {}))
