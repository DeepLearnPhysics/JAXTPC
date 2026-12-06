"""Ideal stage-2 inputs straight from the muon generator (no image, no stage 1), any seed.

True paths as run_stage1's (closure/cosmic/muons.true_path: cosmic chord, momentum from ``spec`` given that the muon
crosses the box, CSDA scattering; returned as 'p'), then the summary stage 1 would ideally produce: points at
(k + 0.5)/n of the apparent chord, exactly on the apparent curve y = r + D(r); the exact cumulative collected charge
(CSDA dE/dx along the track with ``landau`` fluctuations per group, 'moyal' (calib.muon.landau_factor) or 'gauss' with
variance ``kappa`` per cm, or 'none'; the simulator's recombination ``rp`` (calib.charge.collected) at the local |E|);
a transverse point sd ``sd_um``. ``mcs`` scales the scattering offsets. ``smooth``: the points are stage 1's spline fit of the apparent curve instead
(knots 'tn' = linspace(0, 1, n + 1) in the chord parameter, least squares over NSEG deposits uniform in it: the transverse
offsets go through calib.stage1.spline_matrix; along the chord the point stays at its parameter), as stage 1 delivers them.
"""
import numpy as np
import jax.numpy as jnp

import common as C
from calib.charge import collected  # noqa: E402
from calib.frame import perp  # noqa: E402
from calib.stage1 import spline_matrix  # noqa: E402
from calib import muon as MUON  # noqa: E402
from muons import true_path  # noqa: E402

NSEG = 1620                                                    # sets the fine sampling of the true path (8 NSEG points)


def make(i, seed, Dfn, emag, *, spec, kappa, rp, mcs=1.0, hit_cm=2.0, sd_um=24.0, landau='moyal', smooth=False):
    tp = true_path(i, seed, spec, NSEG, C.FRAME.lo, C.FRAME.hi, mcs)
    rf, sf, m, p_GeV, e1, e2 = tp['rf'], tp['sf'], tp['m'], tp['p'], tp['e1'], tp['e2']
    dsf = sf[1] - sf[0]                                         # the fine sampling step
    af = rf + Dfn(rf)
    d_ = np.asarray(MUON.dedx_along(np.log(p_GeV), jnp.asarray(sf, jnp.float32)), float)
    if landau != 'none':                                        # per-group dE/dx fluctuation, BEFORE recombination (own RNG stream:
        rl = np.random.RandomState(500000000 + 1000 * seed + i); gl = 3 * sf[-1] / NSEG     # the paths stay those of the no-Landau run)
        z = rl.standard_normal(NSEG // 3 + 1)
        q = MUON.landau_factor(MUON.moyal_std(z), kappa, gl) if landau == 'moyal' else 1 + np.sqrt(kappa / gl) * z
        d_ = d_ * q[np.minimum((sf / gl).astype(int), len(q) - 1)]
    fEf = np.asarray(collected(d_, 1.0, emag(rf), rp), np.float64)   # collected MeV per cm at the local |E| and dE/dx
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
    return dict(id=i, n=n, y=y, Cy=Cy, Q=Qk, CQ=1e-6 * qbar ** 2 * np.eye(n), L_app=L_app, qbar=qbar, gl=3 * sf[-1] / NSEG,
                rt_end=np.stack([rf[0], rf[-1]]), scat=10 * np.abs(m).max(), E=np.stack([e1, e2]), p=p_GeV,
                **(dict(tn=np.linspace(0., 1., n + 1)) if smooth else {}))
