"""The closure's true cosmic-muon paths (one copy for run_stage1 and gen_ideal).

A muon i of seed ``seed``: a cosmic chord (zenith cos^0.25-uniform, through the top face of the box), an entry momentum
from the spectrum given that its CSDA range exceeds the chord (calib.muon.draw_p; own RNG stream), and a Highland angle
random walk at the CSDA momentum along the path (calib.muon.theta2_along), sampled at 8 nseg points in true length; the
muon leaves where its SCATTERED path crosses a face. A path shorter than MIN_LEN_CM is redrawn (next attempt).
Frame F (cm): the box [lo, hi] (calib.frame.Frame).
"""
import numpy as np
import jax.numpy as jnp

from calib import muon as MUON
from calib.frame import perp

MIN_LEN_CM = 50.


def clip(p, u, lo, hi, min_len=MIN_LEN_CM):
    """the line p + t u clipped to the box [lo, hi]: (entry point, chord length), or None if it misses the box or its
    chord is not longer than min_len."""
    t0, t1 = -np.inf, np.inf
    for a in range(3):
        if abs(u[a]) < 1e-12:
            if not lo[a] <= p[a] <= hi[a]: return None
            continue
        ta, tb = sorted(((lo[a] - p[a]) / u[a], (hi[a] - p[a]) / u[a]))
        t0, t1 = max(t0, ta), min(t1, tb)
    return (p + t0 * u, t1 - t0) if t1 - t0 > min_len else None


def true_path(i, seed, spec, nseg, lo, hi, mcs=1.0, attempt=0):
    """the true path of muon i (frame F, cm): dict(p0, u: the chord's entry and direction; p: entry momentum, GeV;
    rf (nf, 3), sf (nf,): the path and its true path length; m (nf, 2): the scattering offsets along e1, e2 (x mcs);
    e1, e2; rng: the path's RNG, for later draws of the same muon)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); Lb = hi - lo
    rng = np.random.RandomState(1000 * seed + i + 100000 * attempt)
    while True:
        cz = rng.uniform() ** 0.25
        sz = np.sqrt(1 - cz * cz); ph = rng.uniform(0, 2 * np.pi)
        u = np.array([sz * np.cos(ph), -cz, sz * np.sin(ph)])
        p = np.array([rng.uniform(lo[0] - Lb[0], hi[0] + Lb[0]), hi[1], rng.uniform(lo[2] - Lb[2] / 2, hi[2] + Lb[2] / 2)]) - u * 300.
        r = clip(p, u, lo, hi)
        if r is not None: break
    p0, L = r
    p_GeV = MUON.draw_p(np.random.RandomState(700000000 + 1000 * seed + i), spec, L)
    NF = 8 * nseg                                              # continuous truth, finely sampled in true length
    sf = np.linspace(0., L, NF); dsf = L / (NF - 1)
    e1, e2 = perp(u)
    th2 = np.asarray(MUON.theta2_along(np.log(p_GeV), jnp.asarray(0.5 * (sf[1:] + sf[:-1]), jnp.float32)), float)[:, None]
    th = np.cumsum(np.sqrt(th2 * dsf) * rng.standard_normal((NF - 1, 2)), 0)
    m = mcs * np.concatenate([np.zeros((1, 2)), np.cumsum(th * dsf, 0)])
    rf = p0 + sf[:, None] * u + m[:, :1] * e1 + m[:, 1:] * e2
    ins = np.all((rf >= lo - 1e-6) & (rf <= hi + 1e-6), 1)
    nf = int(np.argmin(ins)) if not ins.all() else NF
    if sf[nf - 1] < MIN_LEN_CM: return true_path(i, seed, spec, nseg, lo, hi, mcs, attempt + 1)   # exits within 50 cm: redraw
    return dict(p0=p0, u=u, p=p_GeV, rf=rf[:nf], sf=sf[:nf], m=m[:nf], e1=e1, e2=e2, rng=rng)
