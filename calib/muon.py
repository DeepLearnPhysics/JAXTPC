"""Muon physics along a track from its entry momentum (shared by the closure generators and stage 2).

CSDA energy loss with the PDG muon table in LAr (tools.particle_generator): kinetic energy T(s) = R^-1(R(T0) - s) at
true path length s from the entry; mean dE/dx(s) = table(T(s)); multiple-scattering angle variance per cm
(13.6 MeV / (beta p(s)))^2 / X0 (Highland without its log term). jnp, differentiable in the log entry momentum l
(GeV) and s; mcs_cov is numpy float64; the
table functions take xp=np for float64 host use.
"""
import numpy as np
import jax.numpy as jnp

from tools.particle_generator import _load_dedx_table, build_csda_range_table

M_MU = 105.658                                            # MeV
X0_CM = 14.0                                              # LAr radiation length

# The pseudo data's cosmic momentum spectrum at the box entry (the known input of the closure): log-normal in p (GeV), p >= pmin.
# A muon of apparent path length L that crosses the box also has CSDA range > L (see l_prior).
SPECTRUM = dict(median=3.0, sd=0.8, pmin=1.0)
# log entry momentum grid (GeV) for priors and posteriors: 0.3 .. 100 GeV (spectrum median x exp(+4.6 sd)), step 0.01
L_FINE = np.arange(np.log(0.3), np.log(100.) + 1e-9, 0.01)

_T, _D = _load_dedx_table()
_R_np, _TR_np = (np.asarray(v, float) for v in build_csda_range_table(np.log(_T), _D, 4000))
_TAB = {np: (np.log(_T), np.asarray(_D, float), _R_np, _TR_np)}
_TAB[jnp] = tuple(jnp.asarray(v, jnp.float32) for v in _TAB[np])


def kinetic(l, xp=jnp):
    """kinetic energy (MeV) at momentum exp(l) GeV."""
    p = 1e3 * xp.exp(l)
    return xp.sqrt(p * p + M_MU ** 2) - M_MU


def csda_range(l, xp=jnp):
    """CSDA range (cm) of a muon of momentum exp(l) GeV."""
    _, _, R, TR = _TAB[xp]
    return xp.interp(xp.log(kinetic(l, xp)), xp.log(TR), R)


def T_along(l, s, xp=jnp):
    """kinetic energy (MeV) at path length s (cm) from an entry at momentum exp(l) GeV (clipped at the table's floor)."""
    _, _, R, TR = _TAB[xp]
    return xp.interp(xp.maximum(csda_range(l, xp) - s, R[0]), R, TR)


def dedx_along(l, s, xp=jnp):
    """mean dE/dx (MeV/cm) at path length s."""
    LT, DD, _, _ = _TAB[xp]
    return xp.interp(xp.log(T_along(l, s, xp)), LT, DD)


def theta2_along(l, s, xp=jnp):
    """scattering angle variance per cm (rad^2 / cm, per transverse direction) at path length s."""
    T = T_along(l, s, xp); E = T + M_MU
    bp = (T * (T + 2 * M_MU)) / E                         # beta p = p^2 / E, MeV
    return (13.6 / bp) ** 2 / X0_CM


def l_prior(L_cm, spec=SPECTRUM):
    """log prior weights on L_FINE (normalised, -inf where impossible) for a muon of apparent path length L_cm: the spectrum,
    restricted to momenta whose CSDA range exceeds L_cm (it crosses the box)."""
    lp = np.where((np.exp(L_FINE) >= spec['pmin']) & (csda_range(L_FINE, np) > L_cm),
                  -0.5 * ((L_FINE - np.log(spec['median'])) / spec['sd']) ** 2, -np.inf)
    return lp - np.log(np.exp(lp - lp.max()).sum()) - lp.max()


def mcs_cov(l, s_eval, w=None):
    """covariance (per transverse direction) of the scattering offsets at path lengths s_eval (>= 0) from an entry at
    s = 0 with zero offset and angle: C(a, b) = integral_0^min(a, b) (a - t)(b - t) theta2(t) dt
    = a b W0(m) - (a + b) W1(m) + W2(m), W_k(x) = integral_0^x t^k theta2, with theta2 piecewise constant between the
    sorted evaluation points (its midpoint value). l scalar: at that log entry momentum; l an array with weights w: the
    mixture sum_j w_j C(l_j) (C is linear in theta2), the exact covariance when the momentum is only known to that
    distribution. numpy, float64."""
    s_eval = np.asarray(s_eval, float)
    nodes = np.unique(np.concatenate([[0.], s_eval]))
    mid = 0.5 * (nodes[1:] + nodes[:-1])
    l = np.atleast_1d(np.asarray(l, float))
    wl = np.ones(1) if w is None else np.asarray(w, float) / np.sum(w)
    th = wl @ theta2_along(l[:, None], mid[None, :], np)
    W = [np.concatenate([[0.], np.cumsum(th * (nodes[1:] ** (k + 1) - nodes[:-1] ** (k + 1)) / (k + 1))]) for k in range(3)]
    Wk = [np.interp(s_eval, nodes, Wi) for Wi in W]      # exact at the nodes
    a, b = s_eval[:, None], s_eval[None, :]
    im = np.where(a <= b, np.arange(len(s_eval))[:, None], np.arange(len(s_eval))[None, :])
    W0, W1, W2 = (v[im] for v in Wk)
    return a * b * W0 - (a + b) * W1 + W2


def scattering_l(l, w):
    """the single log momentum with the mixture's mean theta2 scale: 1 / p_eff^2 = E_w[1 / p^2] (a label for warm starts)."""
    w = np.asarray(w, float) / np.sum(w)
    return -0.5 * np.log(w @ np.exp(-2 * np.asarray(l, float)))
