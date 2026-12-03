"""Scattering covariance factors and each muon's scattering evidence in its log entry momentum l (stage 2), on the device.

Factor. The offsets of the scattered path from its entry line at path lengths t_0 = 0 < t_1 < ... (the nodes) are,
with theta2 (calib.muon.theta2_along) piecewise constant between nodes at its midpoint value (as calib.muon.mcs_cov),
exactly x(t_i) = sum_{j < i} theta_j sqrt(h_j) [(t_i - m_j) xi_j0 - h_j / (2 sqrt 3) xi_j1] with independent unit xi
(h_j, m_j: interval length and midpoint): x = X0 diag(theta) xi. A summary's rows (points, CRT entry, exit) are
T x (T: the stage-1 smoothing operator, or a selection), so Gamma Gamma' = G0 diag(theta2) G0', G0 = T X0 (host,
float64, fixed per muon). theta2 is linear in the scattering density, so a momentum mixture sum_k w_k theta2(l_k) is
exact. The square factor Gamma (rows x rows) is R' of the QR of [(G0 diag theta)'; EPS I] (float32 QR: a factor
accurate to float32 relative precision; forming Gamma Gamma' in float32 would not be, the covariance spans ~1e8 in
scale). EPS (cm) adds an isotropic offset sd far below the point errors and keeps the factor full rank (differentiable).

Evidence. At a fixed field and track linearisation each muon's whitened system is linear: residual r0 (at zero MCS
offsets), fixed nuisances N (track, l of the charge, s), offset columns Mf (per transverse direction, Gamma = I), kappa
prior I. Reducing N and then Mf by QR once (Stage2 kernel 'ev') leaves, per muon, R_M (nk x nk), b, rr, ldN with
  -2 log evidence (REML: all nuisances integrated) = rr + min_kappa |b - R_M (I x Gamma) kappa|^2 + |kappa|^2
                                                    + ldN + log det(I + (I x Gamma)' R_M' R_M (I x Gamma)),
the same number as the full system's profiled chi2 + log det of the whole nuisance curvature (Stage2 'ldf'), but
a function of Gamma(l) alone: no re-tracing, differentiable in l.
"""
import numpy as np
import jax
import jax.numpy as jnp

from calib import muon as MUON

EPS_CM = 1e-5


def basis(m):
    """(G0 (n + 2, 2 (M - 1)), mids (M - 1,)) of a prepared muon (Stage2.prepare: n, se and, from a stage-1 summary,
    As, sf). Rows as Stage2's Gm: points, CRT entry, exit. float64."""
    n = m['n']
    if 'As' in m:
        s_eval = np.concatenate([m['sf'], m['se'][n:]])
        T = np.zeros((n + 2, len(s_eval))); T[:n, :len(m['sf'])] = m['As']; T[n, -2] = T[n + 1, -1] = 1.
    else:
        s_eval = np.asarray(m['se'], float); T = np.eye(n + 2)
    nodes = np.unique(np.concatenate([[0.], s_eval]))
    Tn = np.zeros((n + 2, len(nodes)))
    np.add.at(Tn.T, np.searchsorted(nodes, s_eval), T.T)          # rows on the nodes (exact: s_eval are nodes)
    h = np.diff(nodes); mid = 0.5 * (nodes[1:] + nodes[:-1])
    # T x0_j for the two columns of interval j (nodes i > j): sqrt(h_j) sum_{i>j} T_i (t_i - m_j), -h_j^1.5 / (2 sqrt 3) sum_{i>j} T_i
    B = np.cumsum(Tn[:, ::-1], 1)[:, ::-1][:, 1:]                   # sum over nodes i > j
    A = np.cumsum((Tn * nodes)[:, ::-1], 1)[:, ::-1][:, 1:]
    G0 = np.zeros((n + 2, 2 * len(h)))
    G0[:, 0::2] = np.sqrt(h) * (A - mid * B)
    G0[:, 1::2] = -h ** 1.5 / (2 * np.sqrt(3.)) * B
    return G0, mid


def theta2_mix(nodes, w, mid):
    """sum_k w_k theta2(l_k) at the interval midpoints: nodes, w (Kn,), mid (W,) -> (W,)."""
    return w @ MUON.theta2_along(nodes[:, None], mid[None, :])


def gamma(G0, th2):
    """square factor (r, r) with Gamma Gamma' = G0 diag(theta2) G0' + EPS^2 I (G0 (r, 2W), th2 (W,))."""
    A = G0 * jnp.repeat(jnp.sqrt(th2), 2)[None, :]
    R = jnp.linalg.qr(jnp.concatenate([A.T, EPS_CM * jnp.eye(G0.shape[0], dtype=G0.dtype)]), mode='r')
    return R.T


def ev_value(Rm, b, rr, ldN, G):
    """-2 log evidence of one muon from its reduced system (see the module docstring) at scattering factor G (h, h)."""
    h = G.shape[0]; nk = Rm.shape[0]
    M = jnp.concatenate([Rm[:, :h] @ G, Rm[:, h:] @ G], 1)
    Q, R = jnp.linalg.qr(jnp.concatenate([M, jnp.eye(nk, dtype=M.dtype)]))
    bb = jnp.concatenate([b, jnp.zeros(nk, b.dtype)])
    res = bb - Q @ (Q.T @ bb)
    return rr + res @ res + ldN + 2 * jnp.sum(jnp.log(jnp.abs(jnp.diagonal(R))))


def ev_at_l(red, G0, mid, perm, l):
    """-2 log evidence at log entry momentum l (scalar) of one muon: red = (Rm, b, rr, ldN); perm: the factor's rows in
    the bucket layout (Stage2.build)."""
    return ev_value(*red, gamma(G0, MUON.theta2_along(l, mid))[perm])


def _d012(fun, l):
    """f, f', f'' of a scalar function by nested forward-mode derivatives."""
    g1 = lambda t: jax.jvp(fun, (t,), (jnp.ones_like(t),))
    (f, d1), (_, d2) = jax.jvp(g1, (l,), (jnp.ones_like(l),))
    return f, d1, d2


# batched over muons (leading axis). Sequential lax.map: one QR at a time is faster on the GPU than vmapped QRs at these
# sizes (measured on an H200: 1690 x 190, 128 of them: 0.12 s mapped vs 0.27 s vmapped; 760 x 380: 0.20 vs 0.40 s)
def _pick(tree, i):
    return jax.tree_util.tree_map(lambda a: a[i], tree)


@jax.jit
def ev_grid(red, G0, mid, perm, ls):
    """(B, Gl) -2 log evidence at the per-muon l values ls (B, Gl)."""
    B, Gl = ls.shape
    one = lambda k: ev_at_l(_pick(red, k // Gl), G0[k // Gl], mid[k // Gl], perm[k // Gl], ls[k // Gl, k % Gl])
    return jax.lax.map(one, jnp.arange(B * Gl)).reshape(B, Gl)


@jax.jit
def ev_d012(red, G0, mid, perm, l):
    """per muon (f, f', f'') of the -2 log evidence at l (B,)."""
    return jax.lax.map(lambda k: _d012(lambda t: ev_at_l(_pick(red, k), G0[k], mid[k], perm[k], t), l[k]), jnp.arange(l.shape[0]))


@jax.jit
def gamma_mix(G0, mid, nodes, w):
    """per muon the factor of the momentum mixture (nodes, w) (B, Kn)."""
    return jax.lax.map(lambda k: gamma(G0[k], theta2_mix(nodes[k], w[k], mid[k])), jnp.arange(G0.shape[0]))
