"""Truth-free start of the stage-1 image fit: a polyline fitted to the thresholded wire images.

  * geometry: per plane an affine map global mm -> (wire, tick), probed from the simulator's own
    response to point deposits (centroid of S^2, so the bipolar induction planes are centred too);
  * hits: pixels with |obs| above ``thr`` x the plane's robust noise sd, weight obs^2;
  * line: per plane the weighted principal axis of the hits in (wire pitch, tick) mm; the 3D
    direction is the null vector of the three "projection parallel to the plane's axis" conditions,
    a point from the three "on the plane's axis" conditions; extent from the hits' spread along it;
  * polyline: nodes every ``node_cm`` refined by robust least squares (scipy least_squares, soft-L1, nodes
    bounded to the box + 10 cm) of a two-sided distance in every plane: hits to the projected polyline,
    and points sampled along the projected polyline to their nearest hit (so no node can wander off
    where it is unseen), plus a weak equal-spacing term;
  * orientation: the first point is the upper end (cosmic muons go down: larger global y);
  * ends pushed out by ``ext_mm`` along the end segments: an end that falls short of the true one sees
    no image gradient (the response does not reach the missing charge), an overshooting one does.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree



def probe_geometry(forward, nseg, lo_mm, hi_mm, rng=None):
    """forward(pos (nseg,3) mm, de (nseg,), dx) -> per-plane images; point deposits at 10 random positions uniform in the
    global box [lo_mm, hi_mm] (inside the volume). Returns per plane M (2, 4): (wire, tick) = M @ [x, y, z, 1] (global mm),
    and the largest residual of the affine fit."""
    rng = np.random.RandomState(0) if rng is None else rng
    P = np.stack([rng.uniform(a, b, 10) for a, b in zip(lo_mm, hi_mm)], 1)
    rows = []
    for p in P:
        de = 100.0 / nseg                                # MeV per deposit; dx so dE/dx = 2 MeV/cm (a low dE/dx recombines to zero charge)
        S = forward(np.tile(p, (nseg, 1)).astype(np.float32), np.full(nseg, de, np.float32), np.float32(5.0 * de))
        rows.append([centroid(np.asarray(s, np.float64)) for s in S])
    X = np.concatenate([P, np.ones((len(P), 1))], 1)
    M = []
    for pl in range(len(rows[0])):
        Y = np.array([r[pl] for r in rows])
        M.append(np.linalg.lstsq(X, Y, rcond=None)[0].T)
    res = max(np.abs(X @ m.T - np.array([r[pl] for r in rows])).max() for pl, m in enumerate(M))
    return M, res


def centroid(s):
    w = s ** 2; w = w * (w > 1e-3 * w.max())
    iw, it = np.nonzero(w); ww = w[iw, it]
    return np.array([iw @ ww, it @ ww]) / ww.sum()


def hits(obs, thr=5.0, max_hits=3000, rng=None):
    rng = np.random.RandomState(0) if rng is None else rng
    out = []
    for o in obs:
        o = np.asarray(o, np.float64)
        sd = 1.4826 * np.median(np.abs(o - np.median(o)))
        iw, it = np.nonzero(np.abs(o) > thr * sd)
        w = o[iw, it] ** 2
        if len(w) > max_hits:
            k = rng.choice(len(w), max_hits, replace=False, p=w / w.sum()); iw, it = iw[k], it[k]; w = np.ones(max_hits) * w.mean()
        out.append((iw.astype(float), it.astype(float), w / w.max(), np.stack(np.nonzero(np.abs(o) > thr * sd), 1).astype(float)))
    return out


def _to_mm(M, pitch_mm, tick_mm):
    """affine map in plane mm units: u = D @ M, D = diag(pitch_mm, tick_mm)."""
    return np.diag([pitch_mm, tick_mm]) @ M


def charge_curve(obs, M, A, B, pitch_mm, thr=5.0, deg=4, nf=101, min_span_frac=0.15, c_mm=10.0):
    """Smooth 3D curve (nf, 3) global mm from cross-plane cumulative-charge matching between the ends A, B (used for
    the wire windows and the orientation only; the curve's own ends come from the fit).
    Per plane wire_p(f) from the cumulative |obs| > thr sd per wire; per f the weighted least squares point
    (wire_p rows weighted 1 / |span_p|, i.e. sigma_w = sigma_f |dw/df|; planes spanning < min_span_frac L in wire
    pitch dropped: their wire need not be monotonic along the track; tick row from the plane with the largest span);
    then a degree-``deg`` polynomial in f fitted to the points by IRLS (Huber, c_mm), f in [0.02, 0.98], evaluated on [0, 1]."""
    fk = np.linspace(0, 1, nf); W, T, SP = [], [], []
    L = np.linalg.norm(B - A)
    for o, m in zip(obs, M):
        o = np.abs(np.asarray(o, np.float64)); sd = 1.4826 * np.median(np.abs(o - np.median(o)))
        q = o * (o > thr * sd)
        wa, wb = m[0, :3] @ A + m[0, 3], m[0, :3] @ B + m[0, 3]; span = wb - wa
        lo, hi = int(max(0, np.floor(min(wa, wb)) - 5)), int(min(len(q) - 1, np.ceil(max(wa, wb)) + 5))
        qw = q[lo:hi + 1].sum(1); tick = (q[lo:hi + 1] @ np.arange(q.shape[1])) / np.maximum(qw, 1e-30)
        w = np.arange(lo, hi + 1, dtype=float)
        if span < 0: qw, tick, w = qw[::-1], tick[::-1], w[::-1]
        c = np.cumsum(qw)
        if c[-1] <= 0: W.append(None); T.append(None); SP.append(0.); continue
        c = (c - 0.5 * qw) / c[-1]; k = qw > 0
        W.append(np.interp(fk, c[k], w[k])); T.append(np.interp(fk, c[k], tick[k])); SP.append(abs(span))
    use = [p for p in range(len(M)) if W[p] is not None and SP[p] * pitch_mm >= min_span_frac * L]
    if len(use) < 2: use = sorted(range(len(M)), key=lambda p: -SP[p])[:2]
    pb = int(np.argmax(SP)); N = np.zeros((nf, 3))
    for j in range(nf):
        R = [M[p][0, :3] for p in use] + [M[pb][1, :3]]
        Y = [W[p][j] - M[p][0, 3] for p in use] + [T[pb][j] - M[pb][1, 3]]
        Wt = np.array([1.0 / max(SP[p], 1.0) for p in use] + [1.0 / max(SP[pb], 1.0)])
        N[j] = np.linalg.lstsq(np.array(R) * Wt[:, None], np.array(Y) * Wt, rcond=None)[0]
    sel = (fk >= 0.02) & (fk <= 0.98); X = np.vander(fk, deg + 1); wt = np.ones(sel.sum())
    for _ in range(15):
        cf = np.linalg.lstsq(X[sel] * np.sqrt(wt)[:, None], N[sel] * np.sqrt(wt)[:, None], rcond=None)[0]
        r = np.linalg.norm(X[sel] @ cf - N[sel], axis=1); wt = 1.0 / np.maximum(r / c_mm, 1.0)
    return X @ cf, dict(planes=use, spans=SP)


def resample(P, n):
    """Polyline P (m, 3) resampled to n points uniform in length."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0.], np.cumsum(seg)])
    sg = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(sg, cum, P[:, k]) for k in range(3)], 1)


def hit_start(obs, M, pitch_mm, tick_mm, nseg, box_mm, node_cm=20.0, thr=5.0, ext_mm=0.0, rng=None, init='chord'):
    """Start for calib.stage1.Stage1.fit: A0, B0 (global mm), points (nseg, 3), length (cm), info.
    M: probe_geometry's maps; pitch_mm: the planes' wire spacing; tick_mm: drift per tick; box_mm: (lo, hi) the volume in
    global mm (the nodes are bounded to it + 10 cm).
    init: the initial nodes of the polyline least squares, 'chord' (the straight line) or 'charge' (charge_curve)."""
    H = hits(obs, thr, rng=rng)
    Mm = [_to_mm(m, pitch_mm, tick_mm) for m in M]
    U = [np.stack([pitch_mm * h[0], tick_mm * h[1]], 1) for h in H]
    W = [h[2] for h in H]
    TREE = [cKDTree(h[3] * np.array([pitch_mm, tick_mm])) for h in H]   # all hits
    # straight line from the per-plane principal axes
    rows, rhs = [], []
    for m, u, w in zip(Mm, U, W):
        c = w @ u / w.sum(); C = ((u - c) * w[:, None]).T @ (u - c) / w.sum()
        ev, V = np.linalg.eigh(C); a = V[:, 1]; n = np.array([-a[1], a[0]])
        rows.append(n @ m[:, :3]); rhs.append(n @ (c - m[:, 3]))
    d = np.linalg.svd(np.array(rows))[2][-1]
    P0 = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    # extent: hits' parameter along the line in each plane, from the plane where it projects longest
    lens = [np.linalg.norm(m[:, :3] @ d) for m in Mm]; pl = int(np.argmax(lens)); m = Mm[pl]
    a2 = m[:, :3] @ d; s = (U[pl] - (m[:, :3] @ P0 + m[:, 3])) @ a2 / (a2 @ a2)
    s0, s1 = np.percentile(s, [0.2, 99.8])
    A, B = P0 + s0 * d, P0 + s1 * d
    if A[1] < B[1]: A, B = B, A
    L = np.linalg.norm(B - A)
    K = max(2, int(round(L / (10 * node_cm))) + 1)
    N0 = A[None] + np.linspace(0, 1, K)[:, None] * (B - A)[None]
    if init == 'charge':                                 # initial nodes on the smooth charge-matched curve (hits LSQ refines)
        N0 = resample(charge_curve(obs, M, A, B, pitch_mm, thr)[0], K)

    def resid(th):
        N = th.reshape(K, 3); r = []
        for m, u, w in zip(Mm, U, W):
            Q = N @ m[:, :3].T + m[:, 3]                     # projected nodes (K, 2) mm
            a, b = Q[:-1], Q[1:]; ab = b - a; l2 = np.maximum((ab ** 2).sum(1), 1e-9)
            t = np.clip(((u[:, None] - a[None]) * ab[None]).sum(-1) / l2, 0, 1)
            dd = np.linalg.norm(u[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
            r.append(np.sqrt(w) * dd)
            tq = (np.arange(NS) + 0.5) / NS                  # polyline -> nearest hit
            sp = a[:, None] + tq[None, :, None] * ab[:, None]
            r.append(np.sqrt(len(u) / sp[..., 0].size) * TREE[len(r) // 2].query(sp.reshape(-1, 2))[0])
        sl = np.linalg.norm(np.diff(N, axis=0), axis=1)
        r.append(np.sqrt(len(U[0]) / K) * 0.1 * (sl - sl.mean()))
        return np.concatenate(r)

    NS = 20
    lo = np.asarray(box_mm[0], float) - 100.; hi_ = np.asarray(box_mm[1], float) + 100.
    x0 = np.clip(N0, lo + 1, hi_ - 1).ravel()
    sol = least_squares(resid, x0, loss='soft_l1', f_scale=3.0, max_nfev=200, bounds=(np.tile(lo, K), np.tile(hi_, K)))
    N = sol.x.reshape(K, 3)
    if N[0, 1] < N[-1, 1]: N = N[::-1]
    N = N.copy(); r0 = resid(sol.x)
    for e, f in ((0, 1), (-1, -2)):
        v = N[e] - N[f]; N[e] = N[e] + ext_mm * v / np.linalg.norm(v)
    seg = np.linalg.norm(np.diff(N, axis=0), axis=1); cum = np.concatenate([[0.], np.cumsum(seg)])
    sg = np.linspace(0, cum[-1], nseg)
    pts = np.stack([np.interp(sg, cum, N[:, k]) for k in range(3)], 1)
    r = r0
    info = dict(K=K, nhits=[len(w) for w in W], rms_mm=float(np.sqrt(np.mean(r ** 2))), cost=float(sol.cost))
    return N[0].copy(), N[-1].copy(), pts, cum[-1] / 10, info


def move_ends(pts, dA, dB, nseg):
    """Polyline pts (n, 3) with its first end moved out by dA and its last by dB (mm, negative: trimmed),
    resampled to nseg points uniform in length."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0.], np.cumsum(seg)])
    uA = pts[0] - pts[min(5, len(pts) - 1)]; uA /= np.linalg.norm(uA)
    uB = pts[-1] - pts[max(-6, -len(pts))]; uB /= np.linalg.norm(uB)
    sg = np.linspace(-dA, cum[-1] + dB, nseg)
    out = np.stack([np.interp(sg, cum, pts[:, k]) for k in range(3)], 1)
    lo, hi = sg < 0, sg > cum[-1]
    out[lo] = pts[0] + (-sg[lo])[:, None] * uA; out[hi] = pts[-1] + (sg[hi] - cum[-1])[:, None] * uB
    return out


def scan_ends(chi2, pts, nseg, half_mm=15.0, step_mm=1.5, rounds=2):
    """Move each end along the track to the minimum of chi2(points) (the image chi2 of the start), A and B
    in turn. Returns the points and the shifts (mm, + = extended)."""
    dA = dB = 0.
    grid = np.arange(-half_mm, half_mm + 1e-9, step_mm)
    for _ in range(rounds):
        cA = [chi2(move_ends(pts, dA + g, dB, nseg)) for g in grid]; dA += grid[int(np.argmin(cA))]
        cB = [chi2(move_ends(pts, dA, dB + g, nseg)) for g in grid]; dB += grid[int(np.argmin(cB))]
        grid = grid / 4
    return move_ends(pts, dA, dB, nseg), dA, dB
