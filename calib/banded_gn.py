"""Track-band (sparse) K-weighted loss and Gauss-Newton normal equations for the wire forward model.

A fit scores the residual d = (S - O)/n of each plane with a separable symmetric kernel K, given per
axis as ((ow, kw), (ot, kt)) offsets and taps (stage 1 passes the noise precision along time):
L = <d, K d>. S (the prediction) lives on a band around the track and O enters only through K O.
Expanding

    n^2 L = <S, K S> - 2 <S, K O> + <O, K O>

every term except the constant <O, K O> needs S only on its support and K only out to its radius.
So with K O and <O, K O> precomputed once per muon, the loss and its normal equations
G = J^T K J / n^2, g = J^T (K S - K O) / n^2 are sums over the track's pixels and their kernel
neighbours, in a compact pixel table of fixed size ``cap`` per plane, built from the factorised
forward (DetectorSimulator.forward_segments_local / response_patch / patch_meta). Kernels that are
the identity across wires take a banded-tile matmul path (TILE).
U returned below is max(unique support pixels, |support dilated across wires|); the result is
valid only while U <= cap (the caller checks).
"""
import numpy as np
import jax
import jax.numpy as jnp


def _cells(sim, params, loc_pl, U0_pl, pl):
    """Per-cell flat pixel ids, values and the d(value)/du factors (4,N,kW,kH)."""
    wi, ti = loc_pl[0], loc_pl[1]
    dr, wo, to, inten = U0_pl
    kW, kH, wz, tz, nw, nt = sim.patch_meta[pl]
    f = lambda a, b, c: sim.response_patch(params, pl, a, b, c)
    C = f(dr, wo, to)
    val = (C * inten[:, None, None]).reshape(-1)
    wp = wi[:, None] - wz + jnp.arange(kW)[None]
    tq = ti[:, None] - tz + jnp.arange(kH)[None]
    ok = ((wp >= 0) & (wp < nw))[:, :, None] & ((tq >= 0) & (tq < nt))[:, None, :]
    idx = jnp.where(ok, wp[:, :, None] * nt + tq[:, None, :], -1).reshape(-1)
    okf = ok.reshape(-1)
    return idx, val * okf, okf, (f, dr, wo, to, inten, C), (nw, nt)


def _compact(idx, cap):
    order = jnp.argsort(idx); ids = idx[order]
    seg = jnp.concatenate([jnp.zeros(1, jnp.int32),
                           jnp.cumsum((ids[1:] != ids[:-1]).astype(jnp.int32))])
    cid = jnp.zeros_like(seg).at[order].set(seg)
    pix = jnp.full(cap, -1, jnp.int32).at[cid].max(idx, mode='drop')
    return cid, pix, seg[-1] + 1


def _gather_sum(src_pix, nw, nt, dst_pix, offs, taps, vals, along_w):
    """out(x) = sum_o taps[o] * vals(x + o) for x in dst_pix, vals given on src_pix (compact)."""
    cap = src_pix.shape[0]
    idmap = jnp.full(nw * nt, -1, jnp.int32).at[jnp.where(src_pix >= 0, src_pix, nw * nt)].set(
        jnp.arange(cap, dtype=jnp.int32), mode='drop')
    pw, pt = dst_pix // nt, dst_pix % nt

    def body(acc, o):
        a, w = o
        qw, qt = (pw + a, pt) if along_w else (pw, pt + a)
        ok = (dst_pix >= 0) & (qw >= 0) & (qw < nw) & (qt >= 0) & (qt < nt)
        nid = jnp.where(ok, idmap[jnp.clip(qw * nt + qt, 0, nw * nt - 1)], -1)
        g = jnp.take(vals, jnp.clip(nid, 0), axis=-1)
        return acc + w * jnp.where(nid >= 0, g, 0.), None

    z = jnp.zeros(vals.shape[:-1] + dst_pix.shape, vals.dtype)
    out, _ = jax.lax.scan(body, z, (offs, taps))
    return out


def _neighbour_sum(pix, nw, nt, kern, vals):
    """(K v)(x) for every compact pixel x (K separable): time pass onto the support dilated
    across wires (D), then the wire pass back onto the support. Returns (Kv, |D|)."""
    (ow, kw), (ot, kt) = kern
    cap = pix.shape[0]
    pw = pix // nt
    cand = pix[None, :] + ow[:, None] * nt
    okc = (pix[None, :] >= 0) & (pw[None, :] + ow[:, None] >= 0) & (pw[None, :] + ow[:, None] < nw)
    big = nw * nt
    cs = jnp.sort(jnp.where(okc, cand, big).ravel())
    nD = jnp.sum((cs < big) & jnp.concatenate([jnp.ones(1, bool), cs[1:] != cs[:-1]]))   # true |D|
    D = jnp.unique(cs, size=cap, fill_value=big)          # truncated if |D| > cap: caller checks U
    D = jnp.where(D < big, D, -1)
    T = _gather_sum(pix, nw, nt, D, ot, kt, vals, along_w=False)        # (..., cap) on D
    Kv = _gather_sum(D, nw, nt, pix, ow, kw, T, along_w=True)          # (..., cap) on pix
    return Kv, nD


TILE = True                                                # time-only kernels: banded-tile matmul path


def _time_only(kern):
    """True for a kernel that is identity across wires (one wire tap at offset 0) with contiguous
    time offsets -R..R (the stage-1 noise precision)."""
    (ow, kw), (ot, kt) = kern
    try:
        ow_, kw_, ot_ = np.asarray(ow), np.asarray(kw), np.asarray(ot)
    except Exception:                                      # traced kernel: not static, use the scan path
        return False
    R = (ot_.shape[0] - 1) // 2
    return (ow_.shape == (1,) and int(ow_[0]) == 0 and float(kw_[0]) == 1.0
            and np.array_equal(ot_, np.arange(-R, R + 1)))


TGRP_BYTES = 96 * 2 ** 20                                  # tile-group K block size


def _time_tile_op(pix, nt, kern):
    """K restricted to the compact support, applied as block-tridiagonal T x T tiles (T >= R).

    The compact table is sorted by flat id (wire-major, time-minor), so two support pixels on the same
    wire with |dt| <= R are at most R apart in compact index (times strictly increase along a wire
    run): with T >= R every coupling lies in the same or an adjacent tile. Entry (i, j) is
    taps[t_j - t_i] when same wire and |dt| <= R, else 0 -- exactly the pairs the tap scan sums
    (it only reads support pixels). The tiles are built group by group inside a scan (never all at
    once: cap ~ 4e5 slots would be GBs) and groups with no support pixel are skipped (lax.cond)."""
    (_, _), (ot, kt) = kern
    R = (ot.shape[0] - 1) // 2
    T = max(32, -(-R // 32) * 32)
    cap = pix.shape[0]

    def apply(vals):                                                 # (L, cap) -> (L, cap)
        L = vals.shape[0]                                            # group: K block and (L, g, 3, T) operand
        g = int(max(1, min(-(-cap // T), TGRP_BYTES // (3 * T * T * 4), 4 * TGRP_BYTES // (3 * T * L * 4))))
        nb = -(-cap // (T * g)) * g; ng = nb // g
        pp = jnp.pad(pix, (0, nb * T - cap), constant_values=-1).reshape(nb, T)
        ok = pp >= 0; w = jnp.where(ok, pp // nt, -1); t = pp % nt
        pad1 = lambda a, f: jnp.concatenate([jnp.full((1, T), f, a.dtype), a, jnp.full((1, T), f, a.dtype)])
        wp, tp, okp = pad1(w, -2), pad1(t, 0), pad1(ok, False)      # (nb + 2, T): tile b at row b + 1
        anyg = ok.reshape(ng, g * T).any(1)
        V = jnp.pad(vals, ((0, 0), (T, nb * T - cap + T))).reshape(L, nb + 2, T)

        def grp(k):
            s0 = k * g
            sl = lambda a: jax.lax.dynamic_slice_in_dim(a, s0, g + 2, 0)
            wq, tq, okq = sl(wp), sl(tp), sl(okp)                    # tiles s0-1 .. s0+g
            Vq = jax.lax.dynamic_slice_in_dim(V, s0, g + 2, 1)        # (L, g+2, T)
            nbr = lambda a: jnp.stack([a[:-2], a[1:-1], a[2:]], 1)   # (g, 3, T)
            wr, tr, okr = wq[1:-1], tq[1:-1], okq[1:-1]
            wn, tn, okn = nbr(wq), nbr(tq), nbr(okq)
            dt = tn[:, :, None, :] - tr[:, None, :, None]            # (g, 3, T_row, T_col)
            m = (okr[:, None, :, None] & okn[:, :, None, :] & (wn[:, :, None, :] == wr[:, None, :, None])
                 & (jnp.abs(dt) <= R))
            Kb = jnp.where(m, kt[jnp.clip(dt + R, 0, 2 * R)], 0.).astype(vals.dtype)
            Vn = jnp.stack([Vq[:, :-2], Vq[:, 1:-1], Vq[:, 2:]], 2)  # (L, g, 3, T)
            return jnp.einsum('bsrc,lbsc->lbr', Kb, Vn)              # (L, g, T)

        out = jax.lax.map(lambda k: jax.lax.cond(anyg[k], grp, lambda _: jnp.zeros((L, g, T), vals.dtype), k),
                          jnp.arange(ng))                            # (ng, L, g, T)
        return jnp.moveaxis(out, 0, 1).reshape(L, nb * T)[:, :cap]
    return apply


def _kop(pix, nw, nt, kern):
    """K on the compact support: returns (apply(vals (L, cap)) -> (L, cap), |D|). Builds the support
    structures ONCE (the scan path below rebuilds its index maps on every call)."""
    if TILE and _time_only(kern):
        return _time_tile_op(pix, nt, kern), jnp.sum(pix >= 0).astype(jnp.int32)
    nD = _neighbour_sum(pix, nw, nt, kern, jnp.zeros((1, pix.shape[0])))[1]
    return (lambda v: _neighbour_sum(pix, nw, nt, kern, v)[0]), nD


KROWS_BYTES = 512 * 2 ** 20                                 # largest K J^T row block (normal_equations)
BLK = 1024                                                 # float32 partial-sum length (see _blocks)


def _blocks(v):
    """Partial sums over blocks of BLK pixels. The S-dependent terms are ~ the signal energy and
    nearly cancel against the constant <O,KO>, so the final sum is done in float64 by the caller
    (one float32 sum over the whole table would cost ~1e-10 per muon, above the late-stage gains)."""
    n = -(-v.shape[0] // BLK) * BLK
    return jnp.pad(v, (0, n - v.shape[0])).reshape(-1, BLK).sum(1)


def loss(sim, params, local_fn, theta, KO, nrm, kern, cap):
    """Block partial sums of sum_planes n^-2 (<S,KS> - 2<S,KO>) (add <O,KO>/n^2 in float64), and U."""
    loc = local_fn(theta)
    L = []; U = jnp.int32(0)
    for pl in range(len(KO)):
        U0_pl = tuple(loc[pl][2:6])
        idx, val, _, _, (nw, nt) = _cells(sim, params, loc[pl], U0_pl, pl)
        cid, pix, u = _compact(idx, cap); U = jnp.maximum(U, u)
        Sc = jax.ops.segment_sum(val, cid, num_segments=cap)
        okc = pix >= 0
        Sc = jnp.where(okc, Sc, 0.)
        KOc = jnp.where(okc, KO[pl].reshape(-1)[jnp.clip(pix, 0)], 0.)
        Kapp, nD = _kop(pix, nw, nt, kern[pl]); U = jnp.maximum(U, nD)
        KS = Kapp(Sc[None])[0]
        L.append(_blocks(Sc * (KS - 2 * KOc) / nrm[pl] ** 2))
    return jnp.concatenate(L), U


def normal_equations(sim, params, local_fn, theta, tangents, KO, nrm, kern, cap, dch=64):
    """G (P,P), g (P,), loss block sums (as `loss`), U -- from the compact pixel table + kernel sums.
    The per-cell Jacobian (cells x P) and K J are built `dch` directions at a time (lax.map), so
    memory is set by dch, not P (all P directions at once would hold a cells x P Jacobian)."""
    cont = lambda th: tuple(jnp.stack(L_[2:6]) for L_ in local_fn(th))
    U0, ju = jax.linearize(cont, theta)
    loc = jax.lax.stop_gradient(local_fn(theta))
    P = jax.tree_util.tree_leaves(tangents)[0].shape[0]
    ch = min(dch, P); Pp = -(-P // ch) * ch
    # tangents through the forward also `ch` at a time (all P at once holds P copies of the
    # traced-Delta intermediates)
    tb = jax.tree_util.tree_map(lambda t: jnp.pad(t, ((0, Pp - P),) + ((0, 0),) * (t.ndim - 1))
                                .reshape(Pp // ch, ch, *t.shape[1:]), tangents)
    dU = tuple(d_.reshape(Pp, *d_.shape[2:])[:P] for d_ in jax.lax.map(jax.vmap(ju), tb))  # (P, 4, N)
    G = jnp.zeros((P, P)); g = jnp.zeros(P); L = []; U = jnp.int32(0)
    for pl in range(len(KO)):
        idx, val, okf, (f, dr, wo, to, inten, C), (nw, nt) = _cells(sim, params, loc[pl], U0[pl], pl)
        dC = jax.vmap(lambda e: jax.jvp(f, (dr, wo, to),
                                        (e[0] * jnp.ones_like(dr), e[1] * jnp.ones_like(wo),
                                         e[2] * jnp.ones_like(to)))[1])(jnp.eye(3))   # (3,N,kW,kH)
        dv = jnp.concatenate([dC * inten[None, :, None, None], C[None]], 0)          # (4,N,kW,kH)
        cid, pix, u = _compact(idx, cap); U = jnp.maximum(U, u)
        okc = pix >= 0

        def jc_chunk(dUc):                                                           # (ch,4,N) -> (ch,cap)
            J = jnp.einsum('knwh,pkn->nwhp', dv, dUc).reshape(-1, ch) * okf[:, None]
            return jnp.where(okc[None], jax.ops.segment_sum(J, cid, num_segments=cap).T, 0.)
        dUp = jnp.pad(dU[pl], ((0, Pp - P), (0, 0), (0, 0)))
        Jcp = jax.lax.map(jc_chunk, dUp.reshape(Pp // ch, ch, *dUp.shape[1:]))     # (Pp/ch,ch,cap)
        Jf = Jcp.reshape(Pp, cap)                                                    # padded rows are 0
        Sc = jnp.where(okc, jax.ops.segment_sum(val, cid, num_segments=cap), 0.)
        KOc = jnp.where(okc, KO[pl].reshape(-1)[jnp.clip(pix, 0)], 0.)
        Kapp, nD = _kop(pix, nw, nt, kern[pl]); U = jnp.maximum(U, nD)
        KS = Kapp(Sc[None])[0]
        if TILE and _time_only(kern[pl]):                  # row blocks of J through each K tile group at once
            # K J^T for all P rows at once is another (P, cap) array per plane (~12 GB at P ~ 1000):
            # take the largest block of `ch`-row chunks with K Jb^T under KROWS_MB
            nb = Pp // ch; budget = KROWS_BYTES
            m = max([d for d in range(1, nb + 1) if nb % d == 0 and d * ch * cap * 4 <= budget] or [1])
            KJ = jax.lax.map(lambda Jb: Jf @ Kapp(Jb).T, Jf.reshape(nb // m, m * ch, cap))
            Gp = jnp.moveaxis(KJ, 0, 1).reshape(Pp, Pp)
        else:
            KJcols = jax.lax.map(lambda Jb: Jf @ Kapp(Jb).T, Jcp)
            Gp = jnp.moveaxis(KJcols, 0, 1).reshape(Pp, Pp)
        n2 = nrm[pl] ** 2
        G = G + Gp[:P, :P] / n2                                                      # col block b = J K Jb^T
        g = g + (Jf @ (KS - KOc))[:P] / n2
        L.append(_blocks(Sc * (KS - 2 * KOc) / n2))
    return G, g, jnp.concatenate(L), U
