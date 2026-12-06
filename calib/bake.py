"""Bake a fitted field into a simulator SCE map, plus the reconstruction inverse.

    D(r)    traced displacement of a deposit at true r (apparent - true), cm
    E(r)    drift field at r, V/cm
    Dinv(a) correction at apparent a: true = a + Dinv(a) (solves a = r + D(r)), cm

on a regular grid of spacing ``h`` cm over the box, in the simulator's volume-local frame (x from
the anode, y and z centred): frame F shifted by LZ/2 in z (calib.frame.F_to_local). The file is the
simulator's HDF5 SCE map (``tools.utils.save_sce_data``) as one ``shared`` local-frame map:
``efield_map`` = E, ``drift_correction_map`` = [Dx / v0, Dy, Dz] (delta t at the map velocity v0, the
drift velocity at the nominal field and temperature, stored as ``drift_velocity_cm_us``), so the
simulator's drift time at a runtime velocity v is (x + Dx) / v. Dinv is stored alongside as
``calib/Dinv`` (ignored by the simulator). ``check`` measures the trilinear interpolation error of
the baked map against the exact model at random points.
"""
import h5py
import numpy as np

from tools.efield_distortions import interpolate_map_3d
from tools.utils import load_sce_file, save_sce_data
from calib.drift import drift_velocity
from calib.frame import F_to_local


def grid_points(model, h):
    n = [int(np.ceil(L / h)) + 1 for L in model.L]
    ax = [np.linspace(lo, hi, m) for lo, hi, m in zip(model.lo, model.hi, n)]
    P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    return P, n, np.array([a[1] - a[0] for a in ax])


def write_map(path, D, E, lo, step, v0, Dinv=None):
    """Write D, E (nx, ny, nz, 3; local frame) as a shared HDF5 SCE map (module docstring)."""
    D, E = np.asarray(D, np.float64), np.asarray(E, np.float32)
    corr = (D / np.array([v0, 1.0, 1.0])).astype(np.float32)
    save_sce_data(path, shared=dict(efield_map=E, drift_correction_map=corr, origin_cm=np.asarray(lo, np.float64),
                                    spacing_cm=np.asarray(step, np.float64), drift_velocity_cm_us=float(v0)),
                  metadata={'producer': 'calib.bake'})
    if Dinv is not None:
        with h5py.File(path, 'a') as f:
            f.create_dataset('calib/Dinv', data=np.asarray(Dinv, np.float32))
    return path


def read_map(path):
    """A baked map: {'D', 'E' (nx, ny, nz, 3), 'lo', 'step' (3,), 'v0', and 'Dinv' if stored}."""
    s = load_sce_file(path)['shared']
    if s is None:
        raise ValueError(f'{path}: not a shared SCE map (calib.bake writes one)')
    v0 = float(s['drift_velocity_cm_us'])
    m = dict(D=np.asarray(s['drift_correction_map'], np.float64) * np.array([v0, 1.0, 1.0]),
             E=np.asarray(s['efield_map']), lo=np.asarray(s['origin_cm']), step=np.asarray(s['spacing_cm']), v0=v0)
    with h5py.File(path, 'r') as f:
        if 'calib/Dinv' in f:
            m['Dinv'] = np.asarray(f['calib/Dinv'])
    return m


def bake(model, c, path, h=2.5, inverse=True, iters=4, log=print):
    """Write the map of field c (model: calib.potential.PotModel) to path (HDF5). Returns path."""
    P, n, step = grid_points(model, h)
    D = model.D(c, P)
    E = model.E(c, P)
    Dinv = None
    if inverse:                                        # solve r + D(r) = a by Newton (start r = a - D(a))
        r = P - D
        for it in range(iters):
            Dr, Jr = model.DJr(c, r)
            res = r + Dr - P
            r = r - np.linalg.solve(np.eye(3)[None] + Jr, res[..., None])[..., 0]
            log(f'  [bake] inverse it {it}: max |r + D(r) - a| {10 * np.abs(res).max():.4f} mm')
        Dinv = (r - P).reshape(*n, 3)
    nf = int((~np.isfinite(D)).any(-1).sum())
    if nf:
        log(f'  [bake] WARNING: {nf} of {len(D)} grid points have a non-finite D (their drift lines do not reach the '
            f'anode); the simulator refuses a map with non-finite values')
    write_map(path, D.reshape(*n, 3), E.reshape(*n, 3), F_to_local(model.lo, model.L), step,
              float(drift_velocity(model.E0, model.T)), Dinv)
    log(f'  [bake] {path}: grid {n} at {step.round(3).tolist()} cm')
    return path


def check(model, c, path, n=20000, seed=0):
    """Interpolation error of the baked map vs the exact model at uniform random points:
    {'D': |dD| mm (p68, max), 'E': |dE| V/cm (p68, max)}."""
    import jax.numpy as jnp
    m = read_map(path)
    rng = np.random.RandomState(seed)
    P = model.lo + rng.uniform(size=(n, 3)) * model.L
    loc = jnp.asarray(F_to_local(P, model.L), jnp.float32)
    lo, step = jnp.asarray(m['lo'], jnp.float32), jnp.asarray(m['step'], jnp.float32)
    Dm = np.asarray(interpolate_map_3d(loc, jnp.moveaxis(jnp.asarray(m['D'], jnp.float32), -1, 0), lo, step))
    Em = np.asarray(interpolate_map_3d(loc, jnp.moveaxis(jnp.asarray(m['E'], jnp.float32), -1, 0), lo, step))
    eD = 10 * np.linalg.norm(Dm - model.D(c, P), axis=1)
    eE = np.linalg.norm(Em - model.E(c, P), axis=1)
    return {'D': (float(np.percentile(eD, 68)), float(eD.max())), 'E': (float(np.percentile(eE, 68)), float(eE.max()))}
