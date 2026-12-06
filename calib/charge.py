"""Collected charge of a deposit: the simulator's recombination (tools.recombination.compute_quanta), one formula for the
closure generators, the stage-1 summaries and stage 2's charge model, with the parameters of the detector config.

``collected`` is de x R in MeV (de x the surviving fraction); ``deposit_for_charge`` is its closed-form inverse for
Modified Box (the deposit whose collected charge is Q), so a generator can ask the simulator for a given charge.
"""
import numpy as np
import jax
import jax.numpy as jnp

from tools.config import ModifiedBoxParams, EMBParams, BirksParams, create_sim_params
from tools.recombination import compute_quanta, XI_FN, SURVIVAL_FN

_MODEL = {ModifiedBoxParams: 'modified_box', EMBParams: 'emb', BirksParams: 'birks'}


def recomb_params(cfg, model):
    """The simulator's recombination parameters (tools.config ModifiedBoxParams / EMBParams / BirksParams) of a detector config dict, as
    float32 scalars: tools.config.create_sim_params's own (a parameter missing from the config raises KeyError)."""
    rp = create_sim_params(cfg, model).recomb_params
    return type(rp)(*(np.float32(v) for v in rp))


def model_of(rp):
    return _MODEL[type(rp)]


def collected(de, dx_cm, E_Vcm, rp, phi=None):
    """collected charge (MeV) of deposits de (MeV) over dx_cm at local field magnitude E_Vcm (scalar or per deposit):
    de x R by compute_quanta. EMB needs the track-field angle phi (rad); Modified Box and Birks have none. jnp,
    differentiable."""
    model = model_of(rp)
    if model == 'emb' and phi is None: raise ValueError('collected: EMB needs the track-field angle phi')
    de = jnp.asarray(de, jnp.float32)
    ph = jnp.zeros_like(de) if phi is None else jnp.broadcast_to(jnp.asarray(phi, jnp.float32), de.shape)
    fn = dict(survival_fn=SURVIVAL_FN[model]) if model in SURVIVAL_FN else dict(xi_fn=XI_FN[model])
    Q, _ = compute_quanta(de, jnp.broadcast_to(jnp.asarray(dx_cm, jnp.float32), de.shape), ph,
                          jnp.broadcast_to(jnp.asarray(E_Vcm, jnp.float32), de.shape), rp, **fn)
    return Q * rp.w_value * 1e-6


def collected_slope(de, dx_cm, E_Vcm, rp, phi=None):
    """d collected / d de (per deposit), by autodiff of ``collected``."""
    f = lambda d, x, e: collected(d, x, e, rp, phi)
    de = jnp.asarray(de, jnp.float32)
    return jax.vmap(jax.grad(lambda d, x, e: f(d[None], x, e)[0]))(
        de, jnp.broadcast_to(jnp.asarray(dx_cm, jnp.float32), de.shape), jnp.broadcast_to(jnp.asarray(E_Vcm, jnp.float32), de.shape))


def deposit_for_charge(Q, dx_cm, E_Vcm, rp):
    """the deposit (MeV) over dx_cm whose Modified Box collected charge at field E_Vcm is Q (MeV): collected = k ln(alpha + de/k)
    with k = density E dx / beta, so de = k (exp(Q / k) - alpha). numpy float64."""
    if model_of(rp) != 'modified_box': raise ValueError('deposit_for_charge: the closed-form inverse is Modified Box only')
    k = float(rp.density) * (np.asarray(E_Vcm, float) / 1000.) * np.asarray(dx_cm, float) / float(rp.beta)
    return k * (np.exp(np.asarray(Q, float) / k) - float(rp.alpha))
