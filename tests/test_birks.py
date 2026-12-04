"""
Birks recombination model ('birks').

File under test: tools/recombination.py (SURVIVAL_FN['birks']), with the
BirksParams bundle from tools/config.py and the DetectorSimulator wiring.

- hand-computed survival fractions, light by energy conservation, edge cases
- gradients with respect to A_birks, k_birks and the field vs finite differences
- 'birks' through process_event (wire and pixel) and forward (wire), with every
  Birks gradient through forward vs finite differences
- agreement with larnd-sim-jax's Birks model (marked requires_larndsim)
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from gradient_checks import check_param_gradient, param_gradients
from tools.config import BirksParams
from tools.recombination import SURVIVAL_FN, compute_quanta


A_B, K_B = 0.8, 0.0486            # dimensionless, (kV/cm)(g/cm^2)/MeV
W_ION = 23.6                       # eV
EXC = 0.21


def _params(density=1.38, w=W_ION, field=500.0, A=A_B, k=K_B, dtype=jnp.float32):
    return BirksParams(*(jnp.asarray(v, dtype) for v in (density, w, EXC, field, A, k)))


def _quanta(de, dx, field, params):
    de, dx = jnp.atleast_1d(de), jnp.atleast_1d(dx)
    return compute_quanta(de, dx, jnp.zeros_like(de), field, params,
                          survival_fn=SURVIVAL_FN['birks'])


# ---------------------------------------------------------------------------
# Unit tests on compute_quanta
# ---------------------------------------------------------------------------

class TestBirksQuanta:

    # (dE/dx MeV/cm, E kV/cm, R) with A = 0.8, k = 0.0486, rho = 1.38 g/cm^3,
    # R = A / (1 + k dE/dx / (rho E)) evaluated by hand
    @pytest.mark.parametrize("dedx,field_kVcm,expected_R", [
        (2.1, 0.5, 0.696917),
        (10.0, 1.0, 0.591640),
        (0.5, 0.25, 0.747360),
        (50.0, 0.5, 0.176923),
    ])
    def test_hand_computed_survival(self, dedx, field_kVcm, expected_R):
        dx = 0.3
        q, _ = _quanta(dedx * dx, dx, field_kVcm * 1000.0, _params())
        R = float(q[0]) / (dedx * dx / (W_ION * 1e-6))
        assert R == pytest.approx(expected_R, rel=2e-6)

    def test_low_dedx_limit_is_A(self):
        q, _ = _quanta(1e-6 * 0.3, 0.3, 500.0, _params())
        assert float(q[0]) / (1e-6 * 0.3 / (W_ION * 1e-6)) == pytest.approx(A_B, rel=1e-6)

    def test_light_by_energy_conservation(self):
        de = jnp.array([0.1, 0.63, 3.0, 15.0])
        dx = jnp.full(4, 0.3)
        q, l = _quanta(de, dx, 500.0, _params())
        w_ph = W_ION * 1e-6 / (1.0 + EXC)
        np.testing.assert_allclose(np.asarray(q + l), np.asarray(de) / w_ph, rtol=1e-6)
        # L = N_ex + N_i (1 - R) >= N_ex
        n_i = np.asarray(de) / (W_ION * 1e-6)
        assert np.all(np.asarray(l) >= EXC * n_i * (1 - 1e-6))

    def test_invalid_steps_give_zero(self):
        q, l = _quanta(jnp.array([1.0, -1.0, 0.0]), jnp.array([0.0, 0.3, 0.3]),
                       500.0, _params())
        np.testing.assert_array_equal(np.asarray(q), 0.0)
        np.testing.assert_array_equal(np.asarray(l), 0.0)

    def test_requires_exactly_one_model_function(self):
        with pytest.raises(ValueError):
            compute_quanta(jnp.ones(1), jnp.ones(1), jnp.zeros(1), 500.0, _params())

    def test_gradients_match_finite_difference(self):
        """dQ/dA_birks, dQ/dk_birks, dQ/dE (float64) against central differences."""
        jax.config.update("jax_enable_x64", True)
        try:
            de = jnp.array([0.15, 0.63, 3.0, 15.0], jnp.float64)
            dx = jnp.full(4, 0.3, jnp.float64)
            p0 = _params(dtype=jnp.float64)

            def total_q(p):
                return jnp.sum(_quanta(de, dx, p.field_strength_Vcm, p)[0])

            grads = jax.grad(total_q)(p0)
            for name in ('A_birks', 'k_birks', 'field_strength_Vcm'):
                v = float(getattr(p0, name))
                h = 1e-6 * v
                up = total_q(p0._replace(**{name: jnp.float64(v + h)}))
                dn = total_q(p0._replace(**{name: jnp.float64(v - h)}))
                fd = float(up - dn) / (2 * h)
                ad = float(getattr(grads, name))
                assert ad == pytest.approx(fd, rel=1e-6), name
                assert ad != 0.0
            # sign checks: more A or field -> more charge; more k -> less
            assert float(grads.A_birks) > 0 and float(grads.field_strength_Vcm) > 0
            assert float(grads.k_birks) < 0
        finally:
            jax.config.update("jax_enable_x64", False)


# ---------------------------------------------------------------------------
# Simulator: process_event (wire, pixel) and forward (wire)
# ---------------------------------------------------------------------------

N = 64
PLANES = [(v, p) for v in range(2) for p in range(3)]


def _expected_charges(sim, volumes):
    p = sim.default_sim_params.recomb_params
    out = []
    for v in volumes:
        n = int(v.n_actual)
        q, _ = _quanta(v.de[:n], v.dx[:n] / 10.0, p.field_strength_Vcm, p)   # dx in mm
        out.append(np.asarray(q))
    return out


@pytest.fixture(scope="module")
def wire_birks(compact_detector, synthetic_tracks):
    from tools.simulation import DetectorSimulator
    prod = DetectorSimulator(compact_detector(), total_pad=N, response_chunk_size=N // 2,
                             include_track_hits=False, recombination_model='birks')
    diff = DetectorSimulator(compact_detector(), differentiable=True, n_segments=N,
                             recombination_model='birks')
    deposits = synthetic_tracks(prod.config)
    sig_prod, _, with_charge = prod.process_event(deposits)
    sig_diff = diff.forward(diff.default_sim_params, deposits)
    return prod, deposits, sig_prod, with_charge, sig_diff


class TestBirksSimulator:

    def test_yaml_parameters_reach_simparams(self, wire_birks):
        p = wire_birks[0].default_sim_params.recomb_params
        assert isinstance(p, BirksParams)
        assert float(p.A_birks) == pytest.approx(A_B)
        assert float(p.k_birks) == pytest.approx(K_B)

    def test_process_event_charges(self, wire_birks):
        prod, deposits, _, with_charge, _ = wire_birks
        # No SCE: |E| is the nominal field and the angle does not enter Birks
        for got, exp, v in zip(with_charge.volumes,
                               _expected_charges(prod, deposits.volumes),
                               deposits.volumes):
            n = int(v.n_actual)
            assert n > 0
            np.testing.assert_allclose(np.asarray(got.charge[:n]), exp, rtol=1e-6)
            assert np.all(np.asarray(got.charge[n:]) == 0.0)

    @pytest.mark.parametrize("vol,plane", PLANES)
    def test_forward_matches_production(self, wire_birks, vol, plane):
        _, _, sig_prod, _, sig_diff = wire_birks
        prod = np.asarray(sig_prod[(vol, plane)])
        diff = np.asarray(sig_diff[PLANES.index((vol, plane))])
        assert np.abs(prod).max() > 1.0
        assert np.linalg.norm(prod - diff) / np.linalg.norm(prod) < 1e-5

    def test_yaml_model_key_selects_birks(self, compact_detector):
        from tools.simulation import DetectorSimulator
        det = compact_detector()
        det['simulation']['charge_recombination']['model'] = 'birks'
        sim = DetectorSimulator(det, differentiable=True, n_segments=N)
        assert sim.recomb_model == 'birks'
        assert isinstance(sim.default_sim_params.recomb_params, BirksParams)

    @pytest.mark.slow
    @pytest.mark.requires_kernels
    def test_pixel_process_event(self):
        """Small pixel detector (native pitch, 64 x 64 pixels): Birks charge and signal."""
        from tools.config import create_track_hits_config
        from tools.geometry import generate_detector
        from tools.loader import build_deposit_data
        from tools.simulation import DetectorSimulator
        det = generate_detector('config/cubic_pixel_config.yaml')
        for vol in det['volumes']:
            half = 32 * vol['readout']['pixel_pitch']
            vol['geometry']['ranges'][1] = [-half, half]
            vol['geometry']['ranges'][2] = [-half, half]
            vol['readout']['pixel_shape'] = [64, 64]
        hits = create_track_hits_config(hits_chunk_size=N // 2, maxg=N, max_keys=200_000)
        sims = {m: DetectorSimulator(det, total_pad=N, response_chunk_size=N // 2,
                                     include_track_hits=True, track_config=hits,
                                     recombination_model=m)
                for m in ('birks', 'modified_box')}
        n = 30
        t = np.linspace(0.0, 1.0, n)[:, None]
        pos = (np.array([-1500.0, -60.0, -50.0]) * (1 - t)
               + np.array([1500.0, 70.0, 40.0]) * t).astype(np.float32)
        de = np.linspace(0.3, 3.0, n, dtype=np.float32)
        dx = np.full(n, 3.0, np.float32)     # mm, like the positions
        totals, charges = {}, {}
        for m, sim in sims.items():
            deposits = build_deposit_data(pos, de, dx, sim.config)
            signals, _, with_charge = sim.process_event(deposits)
            totals[m] = sum(float(np.sum(np.asarray(s['values'])))
                            for s in signals.values())
            charges[m] = sum(float(np.sum(np.asarray(v.charge)))
                             for v in with_charge.volumes)
            if m == 'birks':
                for got, exp, v in zip(with_charge.volumes,
                                       _expected_charges(sim, deposits.volumes),
                                       deposits.volumes):
                    k = int(v.n_actual)
                    np.testing.assert_allclose(np.asarray(got.charge[:k]), exp, rtol=1e-6)
        assert totals['birks'] > 0.0
        # Same geometry and response: the signal scales with the recombined charge
        assert totals['birks'] / totals['modified_box'] == pytest.approx(
            charges['birks'] / charges['modified_box'], rel=0.05)


@pytest.fixture(scope="class")
def birks_gradients(compact_detector, synthetic_tracks):
    """Gradients through forward in float64 (as for EMB in test_pipeline_forward)."""
    from tools.simulation import DetectorSimulator
    was_enabled = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        sim = DetectorSimulator(compact_detector(), differentiable=True, n_segments=N,
                                recombination_model='birks')
        yield param_gradients(sim, synthetic_tracks(sim.config))
    finally:
        jax.config.update("jax_enable_x64", was_enabled)


@pytest.mark.slow
class TestBirksForwardGradients:

    @pytest.mark.parametrize("field", [
        'recomb_params.A_birks', 'recomb_params.k_birks',
        'recomb_params.field_strength_Vcm'])
    def test_matches_finite_difference(self, birks_gradients, field):
        check_param_gradient(birks_gradients, field)


# ---------------------------------------------------------------------------
# Cross-check against larnd-sim-jax
# ---------------------------------------------------------------------------

@pytest.mark.requires_larndsim
def test_matches_larndsim_birks():
    """JAXTPC Birks charge == larnd-sim-jax quench(BIRKS) to float32 round-off.

    The reference runs in its plain mode (per-segment dEdx column,
    use_dedx_density False). Matched constants: density 1.38 g/cm^3,
    W = 1e6 / MeVToElectrons eV (4.237e4 e/MeV -> 23.6016 eV), field in V/cm
    here and kV/cm there, k_B in (kV/cm)(g/cm^2)/MeV in both.
    """
    quenching = pytest.importorskip("larndsim.quenching_jax")
    consts = pytest.importorskip("larndsim.consts_jax")
    root = os.path.dirname(consts.__file__)
    ref = consts.load_detector_properties(
        consts.build_params_class([]),
        os.path.join(root, 'detector_properties', 'module0.yaml'),
        os.path.join(root, 'pixel_layouts', 'multi_tile_layout-2.4.16_v4.yaml'))
    assert not ref.use_dedx_density
    fields = ('dx', 'dE', 'dEdx', 'n_electrons')

    dedx = np.logspace(np.log10(0.5), np.log10(50.0), 60).astype(np.float32)
    dx = np.float32(0.3)
    de = dedx * dx
    tracks = np.zeros((len(dedx), len(fields)), np.float32)
    tracks[:, 0], tracks[:, 1], tracks[:, 2] = dx, de, de / dx
    w = 1e6 / float(ref.MeVToElectrons)

    worst = 0.0
    for field_kVcm in (0.25, 0.5, 0.75, 1.0):
        for A, k in ((0.8, 0.0486), (0.75, 0.06)):
            p = ref.replace(recombination_mode=consts.RecombinationMode.BIRKS,
                            eField=field_kVcm, Ab=A, kb=k)
            n_ref = np.asarray(quenching.quench(p, jnp.asarray(tracks), fields))[:, 3]
            q, _ = _quanta(jnp.asarray(de), jnp.full(len(de), dx), field_kVcm * 1000.0,
                           _params(density=float(ref.lArDensity), w=w,
                                   field=field_kVcm * 1000.0, A=A, k=k))
            rel = np.abs(np.asarray(q, np.float64) - n_ref) / n_ref
            worst = max(worst, float(rel.max()))
    assert worst < 2e-6, worst
