"""
LArTPC detector simulation with modular physics pipeline.

Deposits are transformed to volume-local coordinates by the loader:
    x_local = drift_dir * (x_anode - x_global), y/z centered on volume.
All volumes are geometrically identical in local frame — one scan/vmap
body handles any number of volumes.

Execution paths:
    - process_event(deposits, sim_params): Production path with fori_loop
      batching, optional noise/electronics/track_hits/digitization.
    - forward(params, deposits): Differentiable path with remat, gradients
      through SimParams fields (velocity, lifetime, diffusion, recomb).
    - forward_segments_local / response_patch: the same differentiable wire
      forward in factorised form (per-deposit response inputs + kernel patch),
      for Gauss-Newton fitting.

SimParams is a JIT argument — changing physics values does NOT trigger
recompilation. Volume iteration uses lax.scan (default) or vmap.
"""

import os
import warnings

import numpy as np
import jax
import jax.numpy as jnp

# Config types and factories
from tools.config import (
    DepositData, VolumeDeposits, PatchMeta,
    create_sim_params, create_sim_config,
    create_deposit_data, pad_deposit_data,
)

# Data construction
from tools.loader import build_deposit_data, load_event
from tools.errors import CapacityOverflow

# Response kernels (loaded at __init__, used by shared factory)
from tools.kernels import (
    load_response_kernels, apply_diffusion_response, generate_dkernel_table,
    load_pixel_response_kernel, pixel_response_units, apply_pixel_diffusion_response,
)

# Track labeling factory + post-processing
from tools.track_hits import create_track_hits_fn_for_volume, compute_qs_fractions

# Recombination
from tools.recombination import RECOMB_MODELS

# Post-processing factories
from tools.noise import create_noise_fn_for_volume
from tools.electronics import create_electronics_fn_for_volume, create_digitize_fn_for_volume


# =============================================================================
# VOLUME ITERATION STRATEGIES
# =============================================================================

def scan_over(fn, xs):
    """Iterate fn over leading-axis arrays using lax.scan (sequential)."""
    def body(carry, inputs):
        return carry, fn(*inputs)
    _, outputs = jax.lax.scan(body, None, xs)
    return outputs

def vmap_over(fn, xs):
    """Iterate fn over leading-axis arrays using vmap (parallel)."""
    return jax.vmap(lambda *args: fn(*args))(*xs)


# =============================================================================
# DETECTOR SIMULATOR CLASS
# =============================================================================

def _window_bits(ticks_us, readout_window_us):
    """uint8 per deposit: bit p set when plane p's readout tick is in the window."""
    bits = jnp.zeros(ticks_us[0].shape, dtype=jnp.uint8)
    for p, t in enumerate(ticks_us):
        inside = (t >= 0.0) & (t < readout_window_us)
        bits = bits | (inside.astype(jnp.uint8) << p)
    return bits


class DetectorSimulator:
    """
    LArTPC detector simulation with fixed-size padding.

    All volumes share identical structural geometry (validated at init).
    Deposits arrive in local coordinates (anode at x=0, yz centered).
    Volume iteration via lax.scan (default) or vmap.

    ``segment_mask_margin_cm`` (>= 0; forward_segments / forward_segments_local only; > 0 needs a
    single-volume detector): keep deposits up to this far outside the volume's x range; a
    deposit past the anode is rendered at the anode (x_local clamped to 0).
    """

    def __init__(
        self,
        detector_config,
        response_path=None,
        track_config=None,
        total_pad=200_000,
        response_chunk_size=50_000,
        use_bucketed=False,
        max_active_buckets=1000,
        include_intrinsic_noise=False,
        include_coherent_noise=False,
        include_electronics=False,
        include_noise=None,  # deprecated alias for include_intrinsic_noise
        include_track_hits=True,
        electronics_chunk_size=None,
        electronics_threshold=0.0,
        recombination_model=None,
        include_electric_dist=False,
        electric_dist_path=None,
        include_digitize=False,
        digitization_config=None,
        differentiable=False,
        n_segments=None,
        iterate_mode='scan',
        group_size=5,
        gap_threshold_mm=5.0,
        segment_mask_margin_cm=0.0,
    ):
        print("--- Creating DetectorSimulator ---")

        if include_noise is not None:
            import warnings
            warnings.warn("include_noise is deprecated; use include_intrinsic_noise",
                          DeprecationWarning, stacklevel=2)
            include_intrinsic_noise = include_noise

        # Detect readout type early (needed for pixel-specific defaults)
        _readout = detector_config['volumes'][0].get('readout', {}).get('type', 'wire')

        # Differentiable mode: force compatible flags
        if n_segments is not None and not differentiable:
            print("   WARNING: n_segments ignored without differentiable=True")
        self.n_segments = n_segments if differentiable else None
        if differentiable:
            if _readout == 'pixel':
                raise ValueError(
                    "differentiable=True is not supported for pixel readout")
            if n_segments is None:
                raise ValueError("differentiable=True requires n_segments to be set")
            if total_pad != 200_000:
                print(f"   NOTE: differentiable=True overrides total_pad={total_pad:,} → {n_segments:,}")
            total_pad = n_segments
            response_chunk_size = n_segments
            use_bucketed = False
            include_intrinsic_noise = False
            include_electronics = False
            include_track_hits = False
            include_digitize = False

        # Pixel readout: single response pass produces both signal and
        # per-group truth.  Force required settings.
        if _readout == 'pixel':
            include_track_hits = True
            if track_config is None:
                from tools.config import create_track_hits_config as _create_thc
                track_config = _create_thc(hits_chunk_size=5000)

        # Coherent noise is a wire-group model (tools/coherent_noise.py); there
        # is no pixel coherent model, and it needs dense output. Fail fast at
        # construction (covers notebook callers too) instead of silently skipping
        # on pixel or crashing per-event under bucketed.
        if include_coherent_noise:
            if _readout != 'wire':
                raise ValueError(
                    f"include_coherent_noise=True is only supported for wire "
                    f"readout (detector readout is '{_readout}'). Coherent noise "
                    f"is a per-wire-group model; there is no pixel coherent model.")
            if use_bucketed:
                raise ValueError(
                    "include_coherent_noise=True is not supported with "
                    "use_bucketed=True. Use dense output for coherent noise.")

        # Validate chunk alignment
        if total_pad % response_chunk_size != 0:
            raise ValueError(
                f"total_pad ({total_pad:,}) must be divisible by "
                f"response_chunk_size ({response_chunk_size:,}).")

        # Resolve recombination model name
        self.recomb_model = (recombination_model
                             or detector_config['simulation']['charge_recombination']['model'])
        if self.recomb_model not in RECOMB_MODELS:
            raise ValueError(
                f"Unknown recombination model: '{self.recomb_model}'. "
                f"Must be one of: {RECOMB_MODELS}")

        print("   Extracting parameters...")

        # Build SimConfig
        self._include_coherent_noise = include_coherent_noise
        self._coherent_noise_config = detector_config.get('simulation', {}).get(
            'coherent_noise', {})

        self._sim_config = create_sim_config(
            detector_config,
            total_pad=total_pad,
            response_chunk_size=response_chunk_size,
            use_bucketed=use_bucketed,
            max_active_buckets=max_active_buckets,
            include_intrinsic_noise=include_intrinsic_noise,
            include_coherent_noise=include_coherent_noise,
            include_electronics=include_electronics,
            include_track_hits=include_track_hits,
            include_digitize=include_digitize,
            track_config=track_config,
        )
        cfg = self._sim_config

        # Validate chunk alignment
        if include_track_hits and cfg.track_hits is not None:
            if total_pad % cfg.track_hits.hits_chunk_size != 0:
                raise ValueError(
                    f"total_pad ({total_pad:,}) must be divisible by "
                    f"hits_chunk_size ({cfg.track_hits.hits_chunk_size:,}).")

        # Default SimParams (tunable physics — JIT argument)
        self._default_sim_params = create_sim_params(
            detector_config,
            recombination_model=self.recomb_model,
        )

        #: {name: path} of every data file the simulator loaded (response
        #: kernels, SCE map, noise spectrum), for provenance
        self.input_files = {}
        #: pixel readout: attributes naming the pixel value unit (else None)
        self.pixel_units = None
        if cfg.include_intrinsic_noise:
            self.input_files['noise_spectrum'] = cfg.noise_spectrum_path

        # Load SCE maps (local frame, distinct maps kept once) into the default
        # SimParams.sce_models: a dynamic JIT argument, so maps of the same shapes
        # can be swapped per call without recompiling. None = SCE off.
        sce_maps = self._load_sce(include_electric_dist, electric_dist_path)
        self._include_sce = sce_maps is not None
        self._default_sim_params = self._default_sim_params._replace(sce_models=sce_maps)

        self.segment_mask_margin_cm = float(segment_mask_margin_cm)
        if not self.segment_mask_margin_cm >= 0:
            raise ValueError(f"segment_mask_margin_cm must be >= 0, got {segment_mask_margin_cm}")
        if self.segment_mask_margin_cm > 0 and cfg.n_volumes > 1:
            raise ValueError(
                f"segment_mask_margin_cm > 0 needs a single-volume detector (got {cfg.n_volumes} "
                f"volumes): a widened mask would put deposits near a shared boundary in two volumes")

        # Volume iteration mode
        self._iterate = scan_over if iterate_mode == 'scan' else vmap_over
        self._volume_mode = iterate_mode

        # Readout type (all volumes must match)
        vol_geom = cfg.volumes[0]
        self._readout_type = vol_geom.readout_type
        for v in cfg.volumes[1:]:
            if v.readout_type != self._readout_type:
                raise ValueError(
                    f"Mixed readout types not supported: volume 0 is "
                    f"'{self._readout_type}', volume {v.volume_id} is '{v.readout_type}'")

        # Load response kernels (once, shared across all volumes)
        print("   Loading response kernels...")
        from tools.geometry import calculate_max_diffusion_sigmas
        d = vol_geom.diffusion
        global_max_drift = max(v.max_drift_cm for v in cfg.volumes)
        self._global_max_drift = global_max_drift

        if self._readout_type == 'pixel':
            pixel_response_path = os.path.join(
                os.path.dirname(__file__), '..', 'config', 'pixel_response.npz')
            if response_path is not None:
                candidate = os.path.join(response_path, 'pixel_response.npz')
                if os.path.exists(candidate):
                    pixel_response_path = candidate
            self.input_files['pixel_response'] = pixel_response_path
            #: attributes naming the pixel value unit, from the response file
            self.pixel_units = pixel_response_units(pixel_response_path,
                                                    cfg.time_step_us)
            self.response_kernels = load_pixel_response_kernel(
                pixel_response_path,
                num_s=d.num_s,
                time_spacing=cfg.time_step_us,
                pixel_pitch_cm=vol_geom.pixel_pitch_cm,
                max_sigma_trans_unitless=d.max_sigma_trans_unitless,
                max_sigma_long_unitless=d.max_sigma_long_unitless,
                pixel_bin_cm=vol_geom.pixel_response_bin_cm,
            )
        else:
            # Transverse sigma is in wire pitches, so it depends on the plane.
            global_sigma_trans = {}
            for plane_type, spacing in zip(cfg.plane_names[0], vol_geom.wire_spacings_cm):
                _, _, global_sigma_trans[plane_type], global_sigma_long = \
                    calculate_max_diffusion_sigmas(
                        global_max_drift, d.velocity_cm_us, d.trans_cm2_us,
                        d.long_cm2_us, spacing, cfg.time_step_us)
            kernel_dir = response_path or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'responses')
            for plane_type in dict.fromkeys(cfg.plane_names[0]):
                self.input_files[f'response_{plane_type}'] = os.path.join(
                    kernel_dir, f'{plane_type}_plane_kernel.npz')
            self.response_kernels = load_response_kernels(
                response_path=response_path,
                num_s=d.num_s,
                time_spacing=cfg.time_step_us,
                max_sigma_trans_unitless=global_sigma_trans,
                max_sigma_long_unitless=global_sigma_long,
            )

        # Analytic box-dim sizing for the group-as-bucket track-hits path.
        # Box dims are a function of the GROUP DEFINITION (group_size,
        # gap_threshold) + readout geometry + response-kernel window — not the
        # data — so compute them here (after the kernel load that provides the
        # pixel kernel window) and freeze them into cfg.track_hits. Explicit
        # dims passed by the caller (tests / SCE margin) are left untouched.
        if include_track_hits and cfg.track_hits is not None and cfg.track_hits.box_enabled:
            from tools.track_hits import check_box_capacity, compute_box_dims
            tc = cfg.track_hits
            box_kw = compute_box_dims(
                cfg.volumes, cfg.time_step_us, self._readout_type,
                group_size, gap_threshold_mm,
                pixel_kernel=(self.response_kernels
                              if self._readout_type == 'pixel' else None))
            updates = {k: v for k, v in box_kw.items() if getattr(tc, k) is None}
            if updates:
                cfg = cfg._replace(track_hits=tc._replace(**updates))
                self._sim_config = cfg
                print(f"   Box dims (analytic): {updates}")
            check_box_capacity(cfg.track_hits, self._readout_type)

        # Build shared factories
        sce_factory, _build_response_fn, _build_response_fn_diff, _recomb_fn = \
            self._setup_shared_factories()

        # Build post-processing factories (once, shared)
        self.electronics_chunk_size = None
        self._electronics_fft_size = None

        e_fn, e_meta = create_electronics_fn_for_volume(
            cfg, vol_geom, self.response_kernels if self._readout_type == 'wire' else None,
            electronics_chunk_size=electronics_chunk_size,
            electronics_threshold=electronics_threshold)
        if e_meta.get('e_chunk'):
            self.electronics_chunk_size = e_meta['e_chunk']
            self._electronics_fft_size = e_meta.get('e_fft')

        noise_fn = create_noise_fn_for_volume(
            cfg, vol_geom,
            self.response_kernels if self._readout_type == 'wire' else None,
            e_chunk=self.electronics_chunk_size)

        d_fn, dig_cfg = create_digitize_fn_for_volume(cfg, vol_geom, digitization_config)
        if dig_cfg:
            self.digitization_config = dig_cfg

        th_fn, th_zero, th_decode = create_track_hits_fn_for_volume(
            cfg, vol_geom,
            pixel_kernel=self.response_kernels if self._readout_type == 'pixel' else None)

        # Populate spatial decode fns for finalize_track_hits
        self._spatial_decode_fns = {}
        n_readouts = vol_geom.n_planes if self._readout_type == 'wire' else 1
        for vi in range(cfg.n_volumes):
            for pi in range(n_readouts):
                self._spatial_decode_fns[(vi, pi)] = th_decode

        # Build JIT-compiled calculators
        self._build_jit(
            _recomb_fn, sce_factory, _build_response_fn, _build_response_fn_diff,
            e_fn, noise_fn, d_fn, th_fn,
        )

        self._print_summary()

    def _load_sce(self, include_electric_dist, electric_dist_path):
        """Load per-volume SCE maps (one per detector volume, local frame) as a stacked
        ``SCEMaps``, or None when SCE is off."""
        if not include_electric_dist:
            return None
        from tools.efield_distortions import load_sce_maps_local, stack_sce_maps
        if electric_dist_path is None:
            electric_dist_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), 'config', 'sce_jaxtpc.h5')
        if not os.path.exists(electric_dist_path):
            raise FileNotFoundError(
                f"SCE map {electric_dist_path} not found. JAXTPC ships no default SCE map: "
                f"pass electric_dist_path (one volume_<i> group per detector volume, see tools/utils.save_sce_data).")
        print(f"   Loading SCE maps from {electric_dist_path}...")
        self.input_files['sce'] = electric_dist_path
        local_maps = load_sce_maps_local(electric_dist_path, self._sim_config.volumes)
        v_cfg = float(self._default_sim_params.velocity_cm_us)
        missing = [i for i, m in enumerate(local_maps) if m['drift_velocity_cm_us'] is None]
        if missing:                        # map without its velocity: assume the configured one
            print(f"   SCE map volumes {missing} have no drift_velocity_cm_us: assuming their delta t "
                  f"was computed at {v_cfg:g} cm/us")
        maps = stack_sce_maps(local_maps, v_cfg)
        print(f"   SCE: {maps.maps.shape[0]} distinct map(s) of grid {tuple(maps.maps.shape[1:4])} "
              f"for {len(local_maps)} volume(s)")
        return maps

    def _check_sce_params(self, sim_params):
        """Refuse to run a simulator built with SCE maps without them.

        sim_params.sce_models None (e.g. SimParams from create_sim_params) would
        silently drop space-charge effects; start from simulator.default_sim_params,
        which carries the maps. Running without SCE needs a simulator built without it."""
        if self._include_sce and sim_params.sce_models is None:
            raise ValueError(
                'SimParams.sce_models is None, but this simulator was built with SCE maps: '
                'use simulator.default_sim_params._replace(...) to keep them (or build a '
                'simulator with include_electric_dist=False to run without SCE).')

    def _print_summary(self):
        """Print configuration summary after initialization."""
        cfg = self._sim_config
        if self._include_sce:
            print("   Space charge effects: ENABLED")
        else:
            print("   Space charge effects: DISABLED")
        print(f"   Recombination model: {self.recomb_model}")
        d0 = cfg.volumes[0].diffusion
        print(f"   Config: total_pad={cfg.total_pad:,}, response_chunk={cfg.response_chunk_size:,}, "
              f"num_s={d0.num_s if d0 else 'N/A'}, "
              f"K_wire={d0.K_wire if d0 else 'N/A'}, "
              f"K_time={d0.K_time if d0 else 'N/A'}")
        if cfg.use_bucketed:
            print(f"   Using BUCKETED accumulation (max_buckets={cfg.max_active_buckets})")
        if cfg.include_intrinsic_noise:
            print("   Noise integration: ENABLED")
        if cfg.include_electronics:
            print(f"   Electronics response: ENABLED (FFT={self._electronics_fft_size}, "
                  f"chunk={self.electronics_chunk_size}, output={cfg.output_format})")
        if cfg.include_digitize and hasattr(self, 'digitization_config') and self.digitization_config:
            dig_cfg = self.digitization_config
            print(f"   Digitization: ENABLED ({dig_cfg.n_bits}-bit)")
        print(f"   Track labeling: {'ENABLED' if cfg.include_track_hits else 'DISABLED'}")
        print(f"   Readout: {self._readout_type}")
        print(f"   Volumes: {cfg.n_volumes} (iterate={self._volume_mode})")
        print("--- DetectorSimulator Ready ---")

    def _setup_shared_factories(self):
        """Build SCE, response, and recombination factories (shared across volumes)."""
        from tools.recombination import compute_quanta, XI_FN, SURVIVAL_FN

        cfg = self._sim_config
        _nominal_field = float(self._default_sim_params.recomb_params.field_strength_Vcm)

        # ── SCE factory (local frame) ──
        # sce_factory(sce_models, vol_sce) builds one volume's SCE closure from
        # the distinct maps (sim_params.sce_models.maps, loop-invariant) and that volume's
        # slice of the stacked SCEMaps (sliced by the volume scan/vmap), or the
        # nominal (no-distortion) closure when vol_sce is None (SCE off).
        from tools.efield_distortions import make_sce_fn

        def sce_factory(sce_models, vol_sce):
            return make_sce_fn(None if sce_models is None else sce_models.maps,
                               vol_sce, _nominal_field)

        # ── Response factories ──
        kernels = self.response_kernels
        _global_max_drift = self._global_max_drift

        if self._readout_type == 'pixel':
            pk = kernels  # PixelResponseKernel
            def _build_response_fn(sim_params):
                dkernel = pk.DKernel
                def response_fn(positions_cm, drift_distance_cm,
                                py_offsets, pz_offsets, time_offsets):
                    s_values = jnp.clip(jnp.sqrt(drift_distance_cm / _global_max_drift), 0.0, 1.0)
                    return apply_pixel_diffusion_response(
                        dkernel, s_values, py_offsets, pz_offsets, time_offsets,
                        pk.pixel_spacing, pk.kernel_py, pk.kernel_pz, pk.rebin_factor)
                return response_fn
            def _build_response_fn_diff(sim_params, plane_type):
                # Unreachable: __init__ rejects differentiable=True for pixel readout.
                raise NotImplementedError(
                    "differentiable=True is not supported for pixel readout")
        else:
            def _build_response_fn(sim_params, plane_type):
                kernel = kernels[plane_type]
                dkernel = kernel.DKernel
                def response_fn(positions_cm, drift_distance_cm, wire_offsets, time_offsets):
                    s_values = jnp.clip(jnp.sqrt(drift_distance_cm / _global_max_drift), 0.0, 1.0)
                    return apply_diffusion_response(
                        dkernel, s_values, wire_offsets, time_offsets,
                        kernel.wire_spacing, kernel.num_wires)
                return response_fn

            # Pre-compute static Gaussian kernel sizes from default params
            # (must be concrete ints for JIT, not traced values)
            from tools.kernels import _N_SIGMAS_BLUR
            _diff_ks_static = {}
            _sp0 = self._default_sim_params
            _mdt = _global_max_drift / float(_sp0.velocity_cm_us)
            _st_cm = float(np.sqrt(2.0 * float(_sp0.diffusion_trans_cm2_us) * _mdt))
            _sl_us = float(np.sqrt(2.0 * float(_sp0.diffusion_long_cm2_us)
                                   / float(_sp0.velocity_cm_us)**2 * _mdt))
            for _pt in kernels:
                _k = kernels[_pt]
                _pidx = list(cfg.plane_names[0]).index(_pt)
                _dws = cfg.volumes[0].wire_spacings_cm[_pidx]
                _sw_bins = (_st_cm / _dws) / _k.kernel_dx
                _sl_bins = _sl_us / _k.kernel_dy
                _diff_ks_static[_pt] = (
                    int(2 * ((_sw_bins * 2 * _N_SIGMAS_BLUR) // 2) + 1),
                    int(2 * ((_sl_bins * 2 * _N_SIGMAS_BLUR) // 2) + 1),
                )

            def _build_response_fn_diff(sim_params, plane_type):
                """Diff response — recomputes DKernel from SimParams diffusion.
                Gaussian kernel sizes are static (pre-computed from default params)."""
                kernel = kernels[plane_type]
                max_drift_time = _global_max_drift / sim_params.velocity_cm_us
                sigma_trans_max_cm = jnp.sqrt(
                    2.0 * sim_params.diffusion_trans_cm2_us * max_drift_time)
                sigma_long_max_us = jnp.sqrt(
                    2.0 * (sim_params.diffusion_long_cm2_us
                           / sim_params.velocity_cm_us**2) * max_drift_time)
                pidx = list(cfg.plane_names[0]).index(plane_type)
                det_wire_spacing_cm = cfg.volumes[0].wire_spacings_cm[pidx]
                sigma_trans_max_wp = sigma_trans_max_cm / det_wire_spacing_cm
                ks_w, ks_t = _diff_ks_static[plane_type]
                dkernel = generate_dkernel_table(
                    sigma_trans_max_wp, sigma_long_max_us,
                    kernel.base_kernel, kernel.kernel_dx, kernel.kernel_dy,
                    kernel.s_levels, ks_w=ks_w, ks_t=ks_t)
                def response_fn(positions_cm, drift_distance_cm, wire_offsets, time_offsets):
                    s_values = jnp.clip(jnp.sqrt(jnp.maximum(drift_distance_cm, 1e-6) / _global_max_drift), 0.0, 1.0)
                    return apply_diffusion_response(
                        dkernel, s_values, wire_offsets, time_offsets,
                        kernel.wire_spacing, kernel.num_wires)
                return response_fn

        # ── Recombination ──
        if self.recomb_model == 'passthrough':
            # Reconstruction mode: the input channel carries Q (electrons)
            # directly — no recombination, no Q(dE), no inverse. The signal is
            # exactly linear in this Q. (See Q-degeneracy: reconstruct Q, not dE.)
            def _recomb_fn(de, dx, phi_drift, e_field_Vcm, params):
                return jnp.maximum(de, 0.0), jnp.zeros_like(de)
        elif self.recomb_model in SURVIVAL_FN:
            _survival_fn = SURVIVAL_FN[self.recomb_model]
            def _recomb_fn(de, dx, phi_drift, e_field_Vcm, params):
                return compute_quanta(de, dx, phi_drift, e_field_Vcm, params,
                                      survival_fn=_survival_fn)
        else:
            _xi_fn = XI_FN[self.recomb_model]
            def _recomb_fn(de, dx, phi_drift, e_field_Vcm, params):
                return compute_quanta(de, dx, phi_drift, e_field_Vcm, params, _xi_fn)

        return sce_factory, _build_response_fn, _build_response_fn_diff, _recomb_fn

    def _build_jit(self, _recomb_fn, sce_factory, _build_response_fn,
                   _build_response_fn_diff,
                   electronics_fn, noise_fn, digitize_fn, track_hits_fn):
        """Build all JIT-compiled calculators using scan/vmap."""
        from tools.physics import (
            compute_volume_physics, compute_plane_physics, prepare_plane_deposits,
            compute_plane_signal, compute_plane_signal_bucketed,
            compute_bucket_maps,
            compute_pixel_physics,
        )

        cfg = self._sim_config
        vol_geom = cfg.volumes[0]
        kernels = self.response_kernels
        total_pad = cfg.total_pad
        n_volumes = cfg.n_volumes
        iterate = self._iterate
        include_track_hits = cfg.include_track_hits

        # ── Build process_one_volume body ──
        if self._readout_type == 'pixel':
            pk = kernels  # PixelResponseKernel

            def process_one_volume(vol_deps, vol_key, vol_sce, sim_params):
                sce_fn = sce_factory(sim_params.sce_models, vol_sce)
                vol_int = compute_volume_physics(
                    vol_deps, sim_params, vol_geom, sce_fn, _recomb_fn)

                readout_window_us = cfg.num_time_steps * cfg.time_step_us
                pixel_response_fn = _build_response_fn(sim_params)

                pixel_int = compute_pixel_physics(
                    vol_int, sim_params, vol_geom,
                    cfg.pre_window_us, readout_window_us,
                    vol_geom.pixel_pitch_cm,
                    jnp.array(vol_geom.pixel_origins_cm),
                    vol_geom.pixel_shape[0], vol_geom.pixel_shape[1])

                # Single response pass: the track hits merge produces per-group
                # charges and a group-collapsed signal in one computation.
                vol_qs = compute_qs_fractions(
                    vol_int.charges, vol_deps.group_ids, total_pad)
                hits, signal = track_hits_fn(
                    pixel_int, vol_deps, vol_geom, 0, vol_deps.n_actual,
                    pixel_response_fn)
                stacked_hits = tuple(h[None] for h in hits)
                stacked_signal = tuple(s[None] for s in signal)
                in_window = _window_bits([pixel_int.tick_us], readout_window_us)

                return (stacked_signal, stacked_hits, vol_qs, vol_int.charges,
                        vol_int.photons, in_window, vol_int.drift_shift_cm)

        else:
            # Wire readout
            n_planes = vol_geom.n_planes
            _PLANE_LABELS = tuple(cfg.plane_names[0])

            def process_one_volume(vol_deps, vol_key, vol_sce, sim_params):
                sce_fn = sce_factory(sim_params.sce_models, vol_sce)
                vol_int = compute_volume_physics(
                    vol_deps, sim_params, vol_geom, sce_fn, _recomb_fn)

                readout_window_us = cfg.num_time_steps * cfg.time_step_us
                plane_keys = jax.random.split(vol_key, n_planes)

                plane_signals = []
                plane_intermediates = []
                plane_ticks = []
                for plane_idx in range(n_planes):
                    plane_type = _PLANE_LABELS[plane_idx]
                    plane_int = compute_plane_physics(
                        vol_int, sim_params, vol_geom, plane_idx,
                        cfg.pre_window_us, readout_window_us)

                    plane_ticks.append(plane_int.tick_us)
                    if include_track_hits:
                        plane_intermediates.append(plane_int)

                    response_fn = _build_response_fn(sim_params, plane_type)
                    plane_kernel = kernels[plane_type]

                    if cfg.use_bucketed:
                        ptc, num_active, ctk, B1, B2 = compute_bucket_maps(
                            plane_int, vol_geom, plane_idx, cfg, plane_kernel)
                        response_buckets = compute_plane_signal_bucketed(
                            plane_int, response_fn, vol_deps.n_actual,
                            cfg.response_chunk_size,
                            ptc, cfg.max_active_buckets, B1, B2,
                            cfg, vol_geom, plane_idx, plane_kernel)
                        response_signal = (response_buckets, num_active, ctk, B1, B2)
                    else:
                        response_signal = compute_plane_signal(
                            plane_int, response_fn, vol_deps.n_actual,
                            cfg.response_chunk_size,
                            cfg, vol_geom, plane_idx, plane_kernel)

                    response_signal = electronics_fn(
                        response_signal, plane_idx,
                        vol_geom.num_wires[plane_idx], cfg.num_time_steps)
                    response_signal = noise_fn(
                        plane_keys[plane_idx], response_signal, plane_idx,
                        vol_geom.num_wires[plane_idx], cfg.num_time_steps)
                    response_signal = digitize_fn(response_signal, plane_idx)
                    plane_signals.append(response_signal)

                # Stack plane signals
                if cfg.use_bucketed:
                    stacked_signal = (
                        jnp.stack([s[0] for s in plane_signals]),
                        jnp.stack([s[1] for s in plane_signals]),
                        jnp.stack([s[2] for s in plane_signals]))
                else:
                    # Pad to max wires so planes can be stacked
                    max_w = max(vol_geom.num_wires)
                    padded = [jnp.pad(s, ((0, max_w - s.shape[0]), (0, 0)))
                              for s in plane_signals]
                    stacked_signal = (jnp.stack(padded),)

                # Track hits
                if include_track_hits:
                    vol_qs = compute_qs_fractions(
                        vol_int.charges, vol_deps.group_ids, total_pad)
                    hits_list = []
                    for plane_idx in range(n_planes):
                        hits = track_hits_fn(
                            plane_intermediates[plane_idx], vol_deps, vol_geom,
                            plane_idx, vol_deps.n_actual)
                        hits_list.append(hits)
                    stacked_hits = tuple(
                        jnp.stack([h[i] for h in hits_list])
                        for i in range(len(hits_list[0])))
                else:
                    vol_qs = jnp.zeros(total_pad, dtype=jnp.float32)
                    stacked_hits = ()
                in_window = _window_bits(plane_ticks, readout_window_us)

                return (stacked_signal, stacked_hits, vol_qs, vol_int.charges,
                        vol_int.photons, in_window, vol_int.drift_shift_cm)

        # ── Production JIT ──
        def _sce_volumes(sim_params):
            # Per-volume SCE record (scanned); the maps themselves stay a
            # loop-invariant operand inside sim_params.
            return None if sim_params.sce_models is None else sim_params.sce_models.volumes

        @jax.jit
        def _calculator_jit(sim_params, stacked_deps, noise_key):
            vol_keys = jax.random.split(noise_key, n_volumes)
            fn = lambda deps, key, sce: process_one_volume(deps, key, sce, sim_params)
            return iterate(fn, (stacked_deps, vol_keys, _sce_volumes(sim_params)))

        self._calculator_jit = _calculator_jit

        # ── Light-only JIT ──
        def light_one_volume(vol_deps, vol_sce, sim_params):
            sce_fn = sce_factory(sim_params.sce_models, vol_sce)
            vol_int = compute_volume_physics(
                vol_deps, sim_params, vol_geom, sce_fn, _recomb_fn)
            return (vol_int.charges, vol_int.photons, vol_int.positions_cm,
                    vol_int.interaction_ids, vol_int.root_track_ids)

        @jax.jit
        def _light_calculator_jit(sim_params, stacked_deps):
            fn = lambda deps, sce: light_one_volume(deps, sce, sim_params)
            return iterate(fn, (stacked_deps, _sce_volumes(sim_params)))

        self._light_calculator_jit = _light_calculator_jit

        # ── Differentiable path ──
        if self.n_segments is not None and self._readout_type == 'wire':
            n_segments = self.n_segments

            def diff_one_volume(vol_deps, vol_sce, sim_params):
                sce_fn = sce_factory(sim_params.sce_models, vol_sce)
                vol_int = compute_volume_physics(
                    vol_deps, sim_params, vol_geom, sce_fn, _recomb_fn)

                readout_window_us = cfg.num_time_steps * cfg.time_step_us
                plane_signals = []
                for plane_idx in range(vol_geom.n_planes):
                    plane_type = _PLANE_LABELS[plane_idx]
                    plane_int = compute_plane_physics(
                        vol_int, sim_params, vol_geom, plane_idx,
                        cfg.pre_window_us, readout_window_us)
                    response_fn = _build_response_fn_diff(sim_params, plane_type)
                    plane_kernel = kernels[plane_type]

                    @jax.remat
                    def _plane_response(pi):
                        return compute_plane_signal(
                            pi, response_fn, n_segments,
                            cfg.response_chunk_size,
                            cfg, vol_geom, plane_idx, plane_kernel)

                    signal = _plane_response(plane_int)
                    plane_signals.append(signal)
                return tuple(plane_signals)

            @jax.remat
            def _forward_diff(params, stacked_deps):
                fn = lambda deps, sce: diff_one_volume(deps, sce, params)
                return iterate(fn, (stacked_deps, _sce_volumes(params)))

            self._forward_diff = _forward_diff

            # Factorised forward (forward_segments_local): _forward_diff's per-deposit response
            # inputs, before the response and the accumulation.
            def local_one_volume(vol_deps, vol_sce, sim_params):
                sce_fn = sce_factory(sim_params.sce_models, vol_sce)
                vol_int = compute_volume_physics(
                    vol_deps, sim_params, vol_geom, sce_fn, _recomb_fn)
                readout_window_us = cfg.num_time_steps * cfg.time_step_us
                out = []
                for plane_idx in range(vol_geom.n_planes):
                    pi = compute_plane_physics(
                        vol_int, sim_params, vol_geom, plane_idx,
                        cfg.pre_window_us, readout_window_us)
                    w_i, w_off, t_i, t_off, inten = prepare_plane_deposits(
                        pi.charges, pi.tick_us, pi.closest_wire_idx, pi.closest_wire_dist,
                        pi.attenuation, cfg, vol_geom, plane_idx)
                    out.append((w_i, t_i, pi.drift_distance_cm, w_off, t_off, inten))
                return tuple(out)

            def _forward_local(params, stacked_deps):
                fn = lambda deps, sce: local_one_volume(deps, sce, params)
                return iterate(fn, (stacked_deps, _sce_volumes(params)))

            self._forward_local = _forward_local
            self._build_response_fn_diff = _build_response_fn_diff
            self._patch_meta = tuple(
                PatchMeta(kernels[_PLANE_LABELS[p]].num_wires, kernels[_PLANE_LABELS[p]].kernel_height,
                          kernels[_PLANE_LABELS[p]].wire_zero_bin, kernels[_PLANE_LABELS[p]].time_zero_bin,
                          int(vol_geom.num_wires[p]), int(cfg.num_time_steps))
                for _ in range(n_volumes) for p in range(vol_geom.n_planes))

    # =====================================================================
    # PUBLIC API
    # =====================================================================

    def __call__(self, deposits: DepositData, key=None):
        return self.process_event(deposits, key=key)

    def process_event(self, deposits: DepositData, sim_params=None, key=None):
        """Run production simulation.

        Parameters
        ----------
        deposits : DepositData
            Pre-split, padded, grouped deposits from build_deposit_data or load_event.
            Positions must be in local coordinates.
        sim_params : SimParams, optional
        key : jax PRNGKey, optional

        Returns
        -------
        response_signals : dict
            Keyed by (vol_idx, plane_idx).
        track_hits : dict
            Keyed by (vol_idx, plane_idx). Contains raw merge state.
        deposits : DepositData
            Input deposits with charge, photons, qs_fractions and in_window
            filled.
        """
        if sim_params is None:
            sim_params = self._default_sim_params

        noise_key = key if key is not None else jax.random.PRNGKey(0)
        cfg = self._sim_config
        n_volumes = cfg.n_volumes
        n_readouts = cfg.volumes[0].n_planes if self._readout_type == 'wire' else 1

        # Stack and run
        stacked_deps = jax.tree.map(lambda *xs: jnp.stack(xs), *deposits.volumes)
        self._check_sce_params(sim_params)
        raw_out = self._calculator_jit(sim_params, stacked_deps, noise_key)
        (stacked_signal, stacked_hits, all_qs, all_charges, all_photons, all_in_window,
         all_shift) = raw_out

        # Unstack signals
        response_signals = {}
        if self._readout_type == 'pixel':
            import numpy as np_host
            out_sig_sk, out_sig_tk, out_sig_ch, out_sig_count = stacked_signal
            num_pz = cfg.volumes[0].pixel_shape[1]
            for v in range(n_volumes):
                count = int(out_sig_count[v, 0])
                if count == 0:
                    response_signals[(v, 0)] = {
                        'pixel_y': np_host.array([], dtype=np_host.int32),
                        'pixel_z': np_host.array([], dtype=np_host.int32),
                        'time': np_host.array([], dtype=np_host.int32),
                        'values': np_host.array([], dtype=np_host.float32),
                    }
                    continue
                sks = np_host.asarray(out_sig_sk[v, 0, :count])
                tks = np_host.asarray(out_sig_tk[v, 0, :count])
                chs = np_host.asarray(out_sig_ch[v, 0, :count])
                mask = chs != 0
                response_signals[(v, 0)] = {
                    'pixel_y': (sks[mask] // num_pz).astype(np_host.int32),
                    'pixel_z': (sks[mask] % num_pz).astype(np_host.int32),
                    'time': tks[mask].astype(np_host.int32),
                    'values': chs[mask].astype(np_host.float32),
                }
        elif cfg.output_format == 'wire_sparse':
            # Bucketed + electronics: the electronics step converts each plane's
            # buckets into a wire_sparse 3-tuple (active_signals, wire_indices,
            # n_active), so stacked_signal carries those three arrays — not the
            # raw bucket triple handled below.
            out_active, out_wire_idx, out_n_active = stacked_signal
            for v in range(n_volumes):
                for p in range(n_readouts):
                    response_signals[(v, p)] = (
                        out_active[v, p], out_wire_idx[v, p], out_n_active[v, p])
        elif cfg.use_bucketed:
            out_buckets, out_num_active, out_ctk = stacked_signal
            pk = self.response_kernels[cfg.plane_names[0][0]]
            B1 = 2 * pk.num_wires
            B2 = 2 * pk.kernel_height
            for v in range(n_volumes):
                for p in range(n_readouts):
                    response_signals[(v, p)] = (
                        out_buckets[v, p], out_num_active[v, p],
                        out_ctk[v, p], B1, B2)

            # Check for max_active_buckets overflow
            for (v, p), sig in response_signals.items():
                na = int(sig[1])
                if na >= cfg.max_active_buckets:
                    raise CapacityOverflow(
                        'max_buckets_overflow',
                        f"Bucket overflow vol {v} plane {p}: "
                        f"num_active={na:,} >= max_active_buckets={cfg.max_active_buckets:,}. "
                        f"Increase --max-buckets.")
        else:
            (out_dense,) = stacked_signal
            vol_geom = cfg.volumes[0]
            for v in range(n_volumes):
                for p in range(n_readouts):
                    n_wires = vol_geom.num_wires[p]
                    response_signals[(v, p)] = out_dense[v, p, :n_wires]

        # Unstack track hits
        track_hits = {}
        if len(stacked_hits) > 0:
            for v in range(n_volumes):
                for p in range(n_readouts):
                    track_hits[(v, p)] = tuple(
                        stacked_hits[i][v, p] for i in range(len(stacked_hits)))

            # Check for max_keys overflow
            if cfg.track_hits is not None:
                max_keys = cfg.track_hits.max_keys
                for (v, p), raw in track_hits.items():
                    count = int(raw[4])
                    if count >= max_keys:
                        raise CapacityOverflow(
                            'max_keys_overflow',
                            f"track_hits overflow vol {v} plane {p}: "
                            f"count={count:,} >= max_keys={max_keys:,}. "
                            f"Increase --max-keys or run profiler.setup_production.")

            # Check for maxg (group-bucket capacity) overflow in the box path.
            # The box is indexed by group_id (first dim = maxg); a group_id >=
            # maxg would be silently clipped (corrupting the result), so detect
            # it on the host (group_ids are known at load) and raise — run_batch
            # skips the event and records it in skipped/ (not reprocessed).
            # Always active when box_enabled (no env gating).
            if cfg.track_hits is not None and cfg.track_hits.box_enabled:
                maxg = cfg.track_hits.maxg
                for vi, vd in enumerate(deposits.volumes):
                    max_gid = int(vd.group_ids.max())
                    if max_gid >= maxg:
                        raise CapacityOverflow(
                            'maxg_overflow',
                            f"maxg overflow vol {vi}: n_groups={max_gid + 1:,} "
                            f">= maxg={maxg:,}. Increase --maxg or run "
                            f"profiler.setup_production.")

        # Add coherent noise (NumPy, outside JIT — per-group, not per-deposit).
        # Tagged, first-class: tools.coherent_noise.add_coherent_noise. The
        # in-JIT incoherent path above is untouched (bit-identical).
        if self._include_coherent_noise:
            # readout==wire and dense output are guaranteed by the __init__ guard
            from tools.coherent_noise import add_coherent_noise
            import numpy as np_host
            coh_rng = np_host.random.default_rng(
                int(jax.random.randint(noise_key, (), 0, 2**31 - 1)))
            num_wires_by_key = {
                (v, p): cfg.volumes[v].num_wires[p]
                for (v, p) in response_signals}
            response_signals = add_coherent_noise(
                response_signals, num_wires_by_key, cfg.num_time_steps,
                coherent_cfg=self._coherent_noise_config, rng=coh_rng)

        # Rebuild filled deposits
        filled_volumes = tuple(
            vol._replace(
                charge=all_charges[v],
                photons=all_photons[v],
                qs_fractions=all_qs[v],
            )
            for v, vol in enumerate(deposits.volumes)
        )
        # per deposit, bit p set when its charge reaches plane p inside the
        # readout window (the window cut of compute_plane/pixel_physics), and
        # the drift shift in global axes, mm (local x = drift_direction *
        # (x_anode - x), so a global x shift is -drift_direction times the local)
        filled_deposits = deposits._replace(
            volumes=filled_volumes,
            in_window=tuple(all_in_window[v] for v in range(n_volumes)),
            drift_shift=tuple(
                np.asarray(all_shift[v], dtype=np.float32)
                * np.array([-cfg.volumes[v].drift_direction * 10.0, 10.0, 10.0], np.float32)
                for v in range(n_volumes)))

        return response_signals, track_hits, filled_deposits

    def process_event_light(self, deposits: DepositData, sim_params=None):
        """Compute per-segment charge and scintillation light only.

        Returns DepositData with charge and photons filled (no wire response).
        """
        if sim_params is None:
            sim_params = self._default_sim_params

        self._check_sce_params(sim_params)
        stacked_deps = jax.tree.map(lambda *xs: jnp.stack(xs), *deposits.volumes)
        all_charges, all_photons, all_positions, all_interaction_ids, all_root_track_ids = \
            self._light_calculator_jit(sim_params, stacked_deps)

        filled_volumes = tuple(
            vol._replace(
                charge=all_charges[v],
                photons=all_photons[v],
                interaction_ids=all_interaction_ids[v],
                root_track_ids=all_root_track_ids[v],
            )
            for v, vol in enumerate(deposits.volumes)
        )
        return deposits._replace(volumes=filled_volumes)

    def finalize_track_hits(self, track_hits, group_to_track):
        """Derive track labels from raw group merge state.

        ``group_to_track`` is ``deposits.group_to_track`` of the event.
        """
        result = {}
        for (vol_idx, plane_idx), raw in track_hits.items():
            g2t = group_to_track[vol_idx]
            from tools.track_hits import label_from_groups
            state_sk, state_tk, state_gk, state_ch, state_count, row_sums = raw
            decode_fn = self._spatial_decode_fns.get((vol_idx, plane_idx))
            labeled = label_from_groups(
                state_sk, state_tk, state_gk, state_ch, state_count,
                g2t, decode_spatial_fn=decode_fn)
            labeled['row_sums'] = row_sums
            result[(vol_idx, plane_idx)] = labeled
        return result

    @property
    def config(self):
        return self._sim_config

    @property
    def default_sim_params(self):
        return self._default_sim_params

    def to_dense(self, response_signals):
        """Convert response signals to dense (W, T) arrays per plane."""
        from tools.output import to_dense
        return to_dense(response_signals, self._sim_config)

    def to_sparse(self, response_signals, threshold_enc=0):
        """Convert response signals to sparse (wire, time, values) per plane."""
        from tools.output import to_sparse
        threshold_adc = threshold_enc / self._sim_config.electrons_per_adc
        return to_sparse(response_signals, self._sim_config, threshold_adc)

    def warm_up(self):
        """Trigger JIT compilation with dummy data."""
        print("Triggering JIT compilation...")
        pad = self._sim_config.total_pad
        n_vol = self._sim_config.n_volumes
        dummy_vol = VolumeDeposits(
            positions_mm=jnp.zeros((pad, 3), dtype=jnp.float32),
            de=jnp.zeros(pad, dtype=jnp.float32),
            dx=jnp.ones(pad, dtype=jnp.float32),
            theta=jnp.zeros(pad, dtype=jnp.float32),
            phi=jnp.zeros(pad, dtype=jnp.float32),
            track_ids=jnp.full(pad, -1, dtype=jnp.int32),
            group_ids=jnp.zeros(pad, dtype=jnp.int32),
            t0_us=jnp.zeros(pad, dtype=jnp.float32),
            interaction_ids=jnp.full(pad, -1, dtype=jnp.int16),
            root_track_ids=jnp.full(pad, -1, dtype=jnp.int32),
            pdg=jnp.zeros(pad, dtype=jnp.int32),
            charge=jnp.zeros(pad, dtype=jnp.float32),
            photons=jnp.zeros(pad, dtype=jnp.float32),
            qs_fractions=jnp.zeros(pad, dtype=jnp.float32),
            n_actual=0,
        )
        stacked_dummy = jax.tree.map(
            lambda x: jnp.broadcast_to(
                jnp.asarray(x)[None],
                (n_vol,) + jnp.asarray(x).shape),
            dummy_vol)
        _ = self._calculator_jit(
            self._default_sim_params, stacked_dummy, jax.random.PRNGKey(0))
        print(f"JIT compilation finished (total_pad={pad:,}, iterate={self._volume_mode}).")

    def forward(self, params, deposits):
        """Differentiable forward pass.

        Parameters
        ----------
        params : SimParams
        deposits : DepositData
            Must be in local coordinates and padded to total_pad.

        Returns
        -------
        tuple of signal arrays, one per (vol_idx, plane_idx).
        """
        cfg = self._sim_config
        deposits = pad_deposit_data(deposits, cfg.total_pad)
        stacked_deps = jax.tree.map(lambda *xs: jnp.stack(xs), *deposits.volumes)
        self._check_sce_params(params)
        all_signals = self._forward_diff(params, stacked_deps)
        # all_signals is a tuple of (n_volumes, num_wires_plane, T) per plane
        return tuple(
            all_signals[p][v]
            for v in range(cfg.n_volumes)
            for p in range(cfg.volumes[v].n_planes))

    def _segments_to_stacked(self, positions_mm, de, dx):
        """Stacked per-volume deposits from global segment data (forward_segments*)."""
        cfg = self._sim_config
        total_pad = cfg.total_pad
        N = positions_mm.shape[0]

        dx_arr = jnp.full(N, dx) if jnp.ndim(dx) == 0 else dx

        def _pad(arr, pad_val=0):
            pad_size = total_pad - N
            if arr.ndim == 2:
                return jnp.pad(arr, ((0, pad_size), (0, 0)), constant_values=pad_val)
            return jnp.pad(arr, (0, pad_size), constant_values=pad_val)

        padded_pos = _pad(positions_mm)
        padded_de = _pad(de)
        padded_dx = _pad(dx_arr, pad_val=1.0)

        # Build per-volume deposits with local coordinate transform
        x_cm = padded_pos[:, 0] / 10.0
        volumes = []
        for vol_idx in range(cfg.n_volumes):
            vol = cfg.volumes[vol_idx]
            x_min, x_max = vol.ranges_cm[0]
            m = self.segment_mask_margin_cm
            vol_mask = jax.lax.stop_gradient((x_cm >= x_min - m) & (x_cm < x_max + m))
            masked_de = padded_de * vol_mask

            # Transform to local coordinates
            x_local = vol.drift_direction * (vol.x_anode_cm * 10.0 - padded_pos[:, 0])
            if m > 0:      # kept past the anode: render at the anode, not mirrored (|x - plane|)
                x_local = jnp.maximum(x_local, 0.0)
            y_local = padded_pos[:, 1] - vol.yz_center_cm[0] * 10.0
            z_local = padded_pos[:, 2] - vol.yz_center_cm[1] * 10.0
            local_pos = jnp.stack([x_local, y_local, z_local], axis=1)

            volumes.append(VolumeDeposits(
                positions_mm=local_pos,
                de=masked_de,
                dx=padded_dx,
                theta=jnp.zeros(total_pad),
                phi=jnp.zeros(total_pad),
                track_ids=jnp.full(total_pad, -1, dtype=jnp.int32),
                group_ids=jnp.zeros(total_pad, dtype=jnp.int32),
                t0_us=jnp.zeros(total_pad),
                interaction_ids=jnp.full(total_pad, -1, dtype=jnp.int16),
                root_track_ids=jnp.full(total_pad, -1, dtype=jnp.int32),
                pdg=jnp.zeros(total_pad, dtype=jnp.int32),
                charge=jnp.zeros(total_pad),
                photons=jnp.zeros(total_pad),
                qs_fractions=jnp.zeros(total_pad),
                n_actual=total_pad,
            ))

        return jax.tree.map(lambda *xs: jnp.stack(xs), *volumes)

    def forward_segments(self, params, positions_mm, de, dx):
        """Lightweight differentiable forward for segment-like data.

        Positions are in GLOBAL coordinates — transformed to local per volume
        internally. Can be called inside jax.grad.

        Segments carry no direction: every segment has theta = phi = 0, a track along
        global +z. Under EMB recombination the angular term is therefore evaluated for that
        fixed direction (90 deg to the nominal field without SCE, i.e. beta_90), not the
        segment's own; a warning is given once per simulator. Modified Box has no angular
        term.
        """
        if self.recomb_model == 'emb' and not getattr(self, '_warned_emb_segments', False):
            self._warned_emb_segments = True
            warnings.warn("forward_segments: segments carry no direction (theta = phi = 0, a track "
                          "along z); EMB's angular term is evaluated for that direction, not the "
                          "segment's own", stacklevel=2)
        cfg = self._sim_config
        stacked_deps = self._segments_to_stacked(positions_mm, de, dx)
        self._check_sce_params(params)
        all_signals = self._forward_diff(params, stacked_deps)
        # all_signals is a tuple of (n_volumes, num_wires_plane, T) per plane
        return tuple(
            all_signals[p][v]
            for v in range(cfg.n_volumes)
            for p in range(cfg.volumes[v].n_planes))

    def forward_segments_local(self, params, positions_mm, de, dx):
        """forward_segments in factorised form (differentiable): same inputs; returns, per
        (volume, plane) in forward_segments' order, the per-deposit response inputs
        (wire_idx, time_idx, drift_cm, wire_off, time_off, intensity), each (n_segments,).
        Signal k == tools.wires.accumulate_response_signals(wire_idx, time_idx, intensity,
        response_patch(params, k, drift_cm, wire_off, time_off), *patch_meta[k] reordered as
        (num_wires, num_time, kW, kH, wire_zero_bin, time_zero_bin)).
        The segment forwards carry no track angles (theta = phi = 0), so EMB is refused."""
        self._require_factorised('forward_segments_local')
        if self.recomb_model == 'emb':
            raise ValueError("forward_segments_local: the segment forwards set theta = phi = 0, which "
                             "EMB's angular term would misread; use recombination_model='modified_box'")
        cfg = self._sim_config
        self._check_sce_params(params)
        out = self._forward_local(params, self._segments_to_stacked(positions_mm, de, dx))
        return tuple(tuple(x[v] for x in out[p])
                     for v in range(cfg.n_volumes) for p in range(cfg.volumes[v].n_planes))

    def response_patch(self, params, k, drift_cm, wire_off, time_off):
        """Unit-intensity response patches (N, kW, kH) for output k of forward_segments_local
        (differentiable in all arguments, incl. params' diffusion)."""
        self._require_factorised('response_patch')
        planes = self._sim_config.plane_names[0]
        return self._build_response_fn_diff(params, planes[k % len(planes)])(None, drift_cm, wire_off, time_off)

    @property
    def patch_meta(self):
        """Per output k of forward_segments_local, a PatchMeta: where its patches land."""
        self._require_factorised('patch_meta')
        return self._patch_meta

    def _require_factorised(self, name):
        if self.n_segments is None:
            raise ValueError(f"{name} needs a simulator built with differentiable=True and "
                             f"n_segments=N")
