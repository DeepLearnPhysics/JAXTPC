"""
Step loading and preprocessing for LArTPC simulation.

Reads edep-sim step files, assigns group IDs for segment correspondence, and
splits deposits by volume with fixed-size padding for JIT compilation.

A step file (``/edep/db/set/stepTruth true``) has a ``schema`` group with
``role = 'step'`` and one group per event, ``entry_NNNNNN``, with flat arrays,
rows track by track: ``positions`` (N, 3) float32 mm, ``t`` (ns), ``de`` (MeV),
``dx`` (mm), ``theta``, ``phi``, ``p``, ``track_id``.
"""

import h5py
import hdf5plugin  # noqa: F401  (blosc/zstd/lz4 filters of compressed step files)
import jax.numpy as jnp
import numpy as np

from tools.config import DepositData, VolumeDeposits
from tools.errors import CapacityOverflow

STEP_COLUMNS = ('t', 'de', 'dx', 'theta', 'phi', 'p', 'track_id')


class StepFile:
    """An open edep-sim step file.

    >>> with StepFile(path) as sf:
    ...     deposits = sf.load(0, simulator.config)
    """

    def __init__(self, path):
        self.file = h5py.File(path, 'r')
        schema = self.file.get('schema')
        if schema is None or schema.attrs.get('role') not in ('step', b'step'):
            self.file.close()
            raise ValueError(f'{path} is not an edep-sim step file')

    @property
    def n_events(self):
        return self.file['event/geant4'].shape[0]

    def read(self, index):
        """Columns of event *index*; ``positions_mm`` (N, 3) float32."""
        g = self.file[f'entry_{int(index):06d}']
        out = {k: g[k][()] for k in STEP_COLUMNS}
        out['positions_mm'] = g['positions'][()].astype(np.float32)
        return out

    def load(self, index, sim_config, group_size=5, gap_threshold_mm=5.0):
        """DepositData of event *index* (steps outside every volume are dropped)."""
        s = self.read(index)
        return build_deposit_data(
            s['positions_mm'], s['de'], s['dx'], sim_config,
            theta=s['theta'], phi=s['phi'], track_ids=s['track_id'],
            t0_us=s['t'] / np.float32(1000.0),      # Geant4 ns -> us
            group_size=group_size, gap_threshold_mm=gap_threshold_mm)

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_event(file_path, sim_config, event_idx=0,
               group_size=5, gap_threshold_mm=5.0):
    """DepositData of one event of a step file (multi-volume, padded, grouped)."""
    with StepFile(file_path) as sf:
        return sf.load(event_idx, sim_config, group_size, gap_threshold_mm)


# =============================================================================
# GROUP ID ASSIGNMENT (numpy host-side, before split)
# =============================================================================

def compute_group_ids(positions_mm, track_ids, valid_mask,
                      group_size=5, gap_threshold_mm=5.0):
    """Assign group IDs for segment correspondence: N consecutive deposits per track.

    Groups are split on large spatial gaps (neutrons/gammas) to avoid
    grouping physically distant deposits.

    Parameters
    ----------
    positions_mm : np.ndarray, shape (N, 3)
    track_ids : np.ndarray, shape (N,), int32
    valid_mask : np.ndarray, shape (N,), bool
    group_size : int
        Consecutive deposits per group. Default 5.
    gap_threshold_mm : float
        Start new group if gap exceeds this. Default 5.0.

    Returns
    -------
    group_ids : np.ndarray, shape (N,), int32
        Group ID per deposit (0 = invalid/padding).
    group_to_track : np.ndarray, shape (n_groups,), int32
        Lookup: group_to_track[group_id] = track_id.
    n_groups : int
        Total number of groups (including invalid group 0).
    """
    n = len(track_ids)
    group_ids = np.zeros(n, dtype=np.int32)

    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return group_ids, np.array([0], dtype=np.int32), 1

    v_tids = track_ids[valid_idx]
    v_pos = positions_mm[valid_idx]

    # Stable sort by track_id preserves trajectory order within each track
    sort_order = np.argsort(v_tids, kind='stable')
    sorted_idx = valid_idx[sort_order]
    sorted_tids = v_tids[sort_order]
    sorted_pos = v_pos[sort_order]
    n_valid = len(sorted_idx)

    # Track boundaries
    track_change = np.zeros(n_valid, dtype=bool)
    track_change[1:] = sorted_tids[1:] != sorted_tids[:-1]

    # Spatial gap boundaries (within same track)
    gaps = np.zeros(n_valid)
    gaps[1:] = np.linalg.norm(sorted_pos[1:] - sorted_pos[:-1], axis=1)
    gap_break = gaps > gap_threshold_mm

    # Contiguous segment starts: track change or spatial gap
    # (Volume boundary splitting is handled by split_by_volume — each volume's
    #  deposits are already separated before compute_group_ids is called.)
    seg_start = track_change | gap_break
    seg_start[0] = True

    # Within-segment position via forward-filled segment start indices
    seg_start_positions = np.where(seg_start, np.arange(n_valid), 0)
    seg_start_positions = np.maximum.accumulate(seg_start_positions)
    within_seg = np.arange(n_valid) - seg_start_positions

    # Group boundaries: segment start or every N deposits within a segment
    group_start = seg_start.copy()
    group_start |= (within_seg % group_size == 0) & (within_seg > 0)

    # Consecutive group IDs (1-based; 0 reserved for invalid)
    group_labels = np.cumsum(group_start)

    # Write back to original deposit positions
    group_ids[sorted_idx] = group_labels

    # Build group_to_track lookup
    n_groups = int(group_labels.max()) + 1
    group_to_track = np.zeros(n_groups, dtype=np.int32)
    group_to_track[group_labels] = sorted_tids

    return group_ids, group_to_track, n_groups


def build_deposit_data(positions_mm, de, dx, sim_config,
                       theta=None, phi=None, track_ids=None,
                       group_ids=None, t0_us=None,
                       interaction_ids=None, root_track_ids=None,
                       pdg=None,
                       group_size=5, gap_threshold_mm=5.0):
    """Build simulation-ready DepositData from flat deposit arrays.

    Assigns deposits to volumes by position, computes segment groups
    per-volume (or uses pre-computed group_ids), pads each volume to
    total_pad, and converts to JAX arrays.

    Parameters
    ----------
    positions_mm : np.ndarray, shape (N, 3)
        Deposit positions in mm.
    de : np.ndarray, shape (N,)
        Energy deposits in MeV.
    dx : np.ndarray or float, shape (N,) or scalar
        Step lengths in mm.
    sim_config : SimConfig
        Simulation config with volume definitions and total_pad.
    theta : np.ndarray, shape (N,), optional
        Polar angles. Default zeros.
    phi : np.ndarray, shape (N,), optional
        Azimuthal angles. Default zeros.
    track_ids : np.ndarray, shape (N,), optional
        Particle track IDs. Default zeros (no track info).
    group_ids : np.ndarray, shape (N,), optional
        Pre-computed group IDs. If provided, used directly (no auto-grouping).
        Must not span volume boundaries.
    t0_us : np.ndarray, shape (N,), optional
        Deposit times in microseconds. Default zeros.
    interaction_ids : np.ndarray, shape (N,), optional
        Interaction/vertex IDs. Default -1 (unset).
    root_track_ids : np.ndarray, shape (N,), optional
        Primary shower ancestor track IDs. Default zeros.
    pdg : np.ndarray, shape (N,), optional
        PDG particle species codes. Default zeros.
    group_size : int
        Consecutive deposits per group for auto-grouping. Default 5.
    gap_threshold_mm : float
        Spatial gap threshold for group splitting. Default 5.0.

    Returns
    -------
    DepositData
        Multi-volume deposit data, padded, ready for process_event.
    """
    positions_mm = np.asarray(positions_mm, dtype=np.float32)
    de = np.asarray(de, dtype=np.float32)
    N = positions_mm.shape[0]

    if np.ndim(dx) == 0:
        dx = np.full(N, float(dx), dtype=np.float32)
    else:
        dx = np.asarray(dx, dtype=np.float32)

    theta = np.asarray(theta, dtype=np.float32) if theta is not None else np.zeros(N, dtype=np.float32)
    phi = np.asarray(phi, dtype=np.float32) if phi is not None else np.zeros(N, dtype=np.float32)
    track_ids = np.asarray(track_ids, dtype=np.int32) if track_ids is not None else np.full(N, -1, dtype=np.int32)
    t0_us = np.asarray(t0_us, dtype=np.float32) if t0_us is not None else np.zeros(N, dtype=np.float32)
    interaction_ids = np.asarray(interaction_ids, dtype=np.int16) if interaction_ids is not None else np.full(N, -1, dtype=np.int16)
    root_track_ids = np.asarray(root_track_ids, dtype=np.int32) if root_track_ids is not None else np.full(N, -1, dtype=np.int32)
    pdg = np.asarray(pdg, dtype=np.int32) if pdg is not None else np.zeros(N, dtype=np.int32)

    has_precomputed_groups = group_ids is not None
    if has_precomputed_groups:
        group_ids = np.asarray(group_ids, dtype=np.int32)

    pos_cm = positions_mm / 10.0
    x_cm = pos_cm[:, 0]
    y_cm = pos_cm[:, 1]
    z_cm = pos_cm[:, 2]
    valid_mask = np.ones(N, dtype=bool)
    total_pad = sim_config.total_pad

    all_fields = {
        'positions_mm': positions_mm,
        'de': de,
        'dx': dx,
        'theta': theta,
        'phi': phi,
        'track_ids': track_ids,
        't0_us': t0_us,
        'interaction_ids': interaction_ids,
        'root_track_ids': root_track_ids,
        'pdg': pdg,
    }

    vol_arrays = {field: [] for field in all_fields}
    vol_arrays['group_ids'] = []
    vol_n_actuals = []
    vol_group_to_track = []
    vol_original_indices = []

    for vol_idx in range(sim_config.n_volumes):
        vol = sim_config.volumes[vol_idx]
        x_min, x_max = vol.ranges_cm[0]
        y_min, y_max = vol.ranges_cm[1]
        z_min, z_max = vol.ranges_cm[2]
        vol_mask = (valid_mask
                    & (x_cm >= x_min) & (x_cm < x_max)
                    & (y_cm >= y_min) & (y_cm < y_max)
                    & (z_cm >= z_min) & (z_cm < z_max))

        n_actual = int(np.sum(vol_mask))
        if n_actual > total_pad:
            raise CapacityOverflow(
                'total_pad_overflow',
                f"Volume {vol_idx} has {n_actual:,} deposits > total_pad ({total_pad:,}). "
                f"Increase --total-pad or run profiler.setup_production.")
        n_use = min(n_actual, total_pad)

        # Track which original deposits go into this volume
        vol_original_indices.append(np.where(vol_mask)[0][:n_use])

        # Extract this volume's deposits
        for field, arr in all_fields.items():
            vol_arrays[field].append(arr[vol_mask][:n_use])

        # Transform positions to volume-local coordinates:
        #   x_local = drift_dir * (x_anode - x_global)  (distance from anode, ≥ 0)
        #   y_local = y_global - y_center
        #   z_local = z_global - z_center
        if n_use > 0:
            vol_pos = vol_arrays['positions_mm'][-1]
            x_anode_mm = vol.x_anode_cm * 10.0
            y_center_mm = vol.yz_center_cm[0] * 10.0
            z_center_mm = vol.yz_center_cm[1] * 10.0
            vol_pos_local = vol_pos.copy()
            vol_pos_local[:, 0] = vol.drift_direction * (x_anode_mm - vol_pos[:, 0])
            vol_pos_local[:, 1] -= y_center_mm
            vol_pos_local[:, 2] -= z_center_mm
            vol_arrays['positions_mm'][-1] = vol_pos_local

        # Groups: use pre-computed or compute per-volume
        if has_precomputed_groups:
            v_gids = group_ids[vol_mask][:n_use]
            # Build group_to_track from pre-computed groups
            v_tids = track_ids[vol_mask][:n_use]
            max_gid = int(v_gids.max()) if n_use > 0 else 0
            g2t = np.zeros(max_gid + 1, dtype=np.int32)
            if n_use > 0:
                g2t[v_gids] = v_tids
        else:
            v_pos = vol_arrays['positions_mm'][-1] if n_use > 0 else positions_mm[vol_mask][:n_use]
            v_tids = track_ids[vol_mask][:n_use]
            v_valid = np.ones(n_use, dtype=bool)
            v_gids, g2t, _ = compute_group_ids(
                v_pos, v_tids, v_valid,
                group_size=group_size, gap_threshold_mm=gap_threshold_mm)

        vol_arrays['group_ids'].append(v_gids)

        vol_n_actuals.append(n_use)
        vol_group_to_track.append(g2t)

    # Pad and convert to JAX
    return _build_padded_deposit_data(
        vol_arrays, vol_n_actuals, vol_group_to_track, vol_original_indices, total_pad)


def _build_padded_deposit_data(vol_arrays, vol_n_actuals, vol_group_to_track,
                                vol_original_indices, total_pad):
    """Pad per-volume arrays to total_pad and construct DepositData.

    Builds VolumeDeposits for each volume, wraps in DepositData.
    """

    def _pad(arr, n_use, pad_val=0):
        pad_size = total_pad - n_use
        if pad_size <= 0:
            return jnp.asarray(arr[:total_pad])
        if arr.ndim == 2:
            return jnp.asarray(np.pad(arr, ((0, pad_size), (0, 0)),
                                       constant_values=pad_val))
        return jnp.asarray(np.pad(arr, (0, pad_size), constant_values=pad_val))

    n_volumes = len(vol_n_actuals)
    volumes = tuple(
        VolumeDeposits(
            positions_mm=_pad(vol_arrays['positions_mm'][v], vol_n_actuals[v]),
            de=_pad(vol_arrays['de'][v], vol_n_actuals[v]),
            dx=_pad(vol_arrays['dx'][v], vol_n_actuals[v], pad_val=1.0),
            theta=_pad(vol_arrays['theta'][v], vol_n_actuals[v]),
            phi=_pad(vol_arrays['phi'][v], vol_n_actuals[v]),
            track_ids=_pad(vol_arrays['track_ids'][v], vol_n_actuals[v], pad_val=-1),
            group_ids=_pad(vol_arrays['group_ids'][v], vol_n_actuals[v]),
            t0_us=_pad(vol_arrays['t0_us'][v], vol_n_actuals[v]),
            interaction_ids=_pad(vol_arrays['interaction_ids'][v], vol_n_actuals[v], pad_val=-1),
            root_track_ids=_pad(vol_arrays['root_track_ids'][v], vol_n_actuals[v], pad_val=-1),
            pdg=_pad(vol_arrays['pdg'][v], vol_n_actuals[v]),
            charge=jnp.zeros(total_pad, dtype=jnp.float32),
            photons=jnp.zeros(total_pad, dtype=jnp.float32),
            qs_fractions=jnp.zeros(total_pad, dtype=jnp.float32),
            n_actual=vol_n_actuals[v],
        )
        for v in range(n_volumes)
    )

    return DepositData(
        volumes=volumes,
        group_to_track=tuple(vol_group_to_track),
        original_indices=tuple(vol_original_indices),
    )
