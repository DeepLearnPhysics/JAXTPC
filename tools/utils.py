"""
HDF5 I/O for space-charge-effect (SCE) maps.

Event I/O lives in production/save.py and production/load.py (any number of
volumes, wire or pixel). The former single-file save_event/load_event here
expected keys that no current output produces and only knew the 2-volume U/V/Y
detector, so it was removed.
"""

import h5py
import numpy as np


# =========================================================================
# Space Charge Effect (SCE) maps I/O
# =========================================================================

def _save_side(group, efield_map, drift_correction_map, origin_cm, spacing_cm, drift_velocity_cm_us=None):
    """Write one TPC side's SCE data into an HDF5 group (``drift_velocity_cm_us``: the drift velocity at the nominal
    field that the map's drift-time corrections were computed with, stored as a group attribute)."""
    if drift_velocity_cm_us is not None:
        group.attrs['drift_velocity_cm_us'] = float(drift_velocity_cm_us)
    group.create_dataset('efield_map', data=np.asarray(efield_map, dtype=np.float32))
    group.create_dataset('drift_correction_map',
                         data=np.asarray(drift_correction_map, dtype=np.float32))
    group.create_dataset('origin_cm', data=np.asarray(origin_cm, dtype=np.float64))
    group.create_dataset('spacing_cm', data=np.asarray(spacing_cm, dtype=np.float64))


def _load_side(group):
    """Read one TPC side's SCE data from an HDF5 group."""
    out = {
        'efield_map': np.array(group['efield_map']),
        'drift_correction_map': np.array(group['drift_correction_map']),
        'origin_cm': np.array(group['origin_cm']),
        'spacing_cm': np.array(group['spacing_cm']),
    }
    if 'drift_velocity_cm_us' in group.attrs:
        out['drift_velocity_cm_us'] = float(group.attrs['drift_velocity_cm_us'])
    return out


def save_sce_data(filepath, volume_data=(), metadata=None, shared=None):
    """
    Save space charge effect maps to HDF5.

    File layout (per-volume maps, global coordinates)::

        volume_0/efield_map              (Nx, Ny, Nz, 3) float32
        volume_0/drift_correction_map    (Nx, Ny, Nz, 3) float32
        volume_0/origin_cm               (3,) float64
        volume_0/spacing_cm              (3,) float64
        volume_0.attrs['drift_velocity_cm_us']   (optional) velocity the drift-time
                                                 corrections were computed with
        volume_1.attrs['map_index'] = 0  (no datasets) volume 1 reuses volume 0's map,
                                         as placed in volume 0's local frame
        volume_2/...

    or one map shared by every volume, in the VOLUME-LOCAL frame::

        shared/efield_map, drift_correction_map, origin_cm, spacing_cm
        shared.attrs['frame'] = 'local'

    Local frame: x_local = drift_direction * (x_anode - x_global) >= 0 (distance from
    the anode), y/z relative to the volume centre; the E-field x component is
    along x_local (positive for the nominal field). A shared map is stored once
    and kept once on the device.

    Parameters
    ----------
    filepath : str
        Output HDF5 path.
    volume_data : list of dicts
        Each dict has 'efield_map', 'drift_correction_map', 'origin_cm', 'spacing_cm',
        and optionally 'drift_velocity_cm_us'; or only 'map_index' (int) to reuse
        another volume's map.
    metadata : dict, optional
        Extra key/value pairs stored as file-level HDF5 attributes.
    shared : dict, optional
        One local-frame map (same keys) used by every volume. Exclusive with
        ``volume_data``.
    """
    if shared is not None and len(volume_data):
        raise ValueError('save_sce_data: give either volume_data or shared, not both')
    with h5py.File(filepath, 'w') as f:
        for i, vol in enumerate(volume_data):
            g = f.create_group(f'volume_{i}')
            if 'map_index' in vol:
                j = int(vol['map_index'])
                if not (0 <= j < len(volume_data)) or 'map_index' in volume_data[j]:
                    raise ValueError(f'volume_{i}: map_index {j} must name a volume that stores its own map')
                g.attrs['map_index'] = j
                continue
            _save_side(g, vol['efield_map'], vol['drift_correction_map'],
                       vol['origin_cm'], vol['spacing_cm'],
                       vol.get('drift_velocity_cm_us'))
        if shared is not None:
            g = f.create_group('shared')
            g.attrs['frame'] = 'local'
            _save_side(g, shared['efield_map'], shared['drift_correction_map'],
                       shared['origin_cm'], shared['spacing_cm'],
                       shared.get('drift_velocity_cm_us'))

        if metadata:
            for k, v in metadata.items():
                f.attrs[k] = v


def _load_group(group):
    if 'map_index' in group.attrs:
        return {'map_index': int(group.attrs['map_index'])}
    return _load_side(group)


def load_sce_data(filepath):
    """
    Load per-volume space charge effect maps from HDF5.

    Parameters
    ----------
    filepath : str
        Path to HDF5 file written by ``save_sce_data``.

    Returns
    -------
    list of dict
        One per ``volume_<i>`` group: 'efield_map', 'drift_correction_map',
        'origin_cm', 'spacing_cm', and 'drift_velocity_cm_us' if it was saved;
        or {'map_index': j} for a volume that reuses volume j's map. Empty for a
        file holding only a shared map (see ``load_sce_file``).
    """
    return load_sce_file(filepath)['volumes']


def load_sce_file(filepath):
    """Load an SCE map file: {'volumes': [per-volume dicts], 'shared': dict or None}."""
    with h5py.File(filepath, 'r') as f:
        keys = sorted((k for k in f.keys() if k.startswith('volume_')),
                      key=lambda k: int(k.split('_')[1]))   # volume_10 after volume_9
        shared = None
        if 'shared' in f:
            g = f['shared']
            if g.attrs.get('frame', 'local') != 'local':
                raise ValueError(f"{filepath}: shared map frame must be 'local'")
            shared = _load_side(g)
        return {'volumes': [_load_group(f[k]) for k in keys], 'shared': shared}
