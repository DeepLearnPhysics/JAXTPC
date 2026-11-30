"""The record of the simulator's input files written into every output's config."""
import hashlib

import h5py

from production.save import input_file_record, write_input_files


def test_input_file_record(tmp_path):
    p = tmp_path / 'U_plane_kernel.npz'
    p.write_bytes(b'kernel bytes')
    rec = input_file_record({'response_U': str(p)})
    assert rec == {'response_U': {'path': str(p),
                                  'sha256': hashlib.sha256(b'kernel bytes').hexdigest()}}
    out = str(tmp_path / 'o.h5')
    with h5py.File(out, 'w') as f:
        write_input_files(f, rec)
        write_input_files(f, rec)          # the same file set again: unchanged
    with h5py.File(out, 'r') as f:
        a = f['config/input_files/response_U'].attrs
        assert a['path'] == str(p) and a['sha256'] == rec['response_U']['sha256']
