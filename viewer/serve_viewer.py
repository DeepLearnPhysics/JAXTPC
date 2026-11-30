#!/usr/bin/env python3
"""JAXTPC Viewer — local file server with HTTP Range support.

Serves production HDF5 files + the viewer frontend. Files are matched
by dataset_name (embedded in filenames as {dataset}_{kind}_{batch}.h5).

Supports both flat directories and step/hits/sensor subdirectory layouts.
Format 3 output (from an edep-sim step file) has step_deposit instead of step;
the step file is the one recorded in step_deposit's config, or --step.

Usage:
    python3 viewer/serve_viewer.py production_run/
    python3 viewer/serve_viewer.py production_run/ --dataset myrun
    python3 viewer/serve_viewer.py production_run/ --port 9000 --open
    python3 viewer/serve_viewer.py jaxtpc_wire/ --step edepsim_step.h5
"""

import os
import re
import sys
import json
import argparse
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from socketserver import ThreadingMixIn
from glob import glob

KINDS = ('step', 'hits', 'sensor')
OPTIONAL_KINDS = ('step_deposit', 'labl', 'sensor_optical', 'optical')

# sensor_optical → optical in the manifest (GOOP PMT readout stored separately
# from JAXTPC TPC wire readout but served under the same 'optical' key).
KIND_ALIASES = {'sensor_optical': 'optical'}

# Longest kind first, so step_deposit is not read as step.
_ANY_KIND = '|'.join(sorted(KINDS + OPTIONAL_KINDS, key=len, reverse=True))


# ── File discovery ──────────────────────────────────────────────

def parse_name(filename):
    """(dataset, kind) of '{dataset}_{kind}_{suffix}.h5', or None.

    The suffix is a batch number (run_batch: 0000) or any name
    (--merge-output, e.g. dprod's jaxtpc_wire_j000000-000000).
    """
    base = os.path.basename(filename)
    for kind in KINDS + OPTIONAL_KINDS:
        m = re.match(rf'^(.+)_{kind}_\d+\.h5$', base)
        if m:
            return m.group(1), kind
    m = re.match(rf'^(.+?)_({_ANY_KIND})_(.+)\.h5$', base)
    return (m.group(1), m.group(2)) if m else None


def discover_datasets(prod_dir):
    """Return {dataset_name: {kind: filepath, ...}}, searching both the flat
    layout (prod_dir/*.h5) and kind subdirectories (prod_dir/step/*.h5)."""
    files = glob(os.path.join(prod_dir, '*.h5'))
    for kind in KINDS + OPTIONAL_KINDS:
        files += glob(os.path.join(prod_dir, kind, '*.h5'))
    datasets = {}
    for f in sorted(set(os.path.abspath(f) for f in files)):
        if '_lzf' in f:
            continue
        parsed = parse_name(f)
        if parsed:
            ds, kind = parsed
            datasets.setdefault(ds, {})[KIND_ALIASES.get(kind, kind)] = f
    return datasets


def _is_complete(kinds):
    return ('hits' in kinds and 'sensor' in kinds
            and ('step' in kinds or 'step_deposit' in kinds))


def step_of_step_deposit(path):
    """Step file (edep-sim, format 3) a step_deposit file was made from, as
    recorded in its config; None when it is not one existing file."""
    import h5py
    with h5py.File(path, 'r') as f:
        src = [s.decode() if isinstance(s, bytes) else str(s)
               for s in f['config/source_files'][()]]
    if len(src) == 1 and os.path.isfile(src[0]):
        return src[0]
    return None


def select_dataset(prod_dir, requested=None, step_path=None):
    """Select a dataset and return its manifest dict."""
    datasets = discover_datasets(prod_dir)

    if not datasets:
        sys.exit(f"Error: no HDF5 files matching *_{{step,step_deposit,hits,sensor}}_*.h5 found in {prod_dir}")

    if requested:
        if requested not in datasets:
            available = ', '.join(sorted(datasets.keys()))
            sys.exit(f"Error: dataset '{requested}' not found. Available: {available}")
        ds = requested
    elif len(datasets) == 1:
        ds = next(iter(datasets))
    else:
        # Multiple datasets — pick the one with all required kinds
        complete = {k: v for k, v in datasets.items() if _is_complete(v)}
        if len(complete) == 1:
            ds = next(iter(complete))
        else:
            candidates = complete or datasets
            print(f"Multiple datasets found in {prod_dir}:")
            for name, kinds in sorted(candidates.items()):
                labels = ', '.join(sorted(kinds.keys()))
                print(f"  {name}  ({labels})")
            sys.exit("Use --dataset <name> to select one.")

    info = datasets[ds]
    # Format 3 (step file input): JAXTPC writes step_deposit; the steps are in
    # the edep-sim step file, which lives elsewhere.
    if 'step_deposit' in info:
        info.pop('step', None)
        step = step_path or step_of_step_deposit(info['step_deposit'])
        if not step:
            sys.exit(f"Error: dataset '{ds}' has a step_deposit file; pass the "
                     "edep-sim step file it was made from with --step")
        info['step'] = os.path.abspath(step)
    elif step_path:
        info['step'] = os.path.abspath(step_path)
    # Pixel readout: sensor is optional (derivable from inst).
    # Wire readout: all three files required.
    required = list(KINDS)
    if 'hits' in info:
        import h5py
        hits_path = info['hits']
        with h5py.File(hits_path, 'r') as f:
            nw = f['config/num_wires'][:]
            if nw.size == 0 or int(nw.ravel()[0]) == 0:
                required = [k for k in required if k != 'sensor']
    missing = [k for k in required if k not in info]
    if missing:
        sys.exit(f"Error: dataset '{ds}' missing {', '.join(missing)} files")

    return ds, info


def build_manifest(prod_dir, file_map):
    """Return (manifest, files): the URL path of each kind, and the file
    served at each URL path. Files outside prod_dir (the edep-sim step file of
    format 3) are served under ext/{kind}/."""
    manifest, files = {}, {}
    for kind, abspath in file_map.items():
        rel = os.path.relpath(abspath, prod_dir)
        if rel.startswith('..'):
            rel = f'ext/{kind}/{os.path.basename(abspath)}'
        manifest[kind] = rel
        files[rel] = abspath
    return manifest, files


# ── HTTP server ─────────────────────────────────────────────────

class RangeHandler(SimpleHTTPRequestHandler):
    base_dir = None
    project_dir = None
    manifest = None
    files = {}

    STATIC_FILES = {
        '/viewer.js':      ('viewer.js', 'application/javascript'),
        '/viewer.css':     ('viewer.css', 'text/css'),
        '/shaders.js':     ('shaders.js', 'application/javascript'),
        '/colormaps.js':   ('colormaps.js', 'application/javascript'),
        '/h5_worker.js':   ('h5_worker.js', 'application/javascript'),
    }

    def do_HEAD(self):
        path = self._resolve_path()
        if not path:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Length', os.path.getsize(path))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Expose-Headers',
                         'Content-Length, Content-Range, Accept-Ranges')
        self.end_headers()

    def do_GET(self):
        # Viewer HTML
        if self.path == '/' or self.path.split('?')[0] == '/':
            self._send_file(os.path.join(self.project_dir, 'index.html'),
                            'text/html')
            return
        # Static viewer files
        if self.path in self.STATIC_FILES:
            rel, ct = self.STATIC_FILES[self.path]
            self._send_file(os.path.join(self.project_dir, rel), ct)
            return
        # Manifest
        if self.path == '/manifest.json':
            body = json.dumps(self.manifest).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', len(body))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(body)
            return
        # HDF5 files with Range support
        path = self._resolve_path()
        if not path:
            self.send_error(404)
            return
        file_size = os.path.getsize(path)
        rng = self.headers.get('Range')
        if rng:
            try:
                spec = rng.replace('bytes=', '')
                parts = spec.split('-')
                start = int(parts[0])
                end = int(parts[1]) if parts[1] else file_size - 1
                end = min(end, file_size - 1)
                length = end - start + 1
            except (ValueError, IndexError):
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{file_size}')
            self.send_header('Content-Length', length)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Expose-Headers',
                             'Content-Length, Content-Range, Accept-Ranges')
            self.end_headers()
            with open(path, 'rb') as f:
                f.seek(start)
                self.wfile.write(f.read(length))
        else:
            self._send_file(path, 'application/octet-stream')

    def _resolve_path(self):
        """Map URL path to a real file under base_dir."""
        clean = self.path.split('?')[0].lstrip('/')
        if not clean:
            return None
        if clean in self.files:
            return self.files[clean]
        real = os.path.normpath(os.path.join(self.base_dir, clean))
        if not real.startswith(self.base_dir) or not os.path.isfile(real):
            return None
        return real

    def _send_file(self, path, content_type):
        if not os.path.exists(path):
            self.send_error(404)
            return
        data = open(path, 'rb').read()
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', len(data))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if 'Range' not in (self.headers.get('Range') or ''):
            super().log_message(fmt, *args)


# ── Main ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='JAXTPC Viewer — serve production data for browser visualization')
    parser.add_argument('data_dir', help='Directory containing production HDF5 files')
    parser.add_argument('--dataset', '-d', help='Dataset name (auto-detected if only one)')
    parser.add_argument('--step', help='edep-sim step file of a format 3 dataset '
                        '(default: the source file recorded in step_deposit)')
    parser.add_argument('--port', '-p', type=int, default=8765)
    parser.add_argument('--open', '-o', action='store_true',
                        help='Open browser automatically')
    args = parser.parse_args()

    prod_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(prod_dir):
        sys.exit(f"Error: {prod_dir} is not a directory")
    project_dir = os.path.dirname(os.path.abspath(__file__))

    dataset_name, file_map = select_dataset(prod_dir, args.dataset, args.step)
    manifest, files = build_manifest(prod_dir, file_map)

    print(f"=== JAXTPC Viewer ===")
    print(f"Dataset: {dataset_name}")
    for k, v in sorted(manifest.items()):
        sz = os.path.getsize(files[v])
        label = f'{sz/1e9:.2f} GB' if sz > 1e8 else f'{sz/1e6:.1f} MB'
        print(f"  {k:8s}  {v}  ({label})")

    RangeHandler.base_dir = prod_dir
    RangeHandler.project_dir = project_dir
    RangeHandler.manifest = manifest
    RangeHandler.files = files

    url = f'http://127.0.0.1:{args.port}/'

    class ThreadedServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True
    server = ThreadedServer(('127.0.0.1', args.port), RangeHandler)
    print(f"\n{url}")
    print("Ctrl+C to stop\n")

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == '__main__':
    main()
