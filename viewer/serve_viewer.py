#!/usr/bin/env python3
"""JAXTPC Viewer — local file server with HTTP Range support.

Serves one run_batch output (sensor, hits, step_deposit and corr files named
{dataset}_{role}_{name}.h5, flat or in role subdirectories) + the viewer
frontend. The steps are in the edep-sim step files the run read: those named in
step_deposit's config/source_files, or --step (in the same order); their track
ids in the mctruth file beside each step file (X_step.h5 -> X_mctruth.h5). An optional
GOOP optical file ({dataset}_sensor_optical_{name}.h5) is served as 'optical'.

Usage:
    python3 viewer/serve_viewer.py production_run/
    python3 viewer/serve_viewer.py production_run/ --dataset sim_wire --port 9000 --open
    python3 viewer/serve_viewer.py jaxtpc_wire/ --step job0_step.h5 job1_step.h5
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

import h5py

ROLES = ('sensor', 'hits', 'step_deposit', 'corr')
# Longest first, so sensor_optical is not read as sensor.
_ANY_ROLE = '|'.join(sorted(ROLES + ('sensor_optical',), key=len, reverse=True))


# ── File discovery ──────────────────────────────────────────────

def parse_name(filename):
    """(dataset, role, name) of '{dataset}_{role}_{name}.h5', or None."""
    m = re.match(rf'^(.+?)_({_ANY_ROLE})_(.+)\.h5$', os.path.basename(filename))
    return m.groups() if m else None


def discover_runs(prod_dir):
    """{(dataset, name): {role: path}}, from the flat layout (prod_dir/*.h5)
    and role subdirectories (prod_dir/hits/*.h5)."""
    files = glob(os.path.join(prod_dir, '*.h5'))
    for role in ROLES + ('sensor_optical',):
        files += glob(os.path.join(prod_dir, role, '*.h5'))
    runs = {}
    for f in sorted(set(os.path.abspath(f) for f in files)):
        parsed = parse_name(f)
        if parsed:
            ds, role, name = parsed
            runs.setdefault((ds, name), {})[role] = f
    return runs


def mctruth_path(step_path):
    """The mctruth file beside an edep-sim step file (X_step.h5 -> X_mctruth.h5)."""
    if not step_path.endswith('_step.h5'):
        sys.exit(f"Error: {step_path} is not an edep-sim step file name (*_step.h5)")
    return step_path[:-len('_step.h5')] + '_mctruth.h5'


def select_run(prod_dir, dataset=None, step_paths=None):
    """The files of one run: {role: path} plus 'steps' (the step files)."""
    runs = {k: v for k, v in discover_runs(prod_dir).items()
            if (dataset is None or k[0] == dataset) and all(r in v for r in ROLES)}
    if len(runs) != 1:
        found = ', '.join(f'{d} {n}' for d, n in sorted(runs)) or 'none'
        sys.exit(f"Error: need exactly one run with sensor, hits, step_deposit and "
                 f"corr files in {prod_dir} (found: {found}); use --dataset")
    (ds, name), info = next(iter(runs.items()))
    if step_paths is None:
        with h5py.File(info['step_deposit'], 'r') as f:
            step_paths = [s.decode() for s in f['config/source_files'][()]]
    truth_paths = [mctruth_path(p) for p in step_paths]
    missing = [p for p in step_paths + truth_paths if not os.path.isfile(p)]
    if missing:
        sys.exit(f"Error: step / mctruth files not found: {missing}; pass the step "
                 f"files with --step (each with its X_mctruth.h5 beside it)")
    info['steps'] = [os.path.abspath(p) for p in step_paths]
    info['mctruth'] = [os.path.abspath(p) for p in truth_paths]
    return f'{ds} {name}', info


def build_manifest(prod_dir, info):
    """(manifest, files): the URL path of each role ('steps': a list, in
    source_index order), and the file served at each URL path. Files outside
    prod_dir are served under ext/."""
    manifest, files = {}, {}

    def url(key, path):
        rel = os.path.relpath(path, prod_dir)
        if rel.startswith('..'):
            rel = f'ext/{key}/{os.path.basename(path)}'
        files[rel] = path
        return rel

    for role, path in info.items():
        if role in ('steps', 'mctruth'):
            manifest[role] = [url(f'{role}{i}', p) for i, p in enumerate(path)]
        else:
            manifest['optical' if role == 'sensor_optical' else role] = url(role, path)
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
    parser.add_argument('--dataset', '-d', help='Dataset name (needed when the '
                        'directory has several runs)')
    parser.add_argument('--step', nargs='+', default=None,
                        help='The edep-sim step files of the run, in input order '
                             '(default: config/source_files of step_deposit)')
    parser.add_argument('--port', '-p', type=int, default=8765)
    parser.add_argument('--open', '-o', action='store_true',
                        help='Open browser automatically')
    args = parser.parse_args()

    prod_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(prod_dir):
        sys.exit(f"Error: {prod_dir} is not a directory")
    project_dir = os.path.dirname(os.path.abspath(__file__))

    run_name, info = select_run(prod_dir, args.dataset, args.step)
    manifest, files = build_manifest(prod_dir, info)

    print(f"=== JAXTPC Viewer ===")
    print(f"Run: {run_name}")
    for rel, path in sorted(files.items()):
        sz = os.path.getsize(path)
        label = f'{sz/1e9:.2f} GB' if sz > 1e8 else f'{sz/1e6:.1f} MB'
        print(f"  {rel}  ({label})")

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
