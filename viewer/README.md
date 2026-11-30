# JAXTPC Viewer

Interactive 3D/2D visualization and GIF export for JAXTPC production data.

## Files

| File | Description |
|------|-------------|
| `serve_viewer.py` | Local HTTP server with byte-range support for HDF5 files |
| `index.html` | Viewer HTML entry point |
| `viewer.js` | Main application (Three.js 3D + Canvas2D panels) |
| `shaders.js` | GLSL vertex/fragment shaders (ES module) |
| `colormaps.js` | Colormap definitions and interpolation (ES module) |
| `viewer.css` | Styles with dark and light mode support |
| `h5_worker.js` | Web Worker for streaming HDF5 reads via h5wasm |
| `export_gif.py` | Standalone rotating 3D GIF/MP4 generator |

## Interactive Viewer

Serves production HDF5 files (step/hits/sensor, plus the optional labl) and
opens a browser-based viewer with 3D segment display, 2D wire/pixel sensor
panels, correspondence highlighting, drift animation, and (when labl is
present) track/PDG/ancestor/interaction color modes. If labl is missing the
LABEL color mode and per-track filters are hidden; everything else still works.

### Usage

```bash
# Auto-detect dataset, open browser
python3 viewer/serve_viewer.py production_run/ --open

# Specify dataset and port
python3 viewer/serve_viewer.py production_run/ --dataset myrun --port 9000
```

Supports both flat directories (`production_run/*.h5`) and subdirectory layouts
(`production_run/{step,hits,sensor}/`, plus optional `production_run/labl/`).
File names are `{dataset}_{kind}_{suffix}.h5`, the suffix being the batch number
(`0000`) or the `--merge-output` name (e.g. dprod's `jaxtpc_wire_j000000-000000`).

**Format 3** (run_batch on an edep-sim step file) writes `step_deposit/` instead
of `step/`. The viewer then draws the steps of the edep-sim step file (the one
recorded in step_deposit's config, or `--step PATH`) with step_deposit's groups
and charge (shown per group on hover), and the step file's `track_id`:

```bash
python3 viewer/serve_viewer.py chain/2A_jaxtpc_wire/ --step chain/1_edepsim/edepsim_step.h5
```

Compressed output (`--codec`, default blosc-zstd) is read with the blosc, zstd,
lz4 and lzf filters of `h5wasm-plugins`, loaded from the CDN with h5wasm.

### Controls

- **View modes**: HITS (truth segments), SENSOR (raw wire/pixel readout), OPTICAL (light)
- **Color modes**: dE (energy deposit) or categorical (Track, PDG, Ancestor, Interaction — requires labl)
- **Correspondence**: hover 3D segments to highlight 2D pixels (and vice versa)
- **Drift animation**: play/pause animated charge drift toward anodes
- **Volume selection**: view all volumes or a single volume
- **Track filter**: isolate specific tracks by ID or category
- **Double-click**: expand a 2D panel to full size
- **Save/Copy**: download PNG or copy to clipboard (buttons on each panel)
- **Theme**: dark/light mode toggle
- **Settings**: dE emphasis, drift speed, sensor gamma, optical thresholds

## GIF Export

Generates a rotating 3D point cloud GIF cycling through color modes:
Energy Deposit, Track ID, PDG, Ancestor ID, Interaction ID.

For format 3 pass the edep-sim step file, and `--step-deposit` with the JAXTPC
step_deposit file to draw only the steps inside the volumes (`--event` is then
the step_deposit entry). Modes: Energy Deposit and Track ID (the step file's
`track_id`).

The categorical color modes pull labels from the matching `labl/` file
(auto-detected next to the step path). If no labl file is found, only the
Energy Deposit mode is rendered.

### Usage

```bash
# Default: 12s rotation, 30fps, 1440x1440, 100k points
python3 viewer/export_gif.py path/to/sim_step_0000.h5 --event 0

# Custom settings
python3 viewer/export_gif.py path/to/sim_step_0000.h5 \
    --event 0 \
    --duration 6 \
    --fps 30 \
    --size 1080 1080 \
    --dpi 200 \
    --max-points 80000 \
    --output my_event.gif

# Single volume, light background
python3 viewer/export_gif.py path/to/sim_step_0000.h5 -e 0 -v 0 --light

# MP4 output (requires ffmpeg)
python3 viewer/export_gif.py path/to/sim_step_0000.h5 -e 0 -o event.mp4
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--event, -e` | 0 | Event index |
| `--volume, -v` | all | Volume index (omit for all) |
| `--output, -o` | `jaxtpc_3d.gif` | Output file (.gif, .mp4, .webm) |
| `--duration` | 12.0 | Seconds per full rotation |
| `--rotations` | 1 | Number of 360 rotations |
| `--fps` | 30 | Frames per second |
| `--max-points` | 100000 | Max segments to render |
| `--dpi` | 200 | Render resolution (affects point size) |
| `--size` | 1440 1440 | Output pixel dimensions |
| `--emph-pow` | 5.0 | dE emphasis power (steepness) |
| `--emph-amt` | 0.75 | dE emphasis amount (0=uniform, 1=full) |
| `--light` | off | Light background mode |
| `--labl` | auto | Override labl path (auto-detected sibling by default) |
| `--step-deposit` | none | Format 3: step_deposit file selecting the steps of each volume |

### Performance

Render time scales with `--max-points` (not resolution). At 100k points:
~1.8s/frame, so a 12s/30fps GIF takes ~11 minutes.

## Dependencies

**Interactive viewer** (browser): no installation needed (loads h5wasm from CDN).

**GIF export** (Python): `numpy`, `h5py`, `matplotlib`, `Pillow` (all standard scientific Python).
