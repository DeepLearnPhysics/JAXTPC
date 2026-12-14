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

Serves one `run_batch` output (the `sensor`, `hits`, `step_deposit` and `corr`
files) and the edep-sim step and mctruth files it was made from, and opens a browser-based viewer
with 3D step display, 2D wire/pixel sensor panels, correspondence highlighting,
drift animation and the group charge on hover.

### Usage

```bash
# One run in the directory: open the browser
python3 viewer/serve_viewer.py production_run/ --open

# Several runs: pick one by dataset; another port
python3 viewer/serve_viewer.py production_run/ --dataset sim_wire --port 9000

# Step files not at the paths recorded in the run (in input order)
python3 viewer/serve_viewer.py production_run/ --step job0_step.h5 job1_step.h5
```

Files are `{dataset}_{role}_{name}.h5` (`name` = `--merge-output`), flat or in
`sensor/`, `hits/`, `step_deposit/`, `corr/` subdirectories. The step files are the
ones in step_deposit's `config/source_files` (or `--step`); each entry's steps are
entry `source_event_idx` of step file `source_index`, their track ids (truth) in the
mctruth file beside each step file. The hits groups are linked to the steps
through corr. An optional GOOP optical file,
`{dataset}_sensor_optical_{name}.h5`, adds the OPTICAL view.

Compressed output (`--codec`, default blosc-zstd) is read with the blosc, zstd,
lz4 and lzf filters of `h5wasm-plugins`, loaded from the CDN with h5wasm.

### Controls

- **View modes**: HITS (truth steps), SENSOR (raw wire/pixel readout), OPTICAL (light)
- **Color modes**: dE (energy deposit)
- **Correspondence**: hover 3D steps to highlight 2D cells (and vice versa)
- **Drift animation**: play/pause animated charge drift toward anodes
- **Volume selection**: view all volumes or a single volume
- **Double-click**: expand a 2D panel to full size
- **Save/Copy**: download PNG or copy to clipboard (buttons on each panel)
- **Theme**: dark/light mode toggle
- **Settings**: dE emphasis, drift speed, sensor gamma, optical thresholds

## GIF Export

Generates a rotating 3D point cloud GIF of the steps of one entry, cycling
through the color modes Energy Deposit and Track ID (`track_id` from the mctruth file).
It reads a step_deposit file and the step files it names (or `--step`).

### Usage

```bash
# Default: 12s rotation, 30fps, 1440x1440, 100k points
python3 viewer/export_gif.py out/step_deposit/sim_step_deposit_X.h5 --event 0

# Custom settings
python3 viewer/export_gif.py out/step_deposit/sim_step_deposit_X.h5 \
    --event 0 \
    --duration 6 \
    --fps 30 \
    --size 1080 1080 \
    --dpi 200 \
    --max-points 80000 \
    --output my_event.gif

# Single volume, light background
python3 viewer/export_gif.py sim_step_deposit_X.h5 -e 0 -v 0 --light

# MP4 output (requires ffmpeg)
python3 viewer/export_gif.py sim_step_deposit_X.h5 -e 0 -o event.mp4
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `step_deposit` | *(required)* | A `*_step_deposit_*.h5` file |
| `--event, -e` | 0 | Entry of the step_deposit file |
| `--step` | config | The run's step files, in input order |
| `--volume, -v` | all | Volume index (omit for all) |
| `--output, -o` | `jaxtpc_3d.gif` | Output file (.gif, .mp4, .webm) |
| `--duration` | 12.0 | Seconds per full rotation |
| `--rotations` | 1 | Number of 360 rotations |
| `--fps` | 30 | Frames per second |
| `--max-points` | 100000 | Max steps to render |
| `--dpi` | 200 | Render resolution (affects point size) |
| `--size` | 1440 1440 | Output pixel dimensions |
| `--emph-pow` | 5.0 | dE emphasis power (steepness) |
| `--emph-amt` | 0.75 | dE emphasis amount (0=uniform, 1=full) |
| `--light` | off | Light background mode |

### Performance

Render time scales with `--max-points` (not resolution). At 100k points:
~1.8s/frame, so a 12s/30fps GIF takes ~11 minutes.

## Dependencies

**Interactive viewer** (browser): no installation needed (loads h5wasm and
h5wasm-plugins from the CDN). The server needs `h5py`.

**GIF export** (Python): `numpy`, `h5py`, `hdf5plugin`, `matplotlib`, `Pillow`;
`ffmpeg` for .mp4/.webm.
