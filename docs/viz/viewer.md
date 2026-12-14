# Interactive viewer & GIF export

Two tools render **production output** (the `sensor` / `hits` / `step_deposit`
/ `corr` HDF5 files of one run, with the edep-sim step and mctruth files it read) without re-running
the simulation:

- **`jaxtpc-viewer`** (`viewer/serve_viewer.py`) — a local HTTP server that
  streams the HDF5 files to a browser-based 3D/2D viewer.
- **`jaxtpc-export-gif`** (`viewer/export_gif.py`) — a standalone renderer that
  writes a rotating 3D GIF or MP4 of one entry.

Both are installed as console scripts by `pip install -e .`; you can equally run
`python3 viewer/serve_viewer.py …` / `python3 viewer/export_gif.py …`.

## Interactive viewer

`jaxtpc-viewer` serves a production run and opens a browser viewer with a 3D
step display, 2D wire/pixel sensor panels, correspondence highlighting (the
groups of step_deposit, and of hits through corr), drift animation, and the group charge on hover.

```bash
# One run in the directory: open the browser
jaxtpc-viewer production_run/ --open

# Several runs: pick one by dataset; another port
jaxtpc-viewer production_run/ --dataset sim_wire --port 9000

# Step files not at the paths recorded in the run (in input order)
jaxtpc-viewer production_run/ --step job0_step.h5 job1_step.h5
```

The viewer reads HDF5 over **HTTP byte-range** requests (it never uploads whole
files), so large files load incrementally.

### Layout

Files are `{dataset}_{role}_{name}.h5` (`name` = `run_batch --merge-output`),
flat or in `sensor/`, `hits/`, `step_deposit/`, `corr/` subdirectories; the
directory (or `--dataset`) must select exactly one run with all four. The step
files are the ones in step_deposit's `config/source_files` (or `--step`, in the
same order); each entry's steps are entry `source_event_idx` of step file
`source_index`, and their track ids are in the mctruth file beside each. An
optional GOOP optical file, `{dataset}_sensor_optical_{name}.h5`, adds the
OPTICAL view. Grid, anode, drift direction and velocity come from the files'
config.

### Options

| Flag | Short | Default | Description |
|---|---|---|---|
| `data_dir` | — | *(required)* | Directory of production HDF5 files |
| `--dataset` | `-d` | — | Dataset name (when the directory has several runs) |
| `--step` | — | config | The run's step files, in input order |
| `--port` | `-p` | `8765` | Server port |
| `--open` | `-o` | off | Open the browser automatically |

The server binds to `127.0.0.1` (localhost only) and prints the URL
(`http://127.0.0.1:<port>/`); press `Ctrl+C` to stop it.

### Controls

- **View modes:** HITS (truth steps), SENSOR (raw wire/pixel readout),
  OPTICAL (light).
- **Color modes:** dE (energy deposit). The files carry no per-track labels
  (pysupera writes them), so the categorical modes are hidden.
- **Correspondence:** hover a 3D step to highlight the matching 2D cells, and
  vice versa.
- **Drift animation:** play/pause animated charge drift toward the anodes.
- **Volume selection:** all volumes or a single volume.
- **Double-click** a 2D panel to expand it to full size.
- **Save / Copy:** download a panel as PNG or copy it to the clipboard.
- **Theme:** dark / light toggle.
- **Settings:** dE emphasis, drift speed, sensor gamma, optical thresholds.

!!! note "No install needed in the browser"
    The frontend loads `h5wasm` and `h5wasm-plugins` (blosc, zstd, lz4, lzf
    filters for the `--codec` output) from a CDN.

## GIF export

`jaxtpc-export-gif` reads a **step_deposit** file and the step files it names
and renders the steps inside the volumes as a rotating 3D point cloud with
Matplotlib, cycling through the color modes **Energy Deposit → Track ID**
(`track_id` from the mctruth file beside each step file).

```bash
# Default: 12s rotation, 30fps, 1440x1440, 100k points
jaxtpc-export-gif out/step_deposit/sim_step_deposit_X.h5 --event 0

# Custom settings
jaxtpc-export-gif sim_step_deposit_X.h5 \
    --event 0 --duration 6 --fps 30 \
    --size 1080 1080 --dpi 200 --max-points 80000 \
    --output my_event.gif

# Single volume, light background
jaxtpc-export-gif sim_step_deposit_X.h5 -e 0 -v 0 --light

# MP4 output (requires ffmpeg)
jaxtpc-export-gif sim_step_deposit_X.h5 -e 0 -o event.mp4
```

### Options

| Flag | Short | Default | Description |
|---|---|---|---|
| `step_deposit` | — | *(required)* | Path to a `*_step_deposit_*.h5` file |
| `--event` | `-e` | `0` | Entry of the step_deposit file |
| `--step` | — | config | The run's step files, in input order |
| `--volume` | `-v` | all | Volume index (omit for all volumes) |
| `--output` | `-o` | `jaxtpc_3d.gif` | Output file (`.gif`, `.mp4`, `.webm`) |
| `--max-points` | — | `100000` | Max steps to render (subsampled, keeping high-dE) |
| `--fps` | — | `30` | Frames per second |
| `--duration` | — | `12.0` | Seconds per full rotation |
| `--rotations` | — | `1` | Number of full 360° rotations |
| `--dpi` | — | `200` | Render resolution (also affects point size) |
| `--size` | — | `1440 1440` | Frame size in pixels (`W H`) |
| `--emph-pow` | — | `5.0` | dE emphasis power (steepness) |
| `--emph-amt` | — | `0.75` | dE emphasis amount (`0`=uniform, `1`=full) |
| `--light` | — | off | Light background |

Output format is chosen from the `--output` extension. `.mp4`/`.webm` use
Matplotlib's `FFMpegWriter` and need **ffmpeg** on the `PATH`.

!!! tip "Render cost scales with points, not resolution"
    Frame time is driven by `--max-points`, not `--size`/`--dpi`. At the default
    100k points expect roughly a couple of seconds per frame, so a 12s / 30fps
    GIF (~360 frames) takes several minutes. Drop `--max-points` for quick
    previews. A progress bar with an ETA prints while rendering.

## Dependencies

- **Interactive viewer:** nothing extra on the Python side beyond the server; the
  browser loads `h5wasm` from a CDN.
- **GIF export:** `numpy`, `h5py`, `matplotlib`, `Pillow` (all standard). MP4
  output additionally needs `ffmpeg`. `hdf5plugin` reads the default
  `blosc-zstd` output.
