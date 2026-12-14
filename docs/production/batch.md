# Batch pipeline

`production/run_batch.py` is the batch driver: it reads edep-sim step files,
runs the GPU simulation event by event, and writes the sensor, hits and
step_deposit files described in [data formats](data-formats.md). It is built for throughput —
loading, simulating, and saving all overlap across threads so the GPU stays
busy.

The pipeline is installed as a console script, so these two invocations are
equivalent:

```bash
jaxtpc-batch --data step.h5 --merge-output run0 --events 100 --hits-threshold 10 --dataset myrun --outdir output/
python3 production/run_batch.py --data step.h5 --merge-output run0 --events 100 --hits-threshold 10 --dataset myrun --outdir output/
```

Run from the repository root (the script inserts the repo root on `sys.path`
so `tools/` and `production/` import cleanly).

## The recommended workflow

Sizing the simulator by hand is error-prone: `total_pad`, `max_keys`, the
`fori_loop` chunk sizes, and the box `maxg` all have to be large enough for the
densest event in the dataset or that event is skipped
(see [capacities](../concepts/capacities.md)). The profiler measures the data
and emits a config so you don't have to guess:

```bash
# 1. Profile the data (CPU scan + a short GPU probe) → a production config YAML
python3 -m profiler.setup_production \
    --data step.h5 \
    --config config/cubic_wireplane_config.yaml \
    -o config/production_cubic_wireplane_config.yaml

# 2. Run the batch with that config
jaxtpc-batch \
    --data step.h5 --merge-output run0 \
    --config config/cubic_wireplane_config.yaml \
    --production-config config/production_cubic_wireplane_config.yaml \
    --dataset myrun --outdir output/
```

`--production-config` fills every capacity/threshold field that you did **not**
pass explicitly on the CLI. Precedence is: **explicit CLI flag > production
config > argparse default** — so you can load a config and still override one
knob for an experiment. The config's `detector_config` must be the `--config`
file, and any key the driver does not know is an error. See
[the profiler page](profiler.md) for what each script measures.

## CLI flags

The flags below are the ones that matter for a production run. Run
`jaxtpc-batch --help` for the complete list.

### Input, output, selection

| Flag | Default | Meaning |
|---|---|---|
| `--data` | required | Input step file(s), directory(ies), or glob(s), processed in order into one output file set. |
| `--merge-output` | required | Output name: `{outdir}/{role}/{dataset}_{role}_NAME.h5`. |
| `--config` | `config/cubic_wireplane_config.yaml` | Detector geometry/physics YAML. |
| `--production-config` | none | Load profiler-tuned capacities + thresholds. |
| `--dataset` | `sim` | Filename prefix for all output files. |
| `--outdir` | `.` | Output root; `sensor/`, `hits/`, `step_deposit/`, `corr/`, `logs/` subdirs are created under it. |
| `--events` | all | Cap the number of events per input file. |
| `--event-id-offset` | 0 | Inputs without `/dprod/events`: added to the running entry index to make `event_id`. |
| `--production-version` | none | Recorded in the output config. |
| `--codec` | `blosc-zstd` | Output compression codec (see note below). |

### Physics toggles

The defaults are: intrinsic noise **off**, coherent noise **off**, electronics
**off**, digitization **on**. Track hits always run (they make the hits file).

| Flag | Effect |
|---|---|
| `--intrinsic` | Enable intrinsic (electronics ENC) noise. |
| `--coherent` | Enable coherent, per-group noise (numpy, off-JIT). |
| `--electronics` | Enable the RC⊗RC electronics response. |
| `--no-digitize` | Disable ADC digitization (sensor `values` stay `float32` ADC). |
| `--sce PATH` | Apply space-charge E-field distortions from an SCE map. |

### Capacities & thresholds

Prefer setting these through `--production-config`. See
[capacities](../concepts/capacities.md) for the overflow semantics.

| Flag | Default | Meaning |
|---|---|---|
| `--total-pad` | 500,000 | Max deposits per volume (sets the compiled shape). |
| `--response-chunk` | 50,000 | Deposits per response `fori_loop` batch; must divide `total-pad`. |
| `--hits-chunk` | 25,000 | Deposits per track-hits `fori_loop` batch; must divide `total-pad`. |
| `--max-keys` | 4,000,000 | Track-hits cell budget per plane. |
| `--maxg` | 200,000 | Box path: group-bucket capacity per event-volume. |
| `--maxg-medium` | none | Enable tiered routing (see below). |
| `--inter-thresh` | 1.0 | In-JIT track-hits pruning threshold. Units: ENC (wire) / pixel value unit (pixel). |
| `--hits-threshold` | required | Charge cut for hits entries (production-config key `hits_threshold`); also sets the stored charge unit, `hits_threshold / 16`. See [which entries are stored](data-formats.md#hits). |
| `--threshold-adc` | 2.0 | Sparse sensor threshold (ADC for wire, pixel value unit for pixel). |
| `--bucketed` | off | Wire-only bucketed accumulation (memory saver). |
| `--max-buckets` | 1,000 | Active buckets per plane in bucketed mode. |

!!! note "Units differ by readout"
    `--inter-thresh` and `--hits-threshold` mean **ENC (electrons)** for wire
    readout and the **pixel value unit** (mean induced current, electron/µs;
    config `pixel_units`) for pixel readout — the wire kernel is a dimensionless
    field-impulse fraction applied before electronics, while the pixel kernel
    gives the induced current. See [units](../physics/units.md).

### Threading

| Flag | Default | Meaning |
|---|---|---|
| `--workers` | 2 | Save worker threads (0 = serial save on the main thread). |
| `--read-workers` | 1 | Parallel reader/prefetch threads. |

Running many processes is covered on the [scaling page](scaling.md).

!!! note "Output codec"
    All datasets are compressed with `--codec` (default `blosc-zstd`, which is
    smaller than gzip **and** faster to read/write). **Reading any non-gzip
    output requires `import hdf5plugin`** — `production/load.py` registers it
    automatically, but ad-hoc `h5py` readers must import it themselves. A
    missing `hdf5plugin` makes the writer raise rather than silently fall back.

## What happens per event

For each event the driver:

1. **Loads** the event's steps and builds a padded, grouped `DepositData`
   (steps split into volumes, grouped into runs of `--group-size` consecutive
   steps per track, split on spatial gaps of `--gap-threshold` mm).
2. **Simulates** the detector response on the GPU via
   `DetectorSimulator.process_event` — recombination, drift + lifetime
   attenuation, diffusion-convolved wire/pixel response, and (optionally)
   electronics, noise, digitization, and track-hit correspondence.
3. **Saves** one entry to each of `sensor/`, `hits/`, `step_deposit/` and
   `corr/`, with the sparse conversion, hits encoding and the format-4 numbering
   (step_deposit order, plane-local hits) done off the main thread.

## Threaded save architecture

The driver runs three roles concurrently so the GPU is the only bottleneck:

```text
Reader threads  →  Main thread          →  Save workers
(prefetch load)    (dispatch GPU sim)      (to_sparse + hits encode + HDF5 write)

read_q ──▶ main loop ──▶ save_queue ──▶ worker 1 ─┐
                                    └─▶ worker 2 ─┤─▶ HDF5 (per-file locks)
                                    └─▶ worker N ─┘
```

- **Reader prefetch.** `--read-workers` reader threads, each with its own HDF5
  handle, load and *group* events round-robin into a bounded `read_q` while the
  GPU runs. Grouping (`build_deposit_data`) is numpy and releases the GIL, so
  extra readers keep the main loop from going load-bound on dense events.
- **Main dispatch.** The main loop pulls the next prefetched `DepositData`,
  calls `process_event`, and `block_until_ready`s the result (per-event GPU
  sync) before handing the *raw device result* to a save worker via a bounded
  `save_queue`. The expensive host pull (`to_sparse`) happens on the worker,
  not the main thread.
- **Save workers.** `--workers` threads pull from `save_queue`, run
  `to_sparse` + hits encoding (numpy, GIL-free — these parallelize), and write
  the HDF5. Each output file has its own lock, so one worker can write the
  sensor file while another writes hits, step_deposit or corr. Every worker takes
  the locks in the same order (sensor → hits → step_deposit → corr) and holds at most
  one at a time, so there is no deadlock.

!!! tip "Diagnose the pipeline"
    Set `JAXTPC_PROFILE_SAVE=1` to print per-worker phase timings (post/encode/
    lockwait/write-sensor/write-hits/write-step_deposit) — together with the
    per-event `wait`/`sim`/`save` line this tells you whether you are sim-bound,
    load-bound, or save-bound.

## Tiered routing (optional)

Simulation cost grows with the box capacity `maxg`, so sizing a single `maxg`
for the densest tail event makes every small event pay the tail's price.
`--maxg-medium` builds **two** simulators — a faster *medium* tier at
`--maxg-medium` and a *high* tier at `--maxg` — and routes each event by its
**exact** group count (known for free on the host after load):

```python
max_ng = max(len(g2t) for g2t in deposits.group_to_track)
active_sim = sim_high if max_ng > maxg_medium else sim_medium
```

Only events whose largest volume exceeds `maxg_medium` pay the high-tier cost;
the rest use the medium sim. Both tiers share the GPU sequentially (only one
runs at a time). The profiler sets `maxg` at the p99.95 group count and
`maxg_medium` at the split that minimizes the benchmarked mean time per event.
Tiered routing requires the box track-hits path (the default; disabled by
`--no-box`).

## See also

- [Capacities & overflow](../concepts/capacities.md) — sizing `total_pad`,
  `max_keys`, `maxg`, and the overflow failure modes.
- [Data formats](data-formats.md) — the on-disk sensor/hits/step_deposit schema.
- [Profiler](profiler.md) — how the production config is generated.
- [Scaling](scaling.md) — running many processes, skipped events.
