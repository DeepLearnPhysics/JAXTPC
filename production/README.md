# JAXTPC Production Pipeline

Batch simulation of edep-sim step files in a liquid argon TPC, producing the
sensor, hits and step_deposit files that ML training reads, and the corr file
(truth: which volume group each hits group is) that pysupera and label loaders
read with them.
The schema is in [docs/production/data-formats.md](../docs/production/data-formats.md);
the driver and its flags in [docs/production/batch.md](../docs/production/batch.md).

## Contents

```
production/
├── run_batch.py      # batch driver: step files -> sensor, hits, step_deposit, corr
├── save.py           # HDF5 writers (config, sensor, hits selection + encoding,
│                     #   step_deposit, corr) and the format-4 orders and numbering
├── load.py           # HDF5 readers
├── entries.py        # entry naming + event identity attributes
├── migrate_f3.py     # one-off migration tool: format-3 production -> format 4
└── README.md         # This file
```

## Usage

From the project root:

```bash
python3 production/run_batch.py \
    --data edepsim_j000120-000120_step.h5 ... edepsim_j000124-000124_step.h5 \
    --config config/cubic_wireplane_config.yaml \
    --production-config config/production_cubic_wireplane_config.yaml \
    --dataset sim_wire --outdir output/ \
    --merge-output jaxtpc_wire_j000120-000124
```

writes `output/{sensor,hits,step_deposit,corr}/sim_wire_{role}_jaxtpc_wire_j000120-000124.h5`
with the events of all inputs, in input order. Each entry records which input it
came from (`source_index` into `/config/source_files`, `source_event_idx`).
Inputs written by a dprod production carry `/dprod/events` (`job_id`,
`job_event` and the campaign-unique `event_id` per event); run_batch copies
these into every entry. Inputs without it get `event_id` = running entry index
plus `--event-id-offset`.

### Production config

Instead of setting `--total-pad`, `--response-chunk`, `--max-keys`, etc. by
hand, generate a config with the profiler and load it with
`--production-config`:

```bash
python3 -m profiler.setup_production --data step.h5 --config config/cubic_wireplane_config.yaml
```

```yaml
# config/production_cubic_wireplane_config.yaml
detector_config: config/cubic_wireplane_config.yaml   # must be the --config file
total_pad: 300000
response_chunk: 50000
hits_chunk: 25000
max_keys: 4000000
inter_thresh: 1.0
threshold_adc: 2.0
hits_threshold: 25.0
max_buckets: 1000
```

Explicit CLI flags override the config; unknown keys are an error.

## Pipeline

For each event, `run_batch.py`:

1. **Loads** the event's steps from the step file (positions, energy deposits,
   angles) and their track IDs from the mctruth file beside it, in Geant4 order.
2. **Groups** the steps of each volume into runs of `group_size` consecutive
   steps per track, split on spatial gaps (groups never span volumes).
3. **Simulates** the detector response with `DetectorSimulator` (GPU,
   JIT-compiled): recombination, drift with lifetime attenuation,
   diffusion-convolved wire/pixel response, optional electronics, noise and
   ADC digitization, and the per-group track hits.
4. **Saves** one entry to each file (in worker threads): `sensor/` (sparse
   thresholded readout), `hits/` (per-group charge per cell, selected by
   `save.select_hits`, groups numbered per plane), `step_deposit/` (per-step
   charge, photons, groups, readout-window bits and drift shift, rows in
   step-file order) and
   `corr/` (the volume group of each hits group). No order or id in a file a
   model reads follows the particles; see
   [data-formats](../docs/production/data-formats.md).

## Format-3 data

`python3 -m production.migrate_f3 DATA_IN TASK DATA_OUT` rewrites one task of a
format-3 dprod campaign (edep-sim, JAXTPC and pysupera files) as format 4,
without re-simulating, using the writers' own functions.

## Threading architecture

Reader threads (`--read-workers`) prefetch and group events; the main thread
runs the GPU simulation; save workers (`--workers`, default 2) do the sparse
conversion, hits encoding (numpy, releases the GIL) and HDF5 writes, each file
under its own lock. See [docs/production/batch.md](../docs/production/batch.md#threaded-save-architecture).

## Overflow protection

`total_pad`, `max_keys`, `maxg` and `max_buckets` raise `CapacityOverflow`
(`tools/errors.py`) when an event exceeds them; run_batch skips the event and
lists it in the `skipped` group of every output file (schema in
[data-formats](../docs/production/data-formats.md)). Any other error, in the
simulation, a reader or a save worker, fails the run with a non-zero exit. Use
a profiler-generated `--production-config` to size them.
