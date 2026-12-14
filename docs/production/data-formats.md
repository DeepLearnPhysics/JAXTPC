# Production data formats

The batch pipeline (`production/run_batch.py`) reads edep-sim **step files** and
writes structured HDF5 that is the interface for downstream labelling and ML
training. This page is the reference for the on-disk schema, the encodings and
the compression codecs (`config.attrs['format_version'] == 4`).

Format 4 keeps the correspondence out of the files a model reads: no row order,
id or column in the step, step_deposit, hits or sensor files says which particle
made a point, and no id is shared between planes or between hits and steps. The
links are in the truth files only (mctruth, corr, the pysupera label). Every
order and id in a model-read file is a function of what that file shows: step
rows are in position order, step_deposit groups are numbered by their first row,
hits blocks by their reference cell.

## Files

Per job, edep-sim (HDF5 `format_version` 4) writes a **step** file (the Geant4
steps, what a model may read) and an **mctruth** file (the truth). JAXTPC reads
the step file(s), with the track ids from the mctruth file beside each
(`X_step.h5` → `X_mctruth.h5`), and writes, for the events of all its inputs in
input order (`--merge-output NAME`):

```text
{outdir}/sensor/{dataset}_sensor_{NAME}.h5
{outdir}/hits/{dataset}_hits_{NAME}.h5
{outdir}/step_deposit/{dataset}_step_deposit_{NAME}.h5
{outdir}/corr/{dataset}_corr_{NAME}.h5
```

| File | Read by a model? | Contents |
|---|---|---|
| **step** (input, edep-sim) | yes | per event the steps, flat, in position order: `positions` (float32 mm), `t`, `de`, `dx`, `theta`, `phi` |
| **mctruth** (input, edep-sim) | no (truth) | particles, primaries, vertices, trajectory points; per step in Geant4 order `steps/track_id`, `steps/p`, `steps/step_row` (its step-file row) and the rest of the step truth |
| **sensor** | yes | sparse thresholded readout after the full detector simulation, delta-encoded |
| **hits** | yes | per plane, the cells of each step group and the group's charge there; groups numbered per plane |
| **step_deposit** | yes | per volume, the step rows inside it, their charge and photons, their group and the readout-window bits |
| **corr** | no (truth) | per plane, the volume group of each hits group |

Labels are written by pysupera from mctruth, step, step_deposit, hits and corr.

Every event is an `entry_{NNNNNN}` group, split by volume into `volume_{v}`
subgroups. Wire planes are labelled `U`/`V`/`Y`; pixel volumes have a single
`Pixel` plane.

!!! info "Entries and event identity"
    `NNNNNN` is only the entry's position in the file (0-based, input order; an
    event skipped for exceeding a capacity leaves a gap, listed in `skipped/`). **What** the event is lives
    in the entry's attributes, the same in the sensor, hits, step_deposit and corr files:

    | attribute | meaning |
    |---|---|
    | `source_index` | which input it came from: index into `/config/source_files` |
    | `source_event_idx` | its entry within that step file |
    | `event_id` | its identifier. For inputs from a dprod production (a step file with `/dprod/events`) this is copied from the input and is **unique within the production campaign**; otherwise the event's running index over all inputs plus `--event-id-offset`. Either every input carries `/dprod/events` or none does |
    | `job_id`, `job_event` | dprod inputs only: the production job that generated the event, and its number within that job |
    | `n_volumes` | number of `volume_{v}` groups |

    See `production/entries.py`. The step event of an entry is entry
    `source_event_idx` of step file `source_files[source_index]`.

!!! info "Skipped events: `/skipped`"
    `run_batch` skips an event only when it raises `CapacityOverflow` (it
    exceeds `total_pad`, `maxg`, `max_keys` or `max_buckets`); any other error
    fails the run. Every file has a `skipped` group, the same rows in the
    sensor, hits, step_deposit and corr files, zero-length when nothing was skipped.
    Its datasets have one row per skipped event, in ascending `entry`:

    | dataset | dtype | meaning |
    |---|---|---|
    | `entry` | int64 | the entry number left absent |
    | `event_id` | int64 | the `event_id` the entry would have carried |
    | `job_id`, `job_event` | int64 | from `/dprod/events`; -1 for inputs without it |
    | `reason` | str (UTF-8) | `total_pad_overflow`, `maxg_overflow`, `max_keys_overflow` or `max_buckets_overflow` |
    | `detail` | str (UTF-8) | the error message, at most 500 characters |

!!! info "Each file carries the same `/config` group"
    `config` has the same settings in every file, plus `role` (`sensor`, `hits`,
    `step_deposit` or `corr`): `format_version`, `dataset_name`, `n_events`,
    `source_files`, the readout window (`num_time_steps`, `time_step_us`,
    `pre_window_us`, `post_window_us`), drift (`velocity_cm_us`, `lifetime_us`,
    `drift_direction` per volume), recombination (`recombination_model` and
    `recomb_*`), the toggles (`include_*`), the thresholds (`threshold_adc`,
    `hits_threshold`, `inter_thresh`), the grouping (`group_size`,
    `gap_threshold_mm`), the detector YAML (`detector_config_yaml`), `n_volumes`,
    `readout_type`, `num_wires` (n_volumes, max_planes), `volume_ranges`
    (n_volumes, 3, 2; mm), provenance (`production_version`, `batch_timestamp`,
    `git_*`) and `input_files/<name>` (path and sha256 of every data file the
    simulator loaded). Wire adds `electrons_per_adc` and, if digitized,
    `pedestals` (n_volumes, max_planes) and `n_bits`; pixel adds `pixel_shape`
    and the pixel value unit (`pixel_units`,
    `pixel_units_per_electron_full_collection`, `pixel_response_src`).

## Groups

The simulation groups the steps per volume: up to `--group-size` consecutive
steps of one track (in Geant4 order, read through mctruth `steps/step_row`), a
new group where two steps are more than `--gap-threshold` mm apart
(`tools/loader.py:compute_group_ids`). The files number them per volume from 1
by their first row in step_deposit (step-file order, i.e. position order;
`production/save.py:step_deposit_order`), not in the simulator's track order.
Group membership is visible in step_deposit by design (a group is a few
consecutive steps of one particle).

The hits file numbers the groups of each plane on its own (block `j` is group
`j`); only the corr file says which volume group a block is, so a model reading
hits cannot tell which blocks of different planes, or which steps, belong
together.

## Noise

Each event's noise key is `fold_in(PRNGKey(--seed), event_id)`, so it does not
depend on the order events are read or on how jobs are merged.

## Compression codecs

All datasets are compressed with the codec set by `production/save.py:set_codec`
(`run_batch --codec`), each dataset as one chunk. The default is **`blosc-zstd`**
(level 4 + byte shuffle): smaller than gzip *and* faster on both read and write.
Alternatives: `blosc-lz4hc` (gzip's size, ~4× faster reads), `blosc-lz4`
(fastest read+write, ~+19% size), `gzip`, `gzip-1`, `lzf`, `lz4`, `zstd`.

!!! warning "Reading non-gzip output requires `import hdf5plugin`"
    The blosc/zstd/lz4 codecs are HDF5 filter plugins. `production/load.py`
    imports `hdf5plugin`; any other `h5py` reader must `import hdf5plugin`
    before opening a file. A missing backend raises on write.

---

## Sensor

Cells whose `|value| >= threshold_adc`, sorted and delta-encoded: the
coordinates are stored as successive differences from a `*_start` attribute,
`coord = coord_start + cumsum(delta_coord)`.

```text
/entry_{NNNNNN}/volume_{v}/{plane}/
    # wire
    delta_wire, delta_time   (P,) int16
    values                   (P,) uint16   raw ADC (pedestal added) if digitized
                             (P,) float32  otherwise
    attrs: wire_start, time_start, n_pixels, pedestal (if digitized)
    # pixel
    delta_py, delta_pz, delta_time  (P,) int16
    values                          (P,) int32   pixel value unit (config pixel_units)
    attrs: py_start, pz_start, time_start, n_pixels
```

Every volume/plane group carries all of its datasets and attrs, in sensor, hits,
step_deposit and corr alike: a plane with no cell has them zero-length (`P = 0`), with
`n_pixels = 0` and every `*_start = 0`.

Digitized wire `values` are raw ADC = pedestal + signal; subtract the plane's
`pedestal`. Pixel `values` are the mean induced current over the tick in
electron/µs (`config.attrs['pixel_units']`); a fully collected electron gives
`pixel_units_per_electron_full_collection` summed over its ticks. See
[units](../physics/units.md).

## Hits

Per plane, the cells of each group and the group's charge there: before the
detector response for wire, the signal itself for pixel (all of a cell's
entries, before selection, sum to its sensor value). Only the selected entries
are stored (below), so the stored entries of a cell do not sum to the sensor.

```text
/entry_{NNNNNN}/volume_{v}/{plane}/
    group_sizes          (G,) uint16  entries per group (block); block j's are consecutive
    group_center_<axis>  (G,) int16   reference cell of each block (its largest entry)
    offset_<axis>        (E,) int8/int16  cell = center of its block + offset
    charge               (E,) int32   times its scale_factor attribute
                                      (hits_threshold / 16); units attribute:
                                      electron (wire), electron/us (pixel)
    attrs: n_entries, n_groups
```

Axes are `wire`, `time` (wire) or `py`, `pz`, `time` (pixel). Block `j` is the
plane's group `j`; the blocks are in the order of `save.block_keys`: the Morton
code of the reference cell, then size, charge sum and largest `|charge|`; blocks
equal in all of these (they look the same) by a random key seeded with
(event_id, volume, plane) (`production/save.py:plane_local_hits`).

**Which entries are stored** (`production/save.py:select_hits`):

- pixel: an entry (group, cell, q) is stored iff its cell is one of the stored
  sensor cells (the sensor's `to_sparse` output, `|value| >= threshold_adc`) and
  `|q| > hits_threshold` or it is the cell's largest-`|q|` entry (ties: the lowest
  group id, the order in which the simulator emits a cell's entries). So no entry
  lies off the sensor, and every sensor cell the simulator emitted an entry for has
  one; the gate is the sensor's cell list, not a second sum of the entries, so the
  two agree at the threshold too.
  `hits_threshold` does not bound every entry. Every entry has `|q| > inter_thresh`,
  and `run_batch` requires `inter_thresh >= hits_threshold / 32`, so a kept entry
  never stores charge 0.
- wire: `|q| > hits_threshold`. Wire entries are charge before the detector
  response and do not sum to the sensor, so they are not gated on it.

## Step deposit

What the simulation adds to the step file, per volume. Rows are the steps
inside the volume, in step-file order (rows ascending); steps outside every
volume are not in `step_deposit`.

```text
/entry_{NNNNNN}/volume_{v}/
    step_index  (N,) uint32   step-file row of each step, as differences (cumsum)
    charge      (N,) float32  electrons after recombination, before drift
    photons     (N,) float32  scintillation photons
    group       (N,) uint8/16/32  the step's volume group, 1..n_groups, numbered
                              by first row (smallest type that holds it)
    in_window   (N,) uint8    bit p set when the step's charge reaches plane p
                              inside the readout window
    drift_shift (N, 3) float32  mm, global axes: where the simulator's drift put
                              the step's charge minus where the nominal drift
                              would; exactly 0 without space charge
    attrs: n_steps, n_groups
```

**Where the readout put a step (the hits' frame).** The hits are in the
*nominal drift frame*: x from the arrival time as if every interaction were at
Geant4 t = 0 and the drift uniform at `config.attrs['velocity_cm_us']`, y and z
where the charge reached the anode. A step at (x, y, z) and time t is there at

```text
apparent = (x - drift_direction * v * t, y, z) + drift_shift
```

with `drift_direction` per volume from `config.attrs`. The first term is the
frame itself; `drift_shift` is what the simulator's drift actually did beyond
it -- with space charge, `-drift_direction * v * (T - T_nominal)` along x (`T`
its drift time to the anode after the map's correction and the clamp at 0) and
its transverse displacement in y, z. It is computed in the simulator from the
same values that place the charge on the readout, so it is not a second model
of the drift; a label point (a particle's first or last point, a vertex) is put
in the hits' frame with the drift shift of the charge it belongs to.
`production.load.load_event_steps` returns it per step as `apparent_mm`.
Measured on 100 doraemon events (pixel, 4.32 mm pitch, no space charge;
158,866 particle first and last points): the nearest hit of the particle's own
instance is a median 1.7 mm and at most 3.5 mm away, i.e. within the pixel
the point falls in.

## Corr (truth)

The one link between hits and steps, and between planes. Not an input for a
model; pysupera and label loaders read it.

```text
/entry_{NNNNNN}/volume_{v}/{plane}/
    group       (G,) uint8/16/32  volume group (as in step_deposit) of hits block j
```

with the same `config` (role `corr`), `skipped` and entry attributes as the other
files.

## Load recipes

`production/load.py` reads these files (entry `i`):

```python
from production.load import (output_paths, load_event_sensor, load_event_steps,
                             load_hits, group_tracks)

paths = output_paths(outdir, dataset, name)          # {sensor, hits, step_deposit, corr}
signals, attrs, pedestals = load_event_sensor(paths['sensor'], i, as_sparse=True)
steps = load_event_steps(paths['step_deposit'], i)   # per volume: the step file's columns,
                                                     # track_id (mctruth), charge, photons,
                                                     # group, in_window, drift_shift,
                                                     # apparent_mm
hits = load_hits(paths['hits'], i, paths['corr'])    # {(volume, plane): coords, plane_group,
                                                     # group (from corr), charge}
g2t = group_tracks(steps)                            # per volume: track of each group
```

`load_event_steps` finds the step event through `source_index` and
`source_event_idx` (the step files are `config/source_files`, or pass
`step_files`). `load_step(step_path, j)` reads step-file event `j`,
`load_step_deposit(path, i)` the step_deposit entry alone.

## Format 3

Format 3 (step files track by track with `track_id` and `p`, step_deposit
`group_runs`, hits `group_ids` shared by the planes and with step_deposit) is no
longer read. `python3 -m production.migrate_f3 DATA_IN TASK DATA_OUT` rewrites a
format-3 dprod task (edep-sim, JAXTPC and pysupera files) into format 4 without
re-simulating.

## See also

- [Capacities & overflow](../concepts/capacities.md) — the array budgets these
  files' sizes depend on, and how the sim fails when they are exceeded.
- [Units](../physics/units.md) — ENC (wire) vs the pixel value unit, and which
  threshold is in which unit.
- [Track-hits](../truth/track-hits.md) — the group correspondence written into
  the hits file.
- [Profiler](profiler.md) — sizing `total_pad`/`max_keys`/`maxg` and the
  `threshold_adc`/`hits_threshold` cutoffs used above.
