# Production data formats

The batch pipeline (`production/run_batch.py`) reads edep-sim **step files** and
writes structured HDF5 that is the interface for downstream labelling and ML
training. This page is the reference for the on-disk schema, the encodings and
the compression codecs (`config.attrs['format_version'] == 3`).

## Files

Per job, edep-sim writes a **step** file (the Geant4 steps) and an **mctruth**
file (particles, labels' inputs). JAXTPC reads the step file(s) and writes, for
the events of all its inputs in input order (`--merge-output NAME`):

```text
{outdir}/sensor/{dataset}_sensor_{NAME}.h5
{outdir}/hits/{dataset}_hits_{NAME}.h5
{outdir}/step_deposit/{dataset}_step_deposit_{NAME}.h5
```

| File | Contents |
|---|---|
| **step** (input, edep-sim) | per event the steps, flat, track by track: `positions` (float32 mm), `t`, `de`, `dx`, `theta`, `phi`, `p`, `track_id` |
| **sensor** | sparse thresholded readout after the full detector simulation, delta-encoded |
| **hits** | per plane, the cells of each step group and the group's charge there |
| **step_deposit** | per volume, the step rows inside it, their charge and photons, the groups and the readout-window bits |

Labels are written by pysupera from mctruth, step, step_deposit and hits.

Every event is an `entry_{NNNNNN}` group, split by volume into `volume_{v}`
subgroups. Wire planes are labelled `U`/`V`/`Y`; pixel volumes have a single
`Pixel` plane.

!!! info "Entries and event identity"
    `NNNNNN` is only the entry's position in the file (0-based, input order; an
    event skipped for exceeding a capacity leaves a gap, listed in `skipped/`). **What** the event is lives
    in the entry's attributes, the same in the sensor, hits and step_deposit files:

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
    sensor, hits and step_deposit files, zero-length when nothing was skipped.
    Its datasets have one row per skipped event, in ascending `entry`:

    | dataset | dtype | meaning |
    |---|---|---|
    | `entry` | int64 | the entry number left absent |
    | `event_id` | int64 | the `event_id` the entry would have carried |
    | `job_id`, `job_event` | int64 | from `/dprod/events`; -1 for inputs without it |
    | `reason` | str (UTF-8) | `total_pad_overflow`, `maxg_overflow`, `max_keys_overflow` or `max_buckets_overflow` |
    | `detail` | str (UTF-8) | the error message, at most 500 characters |

!!! info "Each file carries the same `/config` group"
    `config` has the same settings in every file, plus `role` (`sensor`, `hits`
    or `step_deposit`): `format_version`, `dataset_name`, `n_events`,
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
steps of one track, a new group where two steps are more than `--gap-threshold`
mm apart (`tools/loader.py:compute_group_ids`), numbered from 1 in each volume.
In a volume's rows the groups are consecutive runs, stored in `step_deposit` as
`group_runs`; `hits` uses the same ids.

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

Every volume/plane group carries all of its datasets and attrs, in sensor, hits
and step_deposit alike: a plane with no cell has them zero-length (`P = 0`), with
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
    group_ids            (G,) int32   groups on this plane (1-based, as step_deposit)
    group_sizes          (G,) uint16  entries per group; group i's are consecutive
    group_center_<axis>  (G,) int16   reference cell of each group (its largest entry)
    offset_<axis>        (E,) int8/int16  cell = center of its group + offset
    charge               (E,) int32   times its scale_factor attribute
                                      (hits_threshold / 16); units attribute:
                                      electron (wire), electron/us (pixel)
    attrs: n_entries
```

Axes are `wire`, `time` (wire) or `py`, `pz`, `time` (pixel).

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
inside the volume, in step-file order; steps outside every volume are not in
`step_deposit`.

```text
/entry_{NNNNNN}/volume_{v}/
    step_index  (N,) uint32   step-file row of each step, as differences (cumsum)
    charge      (N,) float32  electrons after recombination, before drift
    photons     (N,) float32  scintillation photons
    group_runs  (R,) uint16   group g is run g-1 of consecutive rows
    in_window   (N,) uint8    bit p set when the step's charge reaches plane p
                              inside the readout window
    attrs: n_steps
```

## Load recipes

`production/load.py` reads these files (entry `i`):

```python
from production.load import (output_paths, load_event_sensor, load_event_steps,
                             load_hits, group_tracks)

paths = output_paths(outdir, dataset, name)          # {sensor, hits, step_deposit}
signals, attrs, pedestals = load_event_sensor(paths['sensor'], i, as_sparse=True)
steps = load_event_steps(paths['step_deposit'], i)   # per volume: the step file's
                                                     # columns + charge, photons, group, in_window
hits = load_hits(paths['hits'], i)                   # {(volume, plane): coords, group, charge}
g2t = group_tracks(steps)                            # per volume: track of each group
```

`load_event_steps` finds the step event through `source_index` and
`source_event_idx` (the step files are `config/source_files`, or pass
`step_files`). `load_step(step_path, j)` reads step-file event `j`,
`load_step_deposit(path, i)` the step_deposit entry alone.

## See also

- [Capacities & overflow](../concepts/capacities.md) — the array budgets these
  files' sizes depend on, and how the sim fails when they are exceeded.
- [Units](../physics/units.md) — ENC (wire) vs the pixel value unit, and which
  threshold is in which unit.
- [Track-hits](../truth/track-hits.md) — the group correspondence written into
  the hits file.
- [Profiler](profiler.md) — sizing `total_pad`/`max_keys`/`maxg` and the
  `threshold_adc`/`hits_threshold` cutoffs used above.
