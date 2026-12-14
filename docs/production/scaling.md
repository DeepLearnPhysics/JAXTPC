# Running at scale

Once a [batch run](batch.md) works on a handful of events, scaling to a full
dataset means running many independent `run_batch.py` processes. Each process
reads its own list of step files and writes one output file set named by its
`--merge-output`, so processes need no coordination as long as the names
differ. A production system (e.g. dprod) gives each task a few consecutive
jobs' step files and a name derived from them.

## Always smoke-test first

A full run can be hours of GPU time; a mis-sized capacity or a bad path wastes
all of it. Run a few events of one step file first:

```bash
jaxtpc-batch \
    --data one_job_step.h5 --merge-output smoke \
    --config config/detector.yaml \
    --production-config config/production_detector.yaml \
    --outdir /tmp/smoke \
    --events 5
```

Then verify:

- the four output files exist under `/tmp/smoke/{sensor,hits,step_deposit,corr}/`,
- `logs/summary_smoke.txt` reports `events_processed=5 events_skipped=0`,
- the `skipped` group of each output file is empty.

If events were skipped, `skipped/reason` names the overflow type — re-tune the
[capacities](../concepts/capacities.md) before committing to the long run.

## Save workers and the write ceiling

Within one process, saving is offloaded to `--workers` threads (see the
[threaded save architecture](batch.md#threaded-save-architecture)). More
workers help only up to a point: save workers hold GPU-resident results while
pulling them to host, so the worker count is effectively **GPU-memory bound**.
Use `JAXTPC_PROFILE_SAVE=1` to see whether the pipeline is sim-bound,
load-bound, or save-bound before adding workers.

!!! tip "Reader threads too"
    On dense events the per-event load (HDF5 read + grouping) can stall the
    main loop. `--read-workers N` runs N prefetch threads so loading overlaps
    the GPU sim; grouping releases the GIL, so the readers genuinely
    parallelize.

## Skipped events

Events larger than the config was tuned for do not crash the run — the driver
catches the `CapacityOverflow` (reason `total_pad_overflow`, `maxg_overflow`,
`max_keys_overflow` or `max_buckets_overflow`), skips the event and continues;
any other error fails the run. The output files have no entry for a skipped
event (its entry number is left out) and list it in their `skipped` group
([schema](data-formats.md)). `{outdir}/logs/summary_{NAME}.txt` has the tally.

```bash
# Count skipped events by reason across all outputs
python3 -c 'import sys, h5py, collections; print(collections.Counter(
    r for p in sys.argv[1:] for r in h5py.File(p)["skipped/reason"].asstr()[:]))' \
    <outdir>/sensor/*.h5
```

If overflows are common, re-profile with a larger probe and re-tune the
[capacities](../concepts/capacities.md), or (for `maxg`) enable
[tiered routing](batch.md#tiered-routing-optional).

## See also

- [Batch pipeline](batch.md) — the driver, its flags, and the save architecture.
- [Capacities & overflow](../concepts/capacities.md) — sizing and failure modes.
- [Data formats](data-formats.md) — the output files.
