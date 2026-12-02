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

- the three output files exist under `/tmp/smoke/{sensor,hits,step_deposit}/`,
- `logs/summary_smoke.txt` reports `events_processed=5 events_skipped=0`,
- `logs/overflow_events_smoke.csv` has only its header row.

If events were skipped, the CSV names the overflow type — re-tune the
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

## Overflow logging

Events larger than the config was tuned for do not crash the run — the driver
catches the `RuntimeError`, classifies it (`total_pad_overflow`,
`maxg_overflow`, `max_keys_overflow`, `max_buckets_overflow`, or
`runtime_error`), logs one row to `{outdir}/logs/overflow_events_{NAME}.csv`,
and continues. The output files have no entry for a skipped event (its entry
number is left out). `{outdir}/logs/summary_{NAME}.txt` has the tally.

```bash
# Count skipped events by type across all outputs
awk -F, 'NR>1 {print $7}' <outdir>/logs/overflow_events_*.csv | sort | uniq -c
```

If overflows are common, re-profile with a larger probe and re-tune the
[capacities](../concepts/capacities.md), or (for `maxg`) enable
[tiered routing](batch.md#tiered-routing-optional).

## See also

- [Batch pipeline](batch.md) — the driver, its flags, and the save architecture.
- [Capacities & overflow](../concepts/capacities.md) — sizing and failure modes.
- [Data formats](data-formats.md) — the output files.
