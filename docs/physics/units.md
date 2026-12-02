# Units convention: ENC, ADC and the pixel value unit

The wire and pixel paths use **different unit conventions at the hits stage**.
This is intentional, and it is the single most common source of confusion.

| Readout | Kernel | Hits stage | Sensor signal | Pipeline |
|---|---|---|---|---|
| **Wire** | dimensionless e⁻-impulse fraction | **ENC** (electrons) | **ADC** (12-bit, post-digitize) | response (ENC) → electronics → noise → digitize → ADC |
| **Pixel** | induced current per drift electron | **electron/µs** | **electron/µs** (stored as int32; no digitize) | response → done (signal and hits from one pass) |

**Why they differ:** the wire path applies the field response *before*
electronics, so its kernel is a dimensionless field-impulse fraction and the
intermediate hits are in electrons (ENC). The pixel kernel (`config/pixel_response.npz`)
is the current a drift electron induces on the pixels, so the pixel hits and
sensor signal are the mean induced current over each tick, in electron/µs; there
is no digitize step. Production output records this unit in the config
attributes `pixel_units` and `pixel_units_per_electron_full_collection` (what one
fully collected electron gives, summed over its ticks), from
`tools/kernels.py:pixel_response_units`.

## Thresholds mean different things per readout

The same threshold field carries different units depending on readout. This is
the part that bites:

| Threshold | Wire | Pixel | Where applied |
|---|---|---|---|
| `inter_thresh` | ENC | electron/µs | in-JIT box compaction / merge pruning (`track_hits.py`) |
| `hits_threshold` | ENC | electron/µs | host, `production/save.py:select_hits` (pixel: gated on the sensor cells, see [data formats](../production/data-formats.md#hits)); also the stored charge unit, `hits_threshold/16` |
| `threshold_adc` | ADC | electron/µs | host, `to_sparse` (sensor only, `tools/output.py`) |

So when you set a threshold, ask **which readout** and **which stage** — an
`inter_thresh` of `1.0` means 1 electron for wire but 1 electron/µs for pixel.

## Wire kernel NPZ caveat

`tools/responses/{U,V,Y}_plane_kernel.npz` carry `units = 'ADC_per_electron'`
metadata plus an `adc_per_electron ≈ 0.005` field. **In this pipeline the kernel
values are treated as a dimensionless field-impulse contribution**
(`intensity (electrons) × kernel → ENC`). The `adc_per_electron` /
`electrons_per_adc` metadata is *not* consumed in the JIT path — it's
informational, reflecting the kernel's first-principles calibration source. The
"ADC" produced by `_digitize_signal` is just the quantization step (round +
pedestal + clip) applied to values the electronics chain has already shaped to
ADC scale.

## Practical guidance

- Reading wire hits? They're **electrons**. Reading pixel hits or sensor? They're **electron/µs** (mean induced current per tick).
- Converting electrons ↔ ADC for wire sensor output uses `cfg.electrons_per_adc`.
- When in doubt, print the magnitudes: wire ENC values are in the hundreds–
  thousands of electrons; pixel values are induced currents in electron/µs.
