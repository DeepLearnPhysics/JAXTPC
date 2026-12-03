# Gauss-Newton fitting hooks

On the [differentiable path](overview.md) (`differentiable=True, n_segments=N`, wire readout), the
wire signal of `forward_segments` is a scatter-add of one response patch per deposit. Every fit
parameter (track geometry, charges, the [SCE map](../physics/sce.md), `SimParams` scalars) reaches
the patch through four per-deposit inputs (drift distance, wire and time offsets, intensity),
so the Jacobian factorises through them instead of one full-plane forward per parameter. The
exception is the diffusion coefficients: `response_patch(p, ...)` builds the diffusion table from
`p` itself, so they also enter the patch directly (differentiate `response_patch` in `p` for them).

```python
L = sim.forward_segments_local(p, positions_mm, de, dx)   # per (volume, plane), as forward_segments
wi, ti, drift, w_off, t_off, inten = L[k]
C = sim.response_patch(p, k, drift, w_off, t_off)         # (N, kW, kH), unit intensity
m = sim.patch_meta[k]
S_k = accumulate_response_signals(wi, ti, inten, C, m.num_wires, m.num_time, m.kW, m.kH,
                                  m.wire_zero_bin, m.time_zero_bin)   # tools.wires; == forward_segments(...)[k]
```

`segment_mask_margin_cm=m` (constructor, single-volume detectors) keeps deposits up to `m` cm
outside the volume's x range, for apparent positions just past the anode or cathode; a deposit
past the anode is rendered at the anode. The segment forwards carry no track angles
(theta = phi = 0, a track along z), so `forward_segments_local` refuses EMB recombination;
`forward_segments` evaluates EMB's angular term for that fixed direction and warns once.

The in-repo user is the [SCE calibration](sce-calibration.md) (`calib/banded_gn.py`: the
track-band loss and normal equations built on these hooks).
