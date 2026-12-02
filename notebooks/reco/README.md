# Reconstruction — closure methods

Reconstruction in JAXTPC **is** the closure methods in [`examples/`](../../examples):
differentiable optimization of an event's parameters through the simulator until
the simulated readout matches the observed (truth) readout. They all share the
same machinery — `DetectorSimulator(differentiable=True).forward_segments(...)`
as the forward, the **Sobolev geomean-log1p loss** (`tools/losses.py`,
`sobolev_loss_geomean_log1p` + `make_sobolev_weight`), and Adam — differing in
*what* is optimized.

| Notebook | Based on | Optimizes | Status |
|---|---|---|---|
| `segments_closure.ipynb` | `examples/segments/run.py` | an event as **N point charges** `[x, y, z, dE]`, with Adam + **MCMC relocation** of dead segments (3DGS-MCMC style) | **built, verified ✓** |
| `muon_closure.ipynb` | `examples/muon/run.py` | a muon track from initial guesses (track-surface parameterization) | planned |

Each notebook is a runnable walkthrough of the corresponding `examples/` script on
a small event: build truth signals → build the differentiable forward → Sobolev
loss → optimize → show the loss curve and truth-vs-reconstruction overlay.
`segments_closure.ipynb` is verified end-to-end (oversampled point charges +
the real `relocate_segments`; loss 0.89 → 0.0035 with 3 relocations).

> The **MCS closure** (`examples/mcs/`) is intentionally *not* surfaced as a
> notebook — it is research code (see `examples/mcs/FINDINGS_MCS.md`), kept in
> `examples/mcs/` only.

> The full closure scripts read a real edep-sim step file (`tools.loader.StepFile`).
> The notebooks use a synthetic truth event so they run with no external data;
> the `examples/` scripts remain the reference for full-scale runs.

**Not in scope** (per project direction): learned/NN reconstruction and
wire-crossing "space points" — these are not the closure standard.
