"""SCE calibration from cosmic muons: the field is measured, then baked into a simulator map.

Pipeline (frame F, cm: x = distance from the anode in [0, LX], y in [-LY/2, LY/2], z in [0, LZ] from the volume's low z
edge; calib/frame.py builds it from the detector config; the collected charge everywhere is calib/charge.py's):

  stage1   per muon, field-free: fit the apparent curve and the charge per length to the wire
           image with the differentiable simulator (no SCE; positions are apparent) ->
           a summary (hits, covariance, charge ruler)                       calib/stage1.py
  stage2   all muons: the potential-model coefficients c by profiled Gauss-Newton, with per-muon
           track, ruler and multiple-scattering nuisances                   calib/stage2.py
  bake     c -> tools/sce.py map (D, E on a grid) for the simulator, plus the inverse
           (apparent -> true) for reconstruction                             calib/bake.py

The field model (calib/potential.py) is a potential, zero on the six faces, whose drift lines
are traced to the anode (calib/trace.py, the same tracer as the Poisson truth, calib/truth.py).
The closure test (truth generator, drivers, diagnostics) lives in closure/cosmic/.
"""
