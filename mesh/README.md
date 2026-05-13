# SpectraX Mesh

`spectrax.mesh` contains the SEM/GLL mesh utilities used by the current
tokamak partition workflow.  It owns geometry-to-node generation only; SEM
operators, global coupling, preconditioners, and MMS solve drivers live in
`spectrax.solver`.

- `gll.py`: builds single-face or all-face GLL meshes from `partition.h5`.
  Side curves are evaluated with optional arc-length reparameterization, then
  mapped with TFI and optional harmonic interior smoothing.
- `risk.py`: computes geometry-based SEM risk metrics from a GLL mesh bundle.
- `mms.py`: adapts a GLL mesh bundle into solver-local SEM blocks and calls
  `spectrax.solver` for the current variable-coefficient Helmholtz MMS.
- `p_refinement.py`: runs p-refinement studies by regenerating GLL meshes.
- `h_refinement.py`: runs uniform h-refinement studies from an existing GLL
  mesh bundle.

The scripts under `spectrax/tools` are thin compatibility wrappers. New code
should import from `spectrax.mesh` directly or execute modules with
`python -m spectrax.mesh.<module>`.
