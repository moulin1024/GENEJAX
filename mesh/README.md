# GENEJAX Mesh

`mesh` contains the SEM/GLL mesh utilities used by the current tokamak
geometry workflow.  It owns geometry-to-node generation only.

- `gll.py`: builds single-face or all-face GLL meshes from spline-topology
  `partition.h5` files.  Side curves are evaluated with optional arc-length
  reparameterization, then mapped with TFI and optional harmonic interior
  smoothing.  Its Cartesian mode writes a finite-difference grid directly from
  the five-curve boundary spline bundle, treating `d817`/`d819_right`/`d818`/
  `d819_left` as the outer contour and `d813` as the inner hole.  The output is
  a single grid with `x`, `y`, `xx`, `yy`, `active_mask`, `ghost_mask`, and
  `computational_mask`, not a cell/block mesh.
- `risk.py`: computes geometry-based SEM risk metrics from a GLL mesh bundle.
- `mms.py`: adapts a GLL mesh bundle into solver-local SEM blocks.  This is
  legacy solver integration code and is not needed for mesh generation.
- `p_refinement.py`: runs p-refinement studies by regenerating GLL meshes.
- `h_refinement.py`: runs uniform h-refinement studies from an existing GLL
  mesh bundle.

Run mesh tools from the repository root with `python -m mesh.<module>`.

Cartesian example:

```bash
python -m mesh.gll \
  --input-splines data/iter/boundary_splines_trimmed.h5 \
  --mode cartesian --spacing 0.01 --ghost-layers 2
```

The same setup can be stored in JSON:

```json
{
  "mode": "cartesian",
  "input_splines": "data/iter/boundary_splines_trimmed.h5",
  "spacing": 0.01,
  "ghost_layers": 2
}
```

Run it with:

```bash
python -m mesh.gll --config mesh/cartesian_fd_config.example.json
```

By default the Cartesian HDF5 grid and PNG plot are written to the directory
where the command is launched.  Use `--output-h5` or `--plot` to choose
explicit paths.
