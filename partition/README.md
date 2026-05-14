# Spectrax partition

`partition` generates a quadrilateral tokamak partition from the
trimmed five-boundary spline HDF5 bundle.

The supported backend is the center-quadrilateral straight-cut partition plus
the self-intersecting midpoint-spline final cut.  Four automatic boundary
feature points define the X-point quadrilateral, ring and divertor regions are
split by mostly straight cuts, and an optional `--center-quad` HDF5 file may
replace the four center-quadrilateral edges with pre-optimized curves.  The
base `faces_16` geometry is then cut by the midpoint spline that intentionally
self-intersects in the X-point block; this numbered subface set is the public
partition output.

The removed X-spline/GLL curved-mesh prototype is intentionally no longer part
of this library.  It produced poor high-order map quality on the AUG X-point
test face and should not be used as a production mesh path.

The public command writes only final artifacts:

- `partition.h5`
- `partition.json`
- `partition.png` when `--plot` or `--plot-output` is passed

`partition.h5` and `partition.json` store the final self-intersecting subfaces
as sampled polygons.  The straight base spline-face geometry is an internal
construction stage; it is not the public partition artifact.

Intermediate files are kept in a temporary directory and deleted after a
successful run.

## Examples

Run from the genejax repository root (or any directory; outputs land in the
current working directory, inputs are resolved from `data/<case>/`):

```bash
python -m partition --data iter --plot
python -m partition --data aug  --center-first-layer-fraction 0.5 --plot
```

## Working parameters

Both cases use the same defaults except for `--center-first-layer-fraction`.

| Case | Command | `--ring` | `--divertor` | `--center-first-layer-fraction` |
|------|---------|----------|--------------|---------------------------------|
| ITER | `python -m partition --data iter --plot` | `23` (default) | auto (default) | `0.25` (default) |
| AUG  | `python -m partition --data aug --center-first-layer-fraction 0.5 --plot` | `23` (default) | auto (default) | `0.5` |

Notes on the parameters:

- `--ring 23` — 23 ring quads around the plasma annulus; this is the default
  and works for both cases.
- `--divertor` is left unset, so the divertor uses the width-guided automatic
  splitter (steps along the divertor channel by the local channel width).
- `--center-first-layer-fraction` seeds the first ring cut and the first
  divertor cut at this fraction of the adjacent center-quadrilateral edge
  arclength.  ITER's center-quad edges are short relative to the plasma
  boundary, so `0.25` is enough; AUG's trimmed-divertor geometry needs `0.5`
  for the divertor channel to accommodate the first-layer cut.

The pipeline always applies the center-adjacent angle tuning
(`tune_center_adjacent_extrapolated_cut`) at both ends of the ring and on each
divertor side.  Ring callers use the `translated_midpoint` placement (widens
the first/last ring quad against its neighbor); divertor callers use
`preserve_first_midpoint=True`, which keeps the seeded `fraction × L_center`
arclength width and only rotates the cut direction.

## Default bundled inputs

- `data/iter/boundary_splines_trimmed.h5`
- `data/aug/boundary_splines_divertor_trimmed.h5` when present, otherwise
  `data/aug/boundary_splines_trimmed.h5`

AUG has an additional endpoint cleanup step for the rounded/sliver divertor
tips.  It trims both terminal ends of the outer and bottom splines by
arclength and replaces the two divertor terminal pieces by straight cap
splines.  Use a pre-trimmed boundary spline bundle when running the partition
pipeline.

The AUG partition also prefers `data/aug/center_quad_edges_divertor_trimmed.h5`
when present, so the center quadrilateral remains consistent with the
endpoint-trimmed boundary.

## Outputs

`partition.h5`, `partition.json`, and `partition.png` are written to the
current working directory.  Expected subface count: ITER → 84 (41 base × 2 +
center × 2 extra for the figure-8 cut); AUG → 66 (33 base × 2 + center × 2).

The boundary spline bundle can be converted directly into a Cartesian
finite-difference grid and domain mask:

```bash
python -m mesh.gll \
  --input-splines data/iter/boundary_splines_trimmed.h5 \
  --mode cartesian --spacing 0.01 --ghost-layers 2
```

The Cartesian grid HDF5 and PNG plot are written to the directory where the
command is launched unless `--output-h5` or `--plot` is passed.

## Center-Quadrilateral Optimization

Generate a partition-consumable center-quadrilateral curve file:

```bash
python -m partition.center_quad_optimizer --data iter
```

This reads `data/iter/partition.h5` and writes `center_quad_edges.h5` /
`.png` / `_history.png` / `.json` to the current working directory.  Move the
`.h5` into `data/<case>/` to have the next partition run pick it up
automatically.
