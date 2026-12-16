# Mesh Artifact Schema

The NetCDF mesh artifact (`mesh.nc`) written by
`genejax.mesh.artifact.schema.create_base_mesh_nc` and
`genejax.mesh.artifact.writers` is the contract between preprocessing and
runtime initialization.

## Root Dimensions & Attributes

- Attributes: `mesh_layout = "legacy-2d"` (GENEX compatibility layout)
- Dimensions: `dim_RZ` (number of compressed R–Z points per plane), `dim_phi`
  (number of toroidal planes)

## NetCDF Groups

| Group | Contents |
|---|---|
| `RZ_grid` | Per-plane `(dim_phi, dim_RZ)` arrays: `R`, `Z`, `RZw`, `jacobian`, `x_ind`, `z_ind`, `RZ_ind`, `not_ghost`, `not_filler`, `buf_zone`. |
| `RZ_grid_structured` | Dense Cartesian sidecar view (`schema = "genejax.workflows.build_mesh.structured_rz.v1"`, `indexing = "ij"`): `cart_i`, `cart_j`, `R_axis`, `Z_axis`, `spacing`, `xmin`, `ymin`, `i_min`, `j_min`, `point_index0` (`-1` inactive), `point_index` (`0` inactive), boolean masks (`active_mask`, `inner_mask`, `boundary_mask`, `ghost_mask`), and dense `pinfo`, `district`, `R`, `Z`, `jacobian`, `buf_zone`. |
| `phi_grid` | Uniform toroidal grid `phi` on `dim_phi`. |
| `vp_grid`, `mu_grid` | Velocity-space grids `vp` (`dim_vp_grid`) and `mu` (`dim_mu_grid`). |
| `multigrid/multigrid_plane001/mesh_lvl_001` | Single finest R–Z mesh layer (GENEX group path retained for compatibility; no coarse GMG levels): `cart_i`, `cart_j`, `pinfo` (`1`=inner, `2`=boundary, `3`=ghost), `district`, 1-based `inner_indices`, `boundary_indices`, `ghost_indices`, `redblack_indices`, and `(n_points, 5, 5)` 1-based `index_neighbor`. |
| `magnetic_field` | Per-plane equilibrium fields (`absB`, `normb_R`, `normb_Z`, `normb_tor`, `psi`, `rho`, `theta`) and derived metric/curvature arrays (`inv_g`, `curl_normb_y`, `dgyxdy_over_g`, `dgyzdy_over_g`, `dgyxdz_over_g`, `dgyzdx_over_g`, `dabsBdx`, `dabsBdz`, `dabsBdy`), plus attributes `psi_norm_fac`, `psi_lo`, `psi_up`, `absB_max`. |
| `parcon` | Field-line lengths (`fll_positive1`, `fll_positive2`, `fll_negative1`, `fll_negative2`), target/map masks (`not_in_target`, `maps_on_mesh`), and parallel connection codes (`parcon_positive1/2`, `parcon_negative1/2`). |
| `map_matrices/<name>` | 1-based CSR field-line interpolation matrices (`i` row pointers on `dimi`, `j` column indices and `val` weights on `nnz`) for forward/backward `+/- dphi` and `+/- 2*dphi` maps. |

## Runtime Consumption

- `genejax.model.static_loader` reads `RZ_grid`, `RZ_grid_structured`,
  `mesh_lvl_001`, `magnetic_field`, `parcon`, and `map_matrices` once into an
  immutable `StaticModel`.
- `genejax.field_solver.hierarchy` extracts the single `mesh_lvl_001` five-point
  stencil (`fes`, `inner0`, `boundary0`, `ghost0`) for HYPRE and direct field
  solves.
- `genejax.backend.jax.kinetic_pallas.packing` and `genejax.kinetic.static_geometry`
  pack `index_neighbor` and CSR `map_matrices` into dense/padded tables for GPU
  and CPU Vlasov stencils.
