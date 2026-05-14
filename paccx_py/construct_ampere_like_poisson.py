#!/usr/bin/env python3
"""Construct Ampere-like test datasets from the saved Helmholtz data.

The input data exported from paccx has the generic form

    lambda * u - xi * div(co * grad u) = rhs.

Two related constructions are supported:

* ``poisson-like``: remove the reaction term everywhere by setting
  ``lambda = 0``.
* ``ampere-like``: preserve the GENE-X target-row logic by setting
  ``lambda = 0`` on active rows and ``lambda = 1`` on target rows
  (identified by exact ``xi == 0`` in the source data).

By default, the script preserves the saved reference solution ``sol`` by
recomputing the new right-hand side as

    rhs_new = A_new @ sol.

Outputs are written in a fresh data directory with the same filenames used by
the existing Python tools:

* ``multigrid.nc``      : copied from the source data directory
* ``helmholtz_data.nc`` : same layout, but with new ``lambda`` and ``rhs``
* ``hcsrs.nc``          : finest-level CSR for the Poisson operator
* ``row_ptr.bin``, ``col_ind.bin``, ``val.bin``, ``rhs.bin``
* ``sol.bin``, ``guess.bin``, ``dinv.bin``
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paccx_py.field_eq import (
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
    build_paccx_system,
)
from schrodinger.io import write_linear_system_binary


DISTRICT_CORE = 813
DISTRICT_WALL = 817
DISTRICT_DOME = 818
DISTRICT_OUT = 819


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Input directory containing multigrid.nc, helmholtz_data.nc, hcsrs.nc.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for the constructed dataset.",
    )
    parser.add_argument(
        "--kind",
        choices=("poisson-like", "ampere-like"),
        default="poisson-like",
        help="Which surrogate to build.",
    )
    parser.add_argument(
        "--rhs-mode",
        choices=("preserve-sol", "reuse-original"),
        default="preserve-sol",
        help=(
            "How to set the Poisson RHS. "
            "'preserve-sol' makes the saved sol an exact solution of the new "
            "system; 'reuse-original' keeps the old rhs unchanged."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output directory.",
    )
    return parser.parse_args()


def load_mesh_level(mesh_path: Path) -> SimpleNamespace:
    ds = nc.Dataset(mesh_path, "r")
    try:
        g = ds.groups["mesh_lvl_001"]
        return SimpleNamespace(
            lvl=int(getattr(g, "lvl", 1)),
            lvst=int(getattr(g, "lvst", 1)),
            spacing_f=float(g.getncattr("spacing_f")),
            spacing_c=float(g.getncattr("spacing_c")),
            size_neighbor=(g.dimensions["size_neighbor"].size - 1) // 2,
            size_ghost_layer=int(g.getncattr("size_ghost_layer")),
            xmin=float(g.getncattr("xmin")),
            ymin=float(g.getncattr("ymin")),
            nx_f=int(g.getncattr("nx_f")),
            ny_f=int(g.getncattr("ny_f")),
            cart_i=np.asarray(g.variables["cart_i"][:], dtype=np.int32),
            cart_j=np.asarray(g.variables["cart_j"][:], dtype=np.int32),
            pinfo=np.asarray(g.variables["pinfo"][:], dtype=np.int32),
            district=np.asarray(g.variables["district"][:], dtype=np.int32),
            inner_indices=np.asarray(g.variables["inner_indices"][:], dtype=np.int32),
            boundary_indices=np.asarray(g.variables["boundary_indices"][:], dtype=np.int32),
            ghost_indices=np.asarray(g.variables["ghost_indices"][:], dtype=np.int32),
            index_neighbor=np.asarray(g.variables["index_neighbor"][:], dtype=np.int32),
        )
    finally:
        ds.close()


def load_field_data(data_path: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    ds = nc.Dataset(data_path, "r")
    try:
        fields = {
            "co": np.asarray(ds.variables["co"][:], dtype=np.float64),
            "xi": np.asarray(ds.variables["xi"][:], dtype=np.float64),
            "lambda": np.asarray(ds.variables["lambda"][:], dtype=np.float64),
            "rhs": np.asarray(ds.variables["rhs"][:], dtype=np.float64),
            "sol": np.asarray(ds.variables["sol"][:], dtype=np.float64),
            "guess": np.asarray(ds.variables["guess"][:], dtype=np.float64),
        }
        bnd_attrs = {
            "bnd_type_core": int(ds.getncattr("bnd_type_core")),
            "bnd_type_wall": int(ds.getncattr("bnd_type_wall")),
            "bnd_type_dome": int(ds.getncattr("bnd_type_dome")),
            "bnd_type_out": int(ds.getncattr("bnd_type_out")),
        }
        return fields, bnd_attrs
    finally:
        ds.close()


def load_saved_csr(csr_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = nc.Dataset(csr_path, "r")
    try:
        g = ds.groups["hcsr_lvl001"]
        indptr = np.asarray(g.variables["i"][:], dtype=np.int32)
        indices = np.asarray(g.variables["j"][:], dtype=np.int32)
        data = np.asarray(g.variables["val"][:], dtype=np.float64)
    finally:
        ds.close()
    if indptr[0] == 1:
        indptr = indptr - 1
        indices = indices - 1
    elif indptr[0] != 0:
        raise ValueError(f"Unsupported CSR base index: indptr[0]={indptr[0]}")
    return indptr, indices, data


def map_boundary_type(raw_value: int) -> int:
    if raw_value == -3:
        return BND_TYPE_DIRICHLET_ZERO
    if raw_value == 1:
        return BND_TYPE_NEUMANN
    raise ValueError(
        "Unsupported boundary descriptor "
        f"{raw_value}; only Dirichlet-zero and Neumann are handled."
    )


def build_boundary_vectors(
    mesh: SimpleNamespace,
    rhs_full: np.ndarray,
    bnd_attrs: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    boundary_idx0 = mesh.boundary_indices.astype(np.int64) - 1
    district = np.asarray(mesh.district[boundary_idx0], dtype=np.int32)
    bnd_types = np.empty(boundary_idx0.size, dtype=np.int32)

    district_to_attr = {
        DISTRICT_CORE: "bnd_type_core",
        DISTRICT_WALL: "bnd_type_wall",
        DISTRICT_DOME: "bnd_type_dome",
        DISTRICT_OUT: "bnd_type_out",
    }
    for district_value, attr_name in district_to_attr.items():
        mask = district == district_value
        if mask.any():
            bnd_types[mask] = map_boundary_type(int(bnd_attrs[attr_name]))

    unsupported = ~np.isin(district, list(district_to_attr))
    if unsupported.any():
        bad = np.unique(district[unsupported])
        raise ValueError(f"Unsupported boundary districts: {bad.tolist()}")

    return bnd_types, np.asarray(rhs_full[boundary_idx0], dtype=np.float64).copy()


def sparse_max_abs_diff(A, B) -> float:
    diff = (A - B).tocsr()
    if diff.nnz == 0:
        return 0.0
    return float(np.max(np.abs(diff.data)))


def write_hcsrs_nc(path: Path, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    diag = np.zeros(indptr.size - 1, dtype=np.float64)
    for row in range(diag.size):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        cols = indices[start:end]
        vals = data[start:end]
        hit = np.flatnonzero(cols == row)
        if hit.size:
            diag[row] = vals[int(hit[0])]
    hdiags_inv = np.zeros_like(diag)
    nz = np.abs(diag) > 1.0e-30
    hdiags_inv[nz] = 1.0 / diag[nz]

    with nc.Dataset(path, "w") as ds:
        g_dinv = ds.createGroup("hdiagsinv_lvl001")
        g_dinv.createDimension("ndim", diag.size)
        g_dinv.createVariable("hdiags_inv", "f8", ("ndim",))[:] = hdiags_inv

        g_csr = ds.createGroup("hcsr_lvl001")
        g_csr.createDimension("dimi", indptr.size)
        g_csr.createDimension("nnz", data.size)
        g_csr.createVariable("i", "i4", ("dimi",))[:] = indptr.astype(np.int32) + 1
        g_csr.createVariable("j", "i4", ("nnz",))[:] = indices.astype(np.int32) + 1
        g_csr.createVariable("val", "f8", ("nnz",))[:] = data
        g_csr.setncattr("ndim", np.int32(diag.size))
        g_csr.setncattr("ncol", np.int32(diag.size))


def write_helmholtz_like_nc(
    path: Path,
    *,
    co: np.ndarray,
    xi: np.ndarray,
    lam: np.ndarray,
    rhs: np.ndarray,
    sol: np.ndarray,
    guess: np.ndarray,
    n_boundary: int,
    bnd_attrs: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("n_points", rhs.size)
        ds.createDimension("n_points_inner", xi.size)
        ds.createDimension("n_points_boundary", n_boundary)

        ds.createVariable("co", "f8", ("n_points",))[:] = co
        ds.createVariable("lambda", "f8", ("n_points_inner",))[:] = lam
        ds.createVariable("xi", "f8", ("n_points_inner",))[:] = xi
        ds.createVariable("rhs", "f8", ("n_points",))[:] = rhs
        ds.createVariable("sol", "f8", ("n_points",))[:] = sol
        ds.createVariable("guess", "f8", ("n_points",))[:] = guess

        for name, value in bnd_attrs.items():
            ds.setncattr(name, np.int32(value))


def default_output_dir(kind: str) -> Path:
    base = Path(__file__).resolve().parent / "data"
    if kind == "poisson-like":
        return base / "poisson_ampere_like"
    if kind == "ampere-like":
        return base / "ampere_like"
    raise ValueError(f"Unsupported kind: {kind}")


def build_inner_rhs(full_rhs: np.ndarray, inner_idx0: np.ndarray) -> np.ndarray:
    source = np.zeros_like(full_rhs)
    source[inner_idx0] = full_rhs[inner_idx0]
    return source


def build_ampere_like_lambda(xi: np.ndarray) -> np.ndarray:
    """GENE-X Ampere structure: active rows use lambda=0, target rows lambda=1.

    The source export already stores target rows with exact ``xi == 0`` in the
    Ampere initializer. Preserve that exact split here rather than applying a
    tolerance.
    """
    lam = np.zeros_like(xi)
    lam[xi == 0.0] = 1.0
    return lam


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else default_output_dir(args.kind).resolve()
    )

    if output_dir.exists():
        if not args.force:
            raise SystemExit(
                f"Output directory already exists: {output_dir}\n"
                "Use --force to overwrite it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = load_mesh_level(data_dir / "multigrid.nc")
    fields, bnd_attrs = load_field_data(data_dir / "helmholtz_data.nc")
    bnd_types, bnd_values = build_boundary_vectors(mesh, fields["rhs"], bnd_attrs)

    inner_idx0 = mesh.inner_indices.astype(np.int64) - 1
    source_original = build_inner_rhs(fields["rhs"], inner_idx0)

    original = build_paccx_system(
        mesh,
        co=fields["co"],
        xi=fields["xi"],
        lambda_=fields["lambda"],
        source=source_original,
        bnd_type_per_row=bnd_types,
        bnd_value_per_row=bnd_values,
    )

    saved_indptr, saved_indices, saved_data = load_saved_csr(data_dir / "hcsrs.nc")
    matrix_err = sparse_max_abs_diff(
        original.A,
        original.A.__class__((saved_data, saved_indices, saved_indptr), shape=original.A.shape),
    )
    rhs_err = float(np.max(np.abs(original.b - fields["rhs"])))
    sol_resid = float(np.max(np.abs(original.A @ fields["sol"] - fields["rhs"])))

    print("Original-data reconstruction")
    print(f"  matrix max abs diff : {matrix_err:.3e}")
    print(f"  rhs    max abs diff : {rhs_err:.3e}")
    print(f"  |A sol - rhs|_max   : {sol_resid:.3e}")

    if args.kind == "poisson-like":
        lam_new = np.zeros_like(fields["lambda"])
        label = "Poisson-like construction"
    elif args.kind == "ampere-like":
        lam_new = build_ampere_like_lambda(fields["xi"])
        label = "Ampere-like construction"
    else:
        raise ValueError(f"Unsupported kind: {args.kind}")

    constructed_seed = build_paccx_system(
        mesh,
        co=fields["co"],
        xi=fields["xi"],
        lambda_=lam_new,
        source=source_original,
        bnd_type_per_row=bnd_types,
        bnd_value_per_row=bnd_values,
    )

    if args.rhs_mode == "preserve-sol":
        rhs_new = np.asarray(constructed_seed.A @ fields["sol"], dtype=np.float64)
    else:
        rhs_new = fields["rhs"].copy()

    source_new = build_inner_rhs(rhs_new, inner_idx0)
    bnd_values_new = rhs_new[mesh.boundary_indices.astype(np.int64) - 1]

    constructed = build_paccx_system(
        mesh,
        co=fields["co"],
        xi=fields["xi"],
        lambda_=lam_new,
        source=source_new,
        bnd_type_per_row=bnd_types,
        bnd_value_per_row=bnd_values_new,
    )

    residual_new = float(np.max(np.abs(constructed.A @ fields["sol"] - rhs_new)))
    rhs_delta = rhs_new - fields["rhs"]
    rhs_delta_formula = np.zeros_like(rhs_new)
    rhs_delta_formula[inner_idx0] = (
        (lam_new - fields["lambda"]) * fields["sol"][inner_idx0]
    )
    rhs_formula_err = float(np.max(np.abs(rhs_delta - rhs_delta_formula)))

    print(label)
    print(f"  kind                : {args.kind}")
    print(f"  rhs mode            : {args.rhs_mode}")
    print(f"  |A_new sol - rhs_new|_max: {residual_new:.3e}")
    print(f"  rhs formula mismatch : {rhs_formula_err:.3e}")
    print(
        "  lambda stats         : "
        f"min={lam_new.min():.3e}, "
        f"max={lam_new.max():.3e}, "
        f"nnz={int(np.count_nonzero(lam_new))}"
    )

    shutil.copy2(data_dir / "multigrid.nc", output_dir / "multigrid.nc")
    write_helmholtz_like_nc(
        output_dir / "helmholtz_data.nc",
        co=fields["co"],
        xi=fields["xi"],
        lam=lam_new,
        rhs=rhs_new,
        sol=fields["sol"],
        guess=fields["guess"],
        n_boundary=mesh.boundary_indices.size,
        bnd_attrs=bnd_attrs,
    )
    write_hcsrs_nc(
        output_dir / "hcsrs.nc",
        constructed.A.indptr.astype(np.int32),
        constructed.A.indices.astype(np.int32),
        constructed.A.data.astype(np.float64),
    )
    write_linear_system_binary(
        csr_indptr=constructed.A.indptr.astype(np.int32),
        csr_indices=constructed.A.indices.astype(np.int32),
        csr_data=constructed.A.data.astype(np.float64),
        rhs=rhs_new,
        output_dir=output_dir,
    )
    np.asarray(fields["sol"], dtype=np.float64).tofile(output_dir / "sol.bin")
    np.asarray(fields["guess"], dtype=np.float64).tofile(output_dir / "guess.bin")
    diag = np.asarray(constructed.A.diagonal(), dtype=np.float64)
    dinv = np.zeros_like(diag)
    nz = np.abs(diag) > 1.0e-30
    dinv[nz] = 1.0 / diag[nz]
    dinv.tofile(output_dir / "dinv.bin")

    print(f"Wrote {args.kind} dataset to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
