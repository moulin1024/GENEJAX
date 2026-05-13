#!/usr/bin/env python3
"""Assemble a global sparse SEM matrix from a GLL mesh or partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import save_npz

from spectrax.mesh.gll import build_gll_mesh, list_faces, write_bundle_h5
from spectrax.mesh.mms import build_system
from spectrax.solver.matrix import assemble_global_matrix, extract_free_matrix, lifted_free_rhs, matrix_diagnostics


def build_mesh_from_partition(partition: Path, output: Path, order: int) -> Path:
    faces = list_faces(partition)
    meshes = {
        face: build_gll_mesh(partition, face, order, side_parameter="arclength", smoothing="harmonic")
        for face in faces
    }
    write_bundle_h5(
        output,
        meshes,
        source=partition,
        order=order,
        side_parameter="arclength",
        smoothing="harmonic",
    )
    return output


def write_h5_metadata(path: Path, system, full_matrix, free_matrix, rhs_free: np.ndarray, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "spectrax.sem_matrix_metadata.v1"
        h5.attrs["mesh"] = str(args.mesh)
        h5.attrs["partition"] = str(args.partition) if args.partition else ""
        h5.attrs["order"] = int(args.order)
        h5.attrs["quadrature_order"] = int(args.quadrature_order)
        h5.attrs["merge_tolerance"] = float(args.merge_tolerance)
        h5.attrs["full_matrix_npz"] = str(args.full_matrix)
        h5.attrs["free_matrix_npz"] = str(args.free_matrix)
        h5.create_dataset("global_x", data=system.global_x)
        h5.create_dataset("global_y", data=system.global_y)
        h5.create_dataset("boundary_mask", data=system.boundary_mask.astype(np.int8))
        h5.create_dataset("free_ids", data=system.free_ids)
        h5.create_dataset("rhs_global", data=system.rhs_global)
        h5.create_dataset("rhs_free_lifted", data=rhs_free)
        h5.create_dataset("exact_global", data=system.exact_global)
        h5.create_dataset("metadata_json", data=json.dumps({
            "blocks": len(system.blocks),
            "global_nodes": int(system.exact_global.size),
            "free_nodes": int(system.free_ids.size),
            "boundary_nodes": int(np.sum(system.boundary_mask)),
            "full_matrix": matrix_diagnostics(full_matrix),
            "free_matrix": matrix_diagnostics(free_matrix),
            "faces": [local.face_id for local in system.blocks],
        }, indent=2), dtype=h5py.string_dtype("utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mesh", type=Path, help="Existing GLL mesh bundle.")
    source.add_argument("--partition", type=Path, help="Partition file used to generate a temporary or saved GLL mesh.")
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--quadrature-order", type=int, default=12)
    parser.add_argument("--merge-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--output-dir", type=Path, default=Path("spectrax/data/aug"))
    parser.add_argument("--mesh-output", type=Path, help="Where to save the generated p-order mesh when --partition is used.")
    parser.add_argument("--full-matrix", type=Path, help="Output NPZ for the full matrix.")
    parser.add_argument("--free-matrix", type=Path, help="Output NPZ for the free/free Dirichlet matrix.")
    parser.add_argument("--metadata", type=Path, help="Output HDF5 metadata/RHS/coordinates.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mesh is None:
        args.mesh = args.mesh_output or args.output_dir / f"gll_mesh_p{args.order}_arclength_harmonic.h5"
        build_mesh_from_partition(args.partition, args.mesh, args.order)

    stem = args.mesh.stem
    args.full_matrix = args.full_matrix or args.output_dir / f"{stem}_sem_full_matrix.npz"
    args.free_matrix = args.free_matrix or args.output_dir / f"{stem}_sem_free_matrix.npz"
    args.metadata = args.metadata or args.output_dir / f"{stem}_sem_matrix_metadata.h5"

    system = build_system(
        args.mesh,
        quadrature_order=args.quadrature_order,
        merge_tolerance=args.merge_tolerance,
    )
    full_matrix = assemble_global_matrix(system)
    free_matrix = extract_free_matrix(full_matrix, system)
    rhs_free = lifted_free_rhs(full_matrix, system)

    save_npz(args.full_matrix, full_matrix)
    save_npz(args.free_matrix, free_matrix)
    write_h5_metadata(args.metadata, system, full_matrix, free_matrix, rhs_free, args)

    print(json.dumps({
        "mesh": str(args.mesh),
        "metadata": str(args.metadata),
        "full_matrix": str(args.full_matrix),
        "free_matrix": str(args.free_matrix),
        "blocks": len(system.blocks),
        "global_nodes": int(system.exact_global.size),
        "free_nodes": int(system.free_ids.size),
        "boundary_nodes": int(np.sum(system.boundary_mask)),
        "full_diagnostics": matrix_diagnostics(full_matrix),
        "free_diagnostics": matrix_diagnostics(free_matrix),
    }, indent=2))


if __name__ == "__main__":
    main()
