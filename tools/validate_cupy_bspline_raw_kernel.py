"""Validate the CuPy RawKernel spline evaluator against the generic evaluator."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refactor.preprocessing.equilibrium import read_normalization_from_params
from refactor.preprocessing.mesh.fieldline import read_equilibrium_reference_for_mesh
from refactor.numerics.bspline import _dbvalu_local_np, _local_knots_np, _local_start_np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--mesh", type=Path, default=None, help="Optional mesh.nc whose R/Z points are tested.")
    parser.add_argument("--n-random", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--debug", action="store_true", help="Print worst-point coefficient diagnostics.")
    parser.add_argument("--flip-z", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--poloidal-field-factor", type=float, default=1.0)
    parser.add_argument("--spline-degree", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cp = _require_cupy()

    l_ref, b_ref = read_normalization_from_params(args.params)
    if l_ref is None or b_ref is None:
        raise ValueError(f"{args.params} does not define L_ref and B_ref")
    reference = read_equilibrium_reference_for_mesh(
        args.equilibrium,
        l_ref=float(l_ref),
        b_ref=float(b_ref),
        flip_z=bool(args.flip_z),
        poloidal_field_factor=float(args.poloidal_field_factor),
        spline_degree=int(args.spline_degree),
        spline_backend="parallax-cupy",
    )

    r, z = _sample_points(reference, args.mesh, int(args.n_random), int(args.seed))
    print(f"[validate] points={r.size} mesh={args.mesh if args.mesh else 'random+boundary'}")

    spline = reference.psi_spline
    previous_raw_env = os.environ.pop("GENEJAX_BSPLINE_RAW_KERNEL", None)
    try:
        generic = spline.ev_many(r, z, ((0, 0), (1, 0), (0, 1)), return_cupy=True)
    finally:
        if previous_raw_env is not None:
            os.environ["GENEJAX_BSPLINE_RAW_KERNEL"] = previous_raw_env

    raw = spline._ev_psi_grad_raw(  # noqa: SLF001 - this script validates the private fast path.
        r,
        z,
        ((0, 0), (1, 0), (0, 1)),
        return_cupy=True,
    )
    cp.cuda.Stream.null.synchronize()

    names = ("psi", "psi_r", "psi_z")
    ok = True
    worst_indices: list[int] = []
    for name, expected, actual in zip(names, generic, raw, strict=True):
        result, worst_index = _compare_one(
            cp,
            name,
            r,
            z,
            expected,
            actual,
            float(args.atol),
            float(args.rtol),
        )
        worst_indices.append(worst_index)
        ok = ok and result
    if args.debug:
        _debug_worst_points(reference.psi_spline, r, z, sorted(set(worst_indices)))
        _debug_raw_coeff_read(reference.psi_spline, r, z, worst_indices[-1])
    return 0 if ok else 1


def _require_cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("This validation script requires CuPy") from exc
    return cp


def _sample_points(reference, mesh_path: Path | None, n_random: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if mesh_path is not None:
        from netCDF4 import Dataset

        with Dataset(mesh_path) as mesh:
            return (
                np.asarray(mesh["RZ_grid"]["R"][0, :], dtype=np.float64),
                np.asarray(mesh["RZ_grid"]["Z"][0, :], dtype=np.float64),
            )

    rng = np.random.default_rng(seed)
    r_random = rng.uniform(reference.spline_r_min, reference.spline_r_max, size=n_random)
    z_random = rng.uniform(reference.spline_z_min, reference.spline_z_max, size=n_random)

    n_edge = max(64, min(512, n_random // 8))
    r_line = np.linspace(reference.spline_r_min, reference.spline_r_max, n_edge)
    z_line = np.linspace(reference.spline_z_min, reference.spline_z_max, n_edge)
    r_edges = np.concatenate(
        (
            r_line,
            r_line,
            np.full(n_edge, reference.spline_r_min),
            np.full(n_edge, reference.spline_r_max),
        )
    )
    z_edges = np.concatenate(
        (
            np.full(n_edge, reference.spline_z_min),
            np.full(n_edge, reference.spline_z_max),
            z_line,
            z_line,
        )
    )
    return np.concatenate((r_random, r_edges)), np.concatenate((z_random, z_edges))


def _compare_one(
    cp,
    name: str,
    r: np.ndarray,
    z: np.ndarray,
    expected,
    actual,
    atol: float,
    rtol: float,
) -> tuple[bool, int]:
    diff = cp.abs(actual - expected)
    tolerance = atol + rtol * cp.abs(expected)
    bad = diff > tolerance
    max_index = int(cp.asnumpy(cp.argmax(diff)))
    max_abs = float(cp.asnumpy(diff[max_index]))
    rms = float(cp.asnumpy(cp.sqrt(cp.mean(diff * diff))))
    n_bad = int(cp.asnumpy(cp.sum(bad)))
    expected_host = cp.asnumpy(expected[max_index])
    actual_host = cp.asnumpy(actual[max_index])
    print(
        f"[validate] {name}: max_abs={max_abs:.6e} rms={rms:.6e} "
        f"bad={n_bad}/{r.size} worst_index={max_index}"
    )
    print(
        f"[validate] {name}: worst r={r[max_index]:.17e} z={z[max_index]:.17e} "
        f"generic={float(expected_host):.17e} raw={float(actual_host):.17e}"
    )
    return n_bad == 0, max_index


def _debug_worst_points(spline, r: np.ndarray, z: np.ndarray, indices: list[int]) -> None:
    if not indices:
        return
    for idx in indices[:8]:
        x = float(r[idx])
        y = float(z[idx])
        start_x = int(_local_start_np(spline.tx, spline.x.size, 4, np.asarray([x], dtype=np.float64))[0])
        start_y = int(_local_start_np(spline.ty, spline.y.size, 4, np.asarray([y], dtype=np.float64))[0])
        local_tx = _local_knots_np(spline.tx, np.asarray([start_x], dtype=np.int64), 8)
        local_ty = _local_knots_np(spline.ty, np.asarray([start_y], dtype=np.int64), 8)
        coeffs = spline.bcoef[start_x : start_x + 4, start_y : start_y + 4]
        wx0 = np.empty(4, dtype=np.float64)
        wx1 = np.empty(4, dtype=np.float64)
        for jy in range(4):
            wx0[jy] = _dbvalu_local_np(
                local_tx,
                coeffs[:, jy][None, :],
                4,
                0,
                np.asarray([x], dtype=np.float64),
            )[0]
            wx1[jy] = _dbvalu_local_np(
                local_tx,
                coeffs[:, jy][None, :],
                4,
                1,
                np.asarray([x], dtype=np.float64),
            )[0]
        psi = _dbvalu_local_np(local_ty, wx0[None, :], 4, 0, np.asarray([y], dtype=np.float64))[0]
        psi_r = _dbvalu_local_np(local_ty, wx1[None, :], 4, 0, np.asarray([y], dtype=np.float64))[0]
        psi_z = _dbvalu_local_np(local_ty, wx0[None, :], 4, 1, np.asarray([y], dtype=np.float64))[0]
        generic = spline.ev_many(
            np.asarray([x], dtype=np.float64),
            np.asarray([y], dtype=np.float64),
            ((0, 0), (1, 0), (0, 1)),
        )
        print(
            "[debug] "
            f"idx={idx} start_x={start_x} start_y={start_y} "
            f"manual=({psi:.17e}, {psi_r:.17e}, {psi_z:.17e}) "
            f"generic=({float(generic[0][0]):.17e}, {float(generic[1][0]):.17e}, {float(generic[2][0]):.17e})"
        )
        print(f"[debug] local_tx={np.array2string(local_tx[0], precision=17)}")
        print(f"[debug] local_ty={np.array2string(local_ty[0], precision=17)}")
        print(f"[debug] coeffs_C={int(coeffs.flags.c_contiguous)} coeffs_F={int(coeffs.flags.f_contiguous)}")


def _debug_raw_coeff_read(spline, r: np.ndarray, z: np.ndarray, idx: int) -> None:
    import cupy as cp

    tx, ty, bcoef = spline._cupy_arrays()  # noqa: SLF001
    x = float(r[idx])
    y = float(z[idx])
    start_x = int(_local_start_np(spline.tx, spline.x.size, 4, np.asarray([x], dtype=np.float64))[0])
    start_y = int(_local_start_np(spline.ty, spline.y.size, 4, np.asarray([y], dtype=np.float64))[0])
    stride0 = int(bcoef.strides[0] // bcoef.dtype.itemsize)
    stride1 = int(bcoef.strides[1] // bcoef.dtype.itemsize)
    manual = np.asarray(spline.bcoef[start_x : start_x + 4, start_y : start_y + 4], dtype=np.float64)
    gathered = cp.asnumpy(bcoef[start_x : start_x + 4, start_y : start_y + 4])
    flat = cp.asnumpy(bcoef.ravel())
    linear = np.empty((4, 4), dtype=np.float64)
    for ix in range(4):
        for iy in range(4):
            linear[ix, iy] = flat[(start_x + ix) * stride0 + (start_y + iy) * stride1]
    c_linear = np.empty((4, 4), dtype=np.float64)
    for ix in range(4):
        for iy in range(4):
            c_linear[ix, iy] = flat[(start_x + ix) * spline.y.size + (start_y + iy)]
    print(
        "[debug-raw] "
        f"idx={idx} bcoef_shape={bcoef.shape} strides_elems=({stride0},{stride1}) "
        f"cupy_C={int(bcoef.flags.c_contiguous)} cupy_F={int(bcoef.flags.f_contiguous)}"
    )
    print(f"[debug-raw] manual_block=\n{np.array2string(manual, precision=17)}")
    print(f"[debug-raw] cupy_slice=\n{np.array2string(gathered, precision=17)}")
    print(f"[debug-raw] linear_stride_block=\n{np.array2string(linear, precision=17)}")
    print(f"[debug-raw] linear_C_block=\n{np.array2string(c_linear, precision=17)}")


if __name__ == "__main__":
    raise SystemExit(main())
