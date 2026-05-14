#!/usr/bin/env python3
"""Compute the SEM/GLL geometry risk score for a GLL mesh bundle."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
from numpy.polynomial.legendre import Legendre

try:
    from .basis import differentiation_matrix
except ImportError:  # pragma: no cover - supports direct `python mesh/risk.py`
    from basis import differentiation_matrix


def natural_face_key(face: str) -> tuple[str, int]:
    prefix = "".join(ch for ch in face if not ch.isdigit())
    suffix = "".join(ch for ch in face if ch.isdigit())
    return prefix, int(suffix or 0)


def gll_derivative(order: int) -> np.ndarray:
    if order < 2:
        raise ValueError("order must be >= 2")
    poly = Legendre.basis(order)
    x_ref = np.r_[-1.0, np.sort(poly.deriv().roots()), 1.0]
    return 2.0 * differentiation_matrix(x_ref)


def metric_high_mode_energy(values: np.ndarray) -> float:
    centered = values - float(np.mean(values))
    total = float(np.sum(centered * centered))
    if total <= 1.0e-300:
        return 0.0
    coeff = np.fft.rfft2(centered)
    power = np.abs(coeff) ** 2
    nx, ny = values.shape
    kx = np.fft.fftfreq(nx)[:, None]
    ky = np.fft.rfftfreq(ny)[None, :]
    high = (np.abs(kx) > 0.30) | (np.abs(ky) > 0.30)
    return float(np.sum(power[high]) / np.sum(power))


def block_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    order = x.shape[0] - 1
    d = gll_derivative(order)
    x_xi = d @ x
    y_xi = d @ y
    x_eta = x @ d.T
    y_eta = y @ d.T
    jac = np.abs(x_xi * y_eta - x_eta * y_xi)
    g11 = (x_eta * x_eta + y_eta * y_eta) / np.maximum(jac, 1.0e-300)
    g12 = -(x_xi * x_eta + y_xi * y_eta) / np.maximum(jac, 1.0e-300)
    g22 = (x_xi * x_xi + y_xi * y_xi) / np.maximum(jac, 1.0e-300)

    metric_cos = np.abs(g12 / np.sqrt(np.maximum(g11 * g22, 1.0e-300)))
    trace = g11 + g22
    disc = np.sqrt(np.maximum((g11 - g22) ** 2 + 4.0 * g12 * g12, 0.0))
    lam_min = np.maximum(0.5 * (trace - disc), 1.0e-300)
    lam_max = np.maximum(0.5 * (trace + disc), 1.0e-300)
    aspect = np.sqrt(lam_max / lam_min)
    scaled_jac = 1.0 / np.sqrt(np.maximum(1.0 + (g12 * g12) / np.maximum(g11 * g22 - g12 * g12, 1.0e-300), 1.0))
    high_mode = max(
        metric_high_mode_energy(jac),
        metric_high_mode_energy(g11),
        metric_high_mode_energy(g12),
        metric_high_mode_energy(g22),
    )
    return {
        "min_scaled_jacobian": float(np.min(scaled_jac)),
        "max_metric_cosine": float(np.max(metric_cos)),
        "aspect_ratio": float(np.max(aspect)),
        "jacobian_ratio": float(np.max(jac) / np.min(jac)),
        "metric_high_mode_energy": high_mode,
    }


def risk_score(metrics: dict[str, float], interface_ratio: float) -> float:
    scaled_jacobian_penalty = max(0.0, 0.65 - metrics["min_scaled_jacobian"])
    return (
        2.0 * metrics["max_metric_cosine"]
        + 0.45 * math.log(max(metrics["jacobian_ratio"], 1.0))
        + 2.5 * metrics["metric_high_mode_energy"]
        + 2.0 * scaled_jacobian_penalty
        + 1.5 * max(0.0, interface_ratio - 2.0)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()

    rows = []
    with h5py.File(args.mesh, "r") as h5:
        faces = sorted(h5["faces"].keys(), key=natural_face_key)
        for face in faces:
            group = h5[f"faces/{face}"]
            metrics = block_metrics(np.asarray(group["x"], dtype=float), np.asarray(group["y"], dtype=float))
            interface_ratio = 1.0
            rows.append({
                "face": face,
                "risk_score": risk_score(metrics, interface_ratio),
                "interface_ratio": interface_ratio,
                **metrics,
            })

    rows_sorted = sorted(rows, key=lambda row: row["risk_score"], reverse=True)
    json_path = args.output_json or args.mesh.with_name(args.mesh.stem + "_risk_scores.json")
    csv_path = args.output_csv or args.mesh.with_name(args.mesh.stem + "_risk_scores.csv")
    json_path.write_text(json.dumps(rows_sorted, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_sorted[0].keys()))
        writer.writeheader()
        writer.writerows(rows_sorted)

    print(json.dumps({
        "json": str(json_path),
        "csv": str(csv_path),
        "top": rows_sorted[:12],
    }, indent=2))


if __name__ == "__main__":
    main()
