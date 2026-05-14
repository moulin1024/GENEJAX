#!/usr/bin/env python3
"""Synthetic and restart consistency audit for the GENEX B_parallel moment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.moments import compute_b_parallel_rhs, species_prefac_b_bpar, species_prefac_bps
from vlasov.timestep.timestep import BoundaryConditionConfig, _to_jax_state, build_runtime_context

jax.config.update("jax_enable_x64", True)


def numpy_b_parallel_rhs(
    distribution: np.ndarray,
    *,
    absB: np.ndarray,
    curl_normb_y: np.ndarray,
    vp: np.ndarray,
    mu: np.ndarray,
    vp_weights: np.ndarray,
    mu_weights: np.ndarray,
    prefac_bps: np.ndarray,
    prefac_b_bpar: np.ndarray,
) -> np.ndarray:
    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    area = (
        np.pi
        * vp_weights[v]
        * mu_weights[m]
        * (absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p])
    )
    return np.sum(distribution * area * mu[m] * prefac_b_bpar[s], axis=(0, 3, 4))


def _metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    diff = np.asarray(candidate - reference, dtype=np.float64)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    ref_scale = max(float(np.max(np.abs(reference))) if reference.size else 0.0, 1.0e-300)
    return {
        "shape": list(candidate.shape),
        "max_abs": max_abs,
        "max_rel": max_abs / ref_scale,
        "reference_norm": float(np.linalg.norm(reference.ravel())),
        "candidate_norm": float(np.linalg.norm(candidate.ravel())),
    }


def synthetic(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(int(args.seed))
    n_species, n_phi, n_points, n_vp, n_mu = 3, 5, 17, 7, 6
    distribution = 0.2 + rng.random((n_species, n_phi, n_points, n_vp, n_mu))
    absB = 0.7 + rng.random(n_points)
    curl_normb_y = 0.05 * rng.normal(size=n_points)
    vp = np.linspace(-3.0, 3.0, n_vp)
    mu = 0.15 + np.linspace(0.0, 4.0, n_mu)
    vp_weights = 0.1 + rng.random(n_vp)
    mu_weights = 0.1 + rng.random(n_mu)
    species = tuple(
        SimpleNamespace(
            mass=float(0.5 + rng.random()),
            charge=float((-1.0) ** i * (0.8 + rng.random())),
            temp_scaling=float(0.4 + rng.random()),
        )
        for i in range(n_species)
    )
    normalization = SimpleNamespace(rho_ref=0.013, l_ref=0.9, beta_ref=0.0043)
    prefac_bps = np.asarray(species_prefac_bps(species, normalization))
    prefac_b_bpar = np.asarray(species_prefac_b_bpar(species, normalization))
    reference = numpy_b_parallel_rhs(
        distribution,
        absB=absB,
        curl_normb_y=curl_normb_y,
        vp=vp,
        mu=mu,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
        prefac_bps=prefac_bps,
        prefac_b_bpar=prefac_b_bpar,
    )
    context = SimpleNamespace(vp=jnp.asarray(vp), mu=jnp.asarray(mu))
    mesh = SimpleNamespace(point_absB=absB, point_curl_normb_y=curl_normb_y)
    config = SimpleNamespace(species=species, normalization=normalization)
    candidate = np.asarray(
        compute_b_parallel_rhs(
            distribution=jnp.asarray(distribution),
            mesh=mesh,
            config=config,
            context=context,
            vp_weights=jnp.asarray(vp_weights),
            mu_weights=jnp.asarray(mu_weights),
        )
    )
    metrics = {"schema": "genejax.bpar_moment_audit.v1", "case": "synthetic", **_metrics(reference, candidate)}
    print(json.dumps(metrics, indent=2))
    return 0 if metrics["max_abs"] <= args.atol or metrics["max_rel"] <= args.rtol else 1


def restart(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    restart_path = args.restart or config.output_h5
    if not restart_path.is_absolute() and not restart_path.exists():
        restart_path = args.config.parent / restart_path
    init = load_device_restart_h5(restart_path, config)
    state = _to_jax_state(init)
    context = build_runtime_context(init, BoundaryConditionConfig())
    vp_weights = init.vp_weights if getattr(init, "vp_weights", None) is not None else init.velocity_grid.vp_weights
    mu_weights = init.mu_weights if getattr(init, "mu_weights", None) is not None else init.velocity_grid.mu_weights
    candidate = np.asarray(
        compute_b_parallel_rhs(
            distribution=state.distribution,
            mesh=init.mesh,
            config=config,
            context=context,
            vp_weights=vp_weights,
            mu_weights=mu_weights,
        )
    )
    reference = numpy_b_parallel_rhs(
        np.asarray(state.distribution),
        absB=np.asarray(init.mesh.point_absB),
        curl_normb_y=np.asarray(init.mesh.point_curl_normb_y),
        vp=np.asarray(context.vp),
        mu=np.asarray(context.mu),
        vp_weights=np.asarray(vp_weights),
        mu_weights=np.asarray(mu_weights),
        prefac_bps=np.asarray(species_prefac_bps(config.species, config.normalization)),
        prefac_b_bpar=np.asarray(species_prefac_b_bpar(config.species, config.normalization)),
    )
    metrics = {
        "schema": "genejax.bpar_moment_audit.v1",
        "case": "restart",
        "restart": str(restart_path),
        **_metrics(reference, candidate),
        "min": float(np.min(candidate)),
        "max": float(np.max(candidate)),
    }
    print(json.dumps(metrics, indent=2))
    return 0 if metrics["max_abs"] <= args.atol or metrics["max_rel"] <= args.rtol else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    syn = sub.add_parser("synthetic")
    syn.add_argument("--seed", type=int, default=1)
    syn.add_argument("--atol", type=float, default=1.0e-12)
    syn.add_argument("--rtol", type=float, default=1.0e-12)
    syn.set_defaults(func=synthetic)

    rst = sub.add_parser("restart")
    rst.add_argument("--config", type=Path, required=True)
    rst.add_argument("--restart", type=Path, default=None)
    rst.add_argument("--atol", type=float, default=1.0e-12)
    rst.add_argument("--rtol", type=float, default=1.0e-12)
    rst.set_defaults(func=restart)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
