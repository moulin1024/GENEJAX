"""Standalone static-RHS diagnostic for the Python GENEX path.

The full GENEX static Vlasov RHS uses mesh/equilibrium tensors that are not yet
exported by the Python equilibrium-domain path. This diagnostic computes the
complete static RHS currently represented in ``vlasov.timestep.jax_cpu`` and
records the remaining GENEX terms as missing inputs in the output metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import h5py
import jax.numpy as jnp
import numpy as np

from vlasov.initialization import initialize, load_config
from vlasov.timestep.jax_cpu import (
    BoundaryConditionConfig,
    CpuFieldEquationSolver,
    FieldSolveConfig,
    JaxState,
    TimeSteppingConfig,
    _to_jax_state,
    build_runtime_context,
    step_evolve_jax,
    step_finish,
)


MISSING_GENEX_STATIC_RHS_TERMS = (
    "perpendicular Arakawa Poisson brackets [phi, f], [phi, |B|], [|B|, A_parallel], and related vspectral moments",
    "magnetic-curvature terms using curl_normb_y and metric derivatives",
    "grad-|B| terms using dabsBdx/dy/dz",
    "H2 second-order Hamiltonian derivatives from perpendicular phi gradients",
    "A_parallel flutter terms and B_parallel static terms",
    "xz, parallel, and velocity-space hyperdiffusion with GENEX buffer-zone prefactors",
    "fourth-order parallel centered-difference maps k +/- 1 and k +/- 2",
    "target-connection masks and GENEX is_compute/buf_zone classifications",
)


def _ensure_mpl_cache() -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


def _load_time_config(config_path: Path) -> TimeSteppingConfig:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    section = raw.get("time_stepping", {})
    field_section = section.get("field_solve", {})
    boundary_section = section.get("boundary_condition", {})
    return TimeSteppingConfig(
        n_steps=0,
        output_h5=Path(section.get("output_h5", "vlasov_timestep_state.h5")),
        field_solve=FieldSolveConfig(
            enabled=bool(field_section.get("enabled", True)),
            coefficient=float(field_section.get("coefficient", 1.0)),
            lambda_value=float(field_section.get("lambda_value", 0.0)),
            boundary=str(field_section.get("boundary", "genex-dirichlet")),
        ),
        boundary_condition=BoundaryConditionConfig(
            type=str(boundary_section.get("type", section.get("boundary", "genex-dirichlet"))),
        ),
    )


def apply_genex_noise_perturbation(state: JaxState, compute_points: Any, *, amplitude: float, seed: int) -> JaxState:
    """Apply GENEX-style multiplicative positive noise on compute points."""
    if amplitude == 0.0:
        return state
    distribution = np.asarray(state.distribution)
    rng = np.random.default_rng(int(seed))
    factors = np.ones_like(distribution)
    compute = np.asarray(compute_points, dtype=np.int64)
    factors[:, :, compute, :, :] += float(amplitude) * rng.random(distribution[:, :, compute, :, :].shape)
    return JaxState(
        distribution=jnp.asarray(distribution * factors),
        density=state.density,
        temperature=state.temperature,
        electrostatic_potential=state.electrostatic_potential,
        parallel_vector_potential=state.parallel_vector_potential,
        parallel_magnetic_perturbation=state.parallel_magnetic_perturbation,
        parallel_electric_field=state.parallel_electric_field,
    )


def compute_static_rhs(
    config_path: Path,
    *,
    noise_amplitude: float = 0.0,
    noise_seed: int = 1,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    init_config = load_config(config_path)
    time_config = _load_time_config(config_path)
    init = initialize(init_config)
    initial_state = _to_jax_state(init)
    context = build_runtime_context(init, time_config.boundary_condition)
    initial_state = apply_genex_noise_perturbation(
        initial_state,
        context.compute_points,
        amplitude=float(noise_amplitude),
        seed=int(noise_seed),
    )
    solver = CpuFieldEquationSolver(init, time_config.field_solve)

    state, field_solve_time = step_finish(initial_state, initial_state, context, solver, init)
    rhs = step_evolve_jax(
        init,
        state,
        context,
        solver,
        jnp.asarray(init.velocity_grid.vp_weights),
        jnp.asarray(init.velocity_grid.mu_weights),
    )

    rhs_distribution = np.asarray(rhs.distribution)
    rhs_density = np.asarray(rhs.density)
    rhs_temperature = np.asarray(rhs.temperature)
    metadata: dict[str, Any] = {
        "config": str(config_path),
        "equilibrium_domain": str(init.mesh.path),
        "fieldline_mapping": str(init.fieldline_mapping.path) if init.fieldline_mapping is not None else None,
        "method": "python-static-rhs-parallel-streaming",
        "genex_operator_reference": "genex/src/operators/vspectral/op_rhs_vlasov_eq_static_vspec_cpu_s.f90",
        "implemented_terms": [
            "field-line-mapped parallel streaming: -v_parallel * d_parallel f",
        ],
        "missing_genex_terms": list(MISSING_GENEX_STATIC_RHS_TERMS),
        "boundary_condition": context.boundary_condition_type,
        "field_solve_boundary": time_config.field_solve.boundary,
        "field_solve_time_s": float(field_solve_time),
        "initial_condition": {
            "initial_perturbation": init.config.initial_condition.initial_perturbation,
            "noise_level": float(init.config.initial_condition.noise_level),
            "noise_seed": int(init.config.initial_condition.noise_seed),
            "use_canonical_maxw": bool(init.config.initial_condition.use_canonical_maxw),
        },
        "noise_perturbation": {
            "enabled": bool(float(noise_amplitude) != 0.0),
            "amplitude": float(noise_amplitude),
            "seed": int(noise_seed),
            "genex_reference_amplitude": 1.0e-3,
        },
        "rhs_distribution_shape": list(rhs_distribution.shape),
        "rhs_distribution_l2": float(np.linalg.norm(rhs_distribution.ravel())),
        "rhs_distribution_linf": float(np.max(np.abs(rhs_distribution))),
        "rhs_density_l2": float(np.linalg.norm(rhs_density.ravel())),
        "rhs_density_linf": float(np.max(np.abs(rhs_density))),
        "rhs_temperature_l2": float(np.linalg.norm(rhs_temperature.ravel())),
        "rhs_temperature_linf": float(np.max(np.abs(rhs_temperature))),
    }
    return init, state, rhs, metadata


def write_rhs_h5(path: Path, init: Any, state: Any, rhs: Any, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.static_rhs.v1"
        h5.create_dataset("r_points", data=init.mesh.point_r)
        h5.create_dataset("z_points", data=init.mesh.point_z)
        h5.create_dataset("active_points", data=init.mesh.active_points)
        h5.create_dataset("boundary_points", data=init.mesh.boundary_points)
        h5.create_dataset("ghost_points", data=init.mesh.ghost_points)
        h5.create_dataset("distribution", data=np.asarray(state.distribution), compression="gzip")
        h5.create_dataset("electrostatic_potential", data=np.asarray(state.electrostatic_potential), compression="gzip")
        h5.create_dataset("parallel_vector_potential", data=np.asarray(state.parallel_vector_potential), compression="gzip")
        h5.create_dataset("rhs_distribution", data=np.asarray(rhs.distribution), compression="gzip")
        h5.create_dataset("rhs_density", data=np.asarray(rhs.density), compression="gzip")
        h5.create_dataset("rhs_temperature", data=np.asarray(rhs.temperature), compression="gzip")
        h5.create_dataset("metadata_json", data=json.dumps(metadata, indent=2), dtype=h5py.string_dtype("utf-8"))


def plot_rhs(path: Path, output: Path, *, phi_index: int = 0) -> None:
    _ensure_mpl_cache()
    import matplotlib.pyplot as plt

    with h5py.File(path, "r") as h5:
        r = np.asarray(h5["r_points"])
        z = np.asarray(h5["z_points"])
        active = np.asarray(h5["active_points"], dtype=np.int64)
        rhs_distribution = np.asarray(h5["rhs_distribution"])
        rhs_density = np.asarray(h5["rhs_density"])

    species = ("ions", "electrons") if rhs_distribution.shape[0] == 2 else tuple(f"species {i}" for i in range(rhs_distribution.shape[0]))
    phi_index = int(phi_index) % int(rhs_distribution.shape[1])
    rhs_dist_l2 = np.sqrt(np.sum(rhs_distribution[:, phi_index] ** 2, axis=(2, 3)))

    fig, axes = plt.subplots(2, len(species), figsize=(5.4 * len(species), 8.4), dpi=220, constrained_layout=True)
    if len(species) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for s, name in enumerate(species):
        plots = (
            ("RHS density", rhs_density[s, phi_index]),
            ("RHS distribution L2 over velocity", rhs_dist_l2[s]),
        )
        for row, (title, values) in enumerate(plots):
            ax = axes[row, s]
            vals = values[active]
            vmax = float(np.max(np.abs(vals))) if vals.size else 0.0
            if row == 0 and vmax > 0.0:
                sc = ax.scatter(r[active], z[active], c=vals, s=3.0, cmap="coolwarm", vmin=-vmax, vmax=vmax, linewidths=0, rasterized=True)
            else:
                sc = ax.scatter(r[active], z[active], c=vals, s=3.0, cmap="magma", linewidths=0, rasterized=True)
            ax.set_title(f"{name}: {title}")
            ax.set_xlabel("R")
            ax.set_ylabel("Z")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, lw=0.25, alpha=0.25)
            fig.colorbar(sc, ax=ax)

    fig.suptitle(f"Static RHS diagnostic, phi index {phi_index}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("case/tcv-21/vlasov_config.json"))
    parser.add_argument("--output-h5", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--noise-amplitude", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=1)
    args = parser.parse_args(argv)

    output_h5 = args.output_h5 or args.config.parent / "vlasov_static_rhs.h5"
    plot_path = args.plot or args.config.parent / "vlasov_static_rhs.png"

    init, state, rhs, metadata = compute_static_rhs(
        args.config,
        noise_amplitude=float(args.noise_amplitude),
        noise_seed=int(args.noise_seed),
    )
    write_rhs_h5(output_h5, init, state, rhs, metadata)
    plot_rhs(output_h5, plot_path, phi_index=args.phi_index)

    payload = {**metadata, "output_h5": str(output_h5), "plot": str(plot_path)}
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
