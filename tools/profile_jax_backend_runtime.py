"""Profile the JAX-first runtime and static RHS subsystem."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refactor.runtime.context import build_static_context_from_ref
from refactor.runtime.jax_backend import build_jax_static_context, initialize_jax_state
from refactor.runtime.jax_backend.integrator import make_solver_state, rk4_step_jax
from refactor.runtime.jax_backend.operators import static_rhs_jax
from refactor.runtime.operators.vlasov_rhs import (
    _jax_arakawa,
    _jax_prepare_field_terms,
    _jax_vp_terms_all,
    _jax_xz_distribution_stencils,
    _jax_xz_distribution_stencils_and_arakawa,
    _jax_y_first_hyper,
)


def _block(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            _block(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block(item)


def _time_call(fn, *, repeats: int) -> dict[str, Any]:
    times = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        value = fn()
        _block(value)
        times.append(time.perf_counter() - t0)
    return {
        "times_s": times,
        "mean_s": float(np.mean(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
    }


def _profile_static_subsystem(state, static, host_context, *, sample_planes: int, repeats: int) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    arrays = static.static_arrays
    prefactors = static.static_prefactors
    f = state.f
    phi = state.phi
    apar = state.apar
    bpar = state.bpar
    n_phi = int(f.shape[0])
    sample_planes = max(1, min(int(sample_planes), n_phi))
    f_sample = f[:sample_planes]
    phi_sample = phi[:sample_planes]
    apar_sample = apar[:sample_planes]
    bpar_sample = bpar[:sample_planes]

    gyro = host_context.run.gyrokinetic_system
    scheme = host_context.run.numerical_scheme
    with_bpar = bool(gyro.with_bpar)
    with_em_flutter = bool(gyro.with_em_flutter)
    with_nlin_polarization = bool(gyro.with_nlin_polarization)
    with_hyp_y = float(scheme.hyp_y) != 0.0
    with_hyp_xz = float(scheme.hyp_xz) != 0.0
    with_hyp_vp = float(scheme.hyp_vp) != 0.0
    with_buffer_diffusion = bool(np.any(np.asarray(arrays["prefac_buffer"])))

    def one_field_terms(phi_plane, apar_plane, bpar_plane):
        return _jax_prepare_field_terms(
            phi_plane,
            apar_plane,
            bpar_plane,
            arrays,
            prefactors,
            with_bpar=with_bpar,
            with_nlin_polarization=with_nlin_polarization,
        )

    field_terms_kernel = jax.jit(jax.vmap(one_field_terms, in_axes=(0, 0, 0)))

    def y_one_species(f_species):
        n_mesh, n_vp, n_mu = f_species.shape
        flat = jnp.reshape(f_species, (n_mesh, n_vp * n_mu))
        return _jax_y_first_hyper(
            flat,
            arrays["maps"],
            arrays["y_prefac"],
            with_hyp_y=with_hyp_y,
        )

    y_kernel = jax.jit(jax.vmap(jax.vmap(y_one_species, in_axes=0), in_axes=0))

    def vp_one_species(f_species):
        return _jax_vp_terms_all(
            f_species,
            prefactors["prefac_cd_vp"],
            prefactors["prefac_hyp_vp"],
            with_hyp_vp=with_hyp_vp,
        )

    vp_kernel = jax.jit(jax.vmap(jax.vmap(vp_one_species, in_axes=0), in_axes=0))

    def xz_one_mu(f_mu):
        return _jax_xz_distribution_stencils(
            f_mu,
            arrays["neighbor"],
            prefactors["prefac_cd_xz"],
            prefactors["prefac_hyp_xz"],
            arrays["prefac_buffer"][:, None],
            with_hyp_xz=with_hyp_xz,
            with_buffer_diffusion=with_buffer_diffusion,
        )

    xz_kernel = jax.jit(
        jax.vmap(
            jax.vmap(
                lambda f_species: jax.vmap(xz_one_mu, in_axes=2, out_axes=2)(f_species),
                in_axes=0,
            ),
            in_axes=0,
        )
    )

    def arakawa_one_species(f_species, species_params, phi_plane, apar_plane, bpar_plane, field_terms):
        mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        if with_em_flutter:
            prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        else:
            prefac_flutter_xyz = jnp.asarray(0.0, dtype=f_species.dtype)
        vp_row = arrays["vp"][None, :]

        def mu_body(m_index):
            mu_value = arrays["mu"][m_index]
            zeta_base = (
                charge * phi_plane[:, None]
                - prefac_flutter_xyz * apar_plane[:, None] * vp_row
                + mass * field_terms["h2"][:, None]
            )
            if with_bpar:
                zeta_base = zeta_base + prefac_bpar * mu_value * bpar_plane[:, None]
            return _jax_arakawa(zeta_base, f_species[:, :, m_index], arrays["neighbor"])

        return jax.vmap(mu_body)(jnp.arange(f_species.shape[2]))

    def arakawa_one_plane(f_plane, phi_plane, apar_plane, bpar_plane):
        field_terms = one_field_terms(phi_plane, apar_plane, bpar_plane)
        return jax.vmap(
            lambda f_species, species_params: arakawa_one_species(
                f_species,
                species_params,
                phi_plane,
                apar_plane,
                bpar_plane,
                field_terms,
            ),
            in_axes=(0, 0),
        )(f_plane, static.static_species_params)

    arakawa_kernel = jax.jit(jax.vmap(arakawa_one_plane, in_axes=(0, 0, 0, 0)))

    def fused_xz_arakawa_one_species(f_species, species_params, phi_plane, apar_plane, bpar_plane, field_terms):
        mass, charge, temp_scaling, prefac_bpar, with_em_flutter_param = species_params
        if with_em_flutter:
            prefac_flutter_xyz = with_em_flutter_param * jnp.sqrt(2.0 * temp_scaling / mass) * charge
        else:
            prefac_flutter_xyz = jnp.asarray(0.0, dtype=f_species.dtype)
        vp_row = arrays["vp"][None, :]

        def mu_body(m_index):
            mu_value = arrays["mu"][m_index]
            zeta_base = (
                charge * phi_plane[:, None]
                - prefac_flutter_xyz * apar_plane[:, None] * vp_row
                + mass * field_terms["h2"][:, None]
            )
            if with_bpar:
                zeta_base = zeta_base + prefac_bpar * mu_value * bpar_plane[:, None]
            return _jax_xz_distribution_stencils_and_arakawa(
                zeta_base,
                f_species[:, :, m_index],
                arrays["neighbor"],
                prefactors["prefac_cd_xz"],
                prefactors["prefac_hyp_xz"],
                arrays["prefac_buffer"][:, None],
                with_hyp_xz=with_hyp_xz,
                with_buffer_diffusion=with_buffer_diffusion,
            )

        return jax.vmap(mu_body)(jnp.arange(f_species.shape[2]))

    def fused_xz_arakawa_one_plane(f_plane, phi_plane, apar_plane, bpar_plane):
        field_terms = one_field_terms(phi_plane, apar_plane, bpar_plane)
        return jax.vmap(
            lambda f_species, species_params: fused_xz_arakawa_one_species(
                f_species,
                species_params,
                phi_plane,
                apar_plane,
                bpar_plane,
                field_terms,
            ),
            in_axes=(0, 0),
        )(f_plane, static.static_species_params)

    fused_xz_arakawa_kernel = jax.jit(jax.vmap(fused_xz_arakawa_one_plane, in_axes=(0, 0, 0, 0)))

    report = {
        "schema": "genejax.profile.static_rhs_subsystem.v1",
        "note": (
            "Subsystem entries are diagnostic microprofiles on sampled phi planes. "
            "They materialize selected intermediate outputs and are not additive with full_static_rhs_jax."
        ),
        "n_phi": n_phi,
        "sample_planes": sample_planes,
        "sample_scale_to_full_phi": float(n_phi / sample_planes),
    }

    # Compile once before timed repeats.
    for value in (
        static_rhs_jax(f, phi, apar, bpar, static),
        field_terms_kernel(phi_sample, apar_sample, bpar_sample),
        y_kernel(f_sample),
        vp_kernel(f_sample),
        xz_kernel(f_sample),
        arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample),
        fused_xz_arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample),
    ):
        _block(value)

    report["full_static_rhs_jax"] = _time_call(
        lambda: static_rhs_jax(f, phi, apar, bpar, static),
        repeats=repeats,
    )
    for label, fn in (
        ("field_terms_sample", lambda: field_terms_kernel(phi_sample, apar_sample, bpar_sample)),
        ("distribution_y_map_sample", lambda: y_kernel(f_sample)),
        ("distribution_vp_terms_sample", lambda: vp_kernel(f_sample)),
        ("distribution_xz_stencils_sample", lambda: xz_kernel(f_sample)),
        ("arakawa_sample", lambda: arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample)),
        (
            "fused_xz_stencils_arakawa_sample",
            lambda: fused_xz_arakawa_kernel(f_sample, phi_sample, apar_sample, bpar_sample),
        ),
    ):
        entry = _time_call(fn, repeats=repeats)
        entry["extrapolated_full_phi_mean_s"] = entry["mean_s"] * report["sample_scale_to_full_phi"]
        report[label] = entry
    return report


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _print_report(report: dict[str, Any]) -> None:
    print("JAX backend profile")
    print(f"shape: {tuple(report['shape'])}")
    print(
        "solvers: "
        f"field={report['solvers']['field_solver']} "
        f"ohms={report['solvers']['ohms_law_backend']}"
    )
    print(f"setup: {report['setup_s']:.6f}s")
    print(f"warmup: {', '.join(f'{x:.6f}' for x in report['warmup_times_s'])}")
    print(
        "measured step: "
        f"mean={report['step_mean_s']:.6f}s "
        f"min={report['step_min_s']:.6f}s "
        f"max={report['step_max_s']:.6f}s"
    )
    print("\nStatic RHS subsystem")
    static = report["static_subsystem"]
    print(static["note"])
    print(f"sample planes: {static['sample_planes']} / {static['n_phi']}")
    print(f"full_static_rhs_jax mean: {static['full_static_rhs_jax']['mean_s']:.6f}s")
    for key in (
        "field_terms_sample",
        "distribution_y_map_sample",
        "distribution_vp_terms_sample",
        "distribution_xz_stencils_sample",
        "arakawa_sample",
        "fused_xz_stencils_arakawa_sample",
    ):
        item = static[key]
        print(
            f"{key:34s} sample_mean={item['mean_s']:.6f}s "
            f"full_phi_est={item['extrapolated_full_phi_mean_s']:.6f}s"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("run_genex/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("run_genex/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("run_genex/TCV-X21.nc"))
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--field-solver",
        choices=("iterative", "direct", "jax_direct"),
        default="iterative",
        help="Field solver backend used by the JAX runtime profile.",
    )
    parser.add_argument(
        "--ohms-law-backend",
        choices=("iterative", "direct", "jax_direct"),
        default=None,
        help="Ohm-law solver backend. Defaults to --field-solver.",
    )
    parser.add_argument("--static-repeats", type=int, default=3)
    parser.add_argument("--static-sample-planes", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    state = initialize_jax_state(context, static)
    ohms_law_backend = args.field_solver if args.ohms_law_backend is None else args.ohms_law_backend
    solver = make_solver_state(
        context,
        field_solver=args.field_solver,
        ohms_law_backend=ohms_law_backend,
    )
    _block(state)
    setup_s = time.perf_counter() - t0

    warmup_times = []
    for _ in range(int(args.warmup_steps)):
        t0 = time.perf_counter()
        state, solver, _ = rk4_step_jax(state, static, solver)
        _block(state)
        warmup_times.append(time.perf_counter() - t0)

    step_times = []
    for _ in range(int(args.steps)):
        t0 = time.perf_counter()
        state, solver, _ = rk4_step_jax(state, static, solver)
        _block(state)
        step_times.append(time.perf_counter() - t0)

    report = {
        "schema": "genejax.profile.jax_backend_runtime.v1",
        "params": args.params,
        "mesh": args.mesh,
        "equilibrium": args.equilibrium,
        "solvers": {
            "field_solver": args.field_solver,
            "ohms_law_backend": ohms_law_backend,
        },
        "shape": tuple(int(x) for x in state.f.shape),
        "setup_s": setup_s,
        "warmup_times_s": warmup_times,
        "step_times_s": step_times,
        "step_mean_s": float(np.mean(step_times)),
        "step_min_s": float(np.min(step_times)),
        "step_max_s": float(np.max(step_times)),
        "static_subsystem": _profile_static_subsystem(
            state,
            static,
            context,
            sample_planes=args.static_sample_planes,
            repeats=args.static_repeats,
        ),
    }
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
