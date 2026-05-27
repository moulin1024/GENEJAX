"""Read the small GENEX parameter subset needed by the functional runtime."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .types import (
    CollisionConfig,
    FieldSolveConfig,
    GyrokineticSystemConfig,
    InitialConditionConfig,
    MMSConfig,
    MeshConfig,
    NormalizationConfig,
    NumericalSchemeConfig,
    NumericalEquilibriumConfig,
    ProfileConfig,
    RunConfig,
    SineProfileConfig,
    SpeciesConfig,
    TimeLoopConfig,
)


_ASSIGNMENT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _strip_comment(line: str) -> str:
    in_quote = False
    quote_char = ""
    out = []
    for char in line:
        if char in {"'", '"'}:
            if in_quote and char == quote_char:
                in_quote = False
            elif not in_quote:
                in_quote = True
                quote_char = char
        if char == "!" and not in_quote:
            break
        out.append(char)
    return "".join(out).strip()


def _split_values(text: str) -> list[str]:
    values: list[str] = []
    current: list[str] = []
    in_quote = False
    quote_char = ""
    for char in text:
        if char in {"'", '"'}:
            if in_quote and char == quote_char:
                in_quote = False
            elif not in_quote:
                in_quote = True
                quote_char = char
            current.append(char)
        elif char == "," and not in_quote:
            if current:
                values.extend(_split_whitespace_values("".join(current)))
                current = []
        else:
            current.append(char)
    if current:
        values.extend(_split_whitespace_values("".join(current)))
    return values


def _split_whitespace_values(text: str) -> list[str]:
    out: list[str] = []
    current: list[str] = []
    in_quote = False
    quote_char = ""
    for char in text.strip():
        if char in {"'", '"'}:
            if in_quote and char == quote_char:
                in_quote = False
            elif not in_quote:
                in_quote = True
                quote_char = char
            current.append(char)
        elif char.isspace() and not in_quote:
            if current:
                out.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        out.append("".join(current))
    return out


def _parse_scalar(token: str) -> Any:
    value = token.strip().rstrip(",")
    lower = value.lower()
    if lower in {".true.", "true"}:
        return True
    if lower in {".false.", "false"}:
        return False
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    numeric = value.replace("D", "E").replace("d", "e")
    try:
        if any(ch in numeric for ch in (".", "e", "E")):
            return float(numeric)
        return int(numeric)
    except ValueError:
        return value


def read_namelist_subset(path: Path) -> dict[str, dict[str, Any]]:
    """Parse simple ``&group`` assignments from a GENEX params file."""

    groups: dict[str, dict[str, Any]] = {}
    current_group: str | None = None
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = _strip_comment(raw_line)
        if not line:
            continue
        if line.startswith("&"):
            current_group = line[1:].strip()
            groups.setdefault(current_group, {})
            continue
        if line == "/":
            current_group = None
            continue
        if current_group is None:
            continue
        match = _ASSIGNMENT_RE.match(line)
        if not match:
            continue
        key, value_text = match.groups()
        values = [_parse_scalar(value) for value in _split_values(value_text)]
        groups[current_group][key] = values[0] if len(values) == 1 else tuple(values)
    return groups


def _get(group: dict[str, Any], key: str, default: Any) -> Any:
    return group[key] if key in group else default


def read_run_config(path: Path) -> RunConfig:
    """Read a functional ``RunConfig`` from the current GENEX params schema."""

    path = Path(path)
    groups = read_namelist_subset(path)
    normalization = groups.get("params_normalization", {})
    mesh = groups.get("params_mesh", {})
    numerical = groups.get("equi_numerical_params", {})
    species = groups.get("params_species", {})
    time_loop = groups.get("params_time_loop", {})
    mms = groups.get("params_mms", {})
    gyro = groups.get("params_gyrokinetic_system", {})
    numerical_scheme = groups.get("params_numerical_scheme", {})
    collisions = groups.get("params_collisions", {})
    initial = groups.get("params_initial_condition", {})
    field_solve = groups.get("params_field_solve", {})

    masses = tuple(float(v) for v in _as_tuple(_get(species, "masses", ())))
    charges = tuple(float(v) for v in _as_tuple(_get(species, "charges", ())))
    names = tuple(str(v) for v in _as_tuple(_get(species, "names", ())))
    species_configs = tuple(
        _species_config_from_files(name=name, mass=mass, charge=charge, base_dir=path.parent)
        for name, mass, charge in zip(names, masses, charges, strict=True)
    )

    run = RunConfig(
        normalization=NormalizationConfig(
            l_ref=float(_get(normalization, "L_ref", 1.0)),
            b_ref=float(_get(normalization, "B_ref", 1.0)),
            t_ref=float(_get(normalization, "T_ref", 1.0)),
            n_ref=float(_get(normalization, "n_ref", 1.0)),
            m_ref=float(_get(normalization, "m_ref", 1.0)),
        ),
        mesh=MeshConfig(
            equilibrium_type=int(_get(mesh, "equilibrium_type", 3)),
            spacing_rz=float(_get(mesh, "spacing_RZ", 0.0)),
            n_points_phi=int(_get(mesh, "n_points_phi", 1)),
            n_points_vp=int(_get(mesh, "n_points_vp", 0)),
            n_points_mu=int(_get(mesh, "n_points_mu", 0)),
            n_points_sp=int(_get(mesh, "n_points_sp", len(species_configs))),
            length_vp=float(_get(mesh, "length_vp", 0.0)),
            length_mu=float(_get(mesh, "length_mu", 0.0)),
            quad_type_vp=str(_get(mesh, "quad_type_vp", "")),
            grid_type_mu=str(_get(mesh, "grid_type_mu", "")),
            n_levels=int(_get(mesh, "n_levels", 1)),
            int_order=int(_get(mesh, "int_order", 3)),
        ),
        numerical_equilibrium=NumericalEquilibriumConfig(
            equilibrium_case=str(_get(numerical, "equilibrium_case", "")),
            path_to_netcdf=Path(str(_get(numerical, "path_to_netcdf", "."))),
            flip_z=bool(_get(numerical, "flip_Z", True)),
            rhomin=float(_get(numerical, "rhomin", 0.0))
            if bool(_get(numerical, "set_rhomin", False))
            else None,
            set_rhomin=bool(_get(numerical, "set_rhomin", False)),
                set_exclusion_polygon=bool(_get(numerical, "set_exclusion_polygon", False)),
        ),
        mms=MMSConfig(
            omega=float(_get(mms, "omega", 2.0 * np.pi)),
            npol=int(_get(mms, "npol", 1)),
            ntor=int(_get(mms, "ntor", 1)),
            nrad=int(_get(mms, "nrad", 1)),
            q=float(_get(mms, "q", 0.854)),
            minor_r=float(_get(mms, "minor_r", 0.365)),
            shear=float(_get(mms, "shear", 2.184)),
            ell_ax1=float(_get(mms, "ell_ax1", 1.397e-1)),
            ell_ax2=float(_get(mms, "ell_ax2", 7.208e-2)),
            rho_min=float(_get(mms, "rho_min", 0.1)),
            rho_max=float(_get(mms, "rho_max", 0.5)),
        ),
        species=species_configs,
        time_loop=TimeLoopConfig(
            dt=float(_get(time_loop, "dt", 0.0)),
            n_timesteps=int(_get(time_loop, "n_timesteps", 0)),
            steps_diagnostics=int(_get(time_loop, "steps_diagnostics", 0)),
            steps_checkpoint=int(_get(time_loop, "steps_checkpoint", 0)),
            time_stepping_scheme=str(_get(time_loop, "time_stepping_scheme", "")),
            start_from_checkpoint=bool(_get(time_loop, "start_from_checkpoint", False)),
            run_mms=bool(_get(time_loop, "run_mms", False)),
        ),
        gyrokinetic_system=GyrokineticSystemConfig(
            # GENEX defaults electromagnetic flutter to enabled; MMS source
            # terms are generated for that default unless the namelist says
            # otherwise.
            with_em_flutter=bool(_get(gyro, "with_em_flutter", True)),
            with_nlin_polarization=bool(_get(gyro, "with_nlin_polarization", True)),
            with_bpar=bool(_get(gyro, "with_bpar", False)),
        ),
        numerical_scheme=NumericalSchemeConfig(
            hyp_y=float(_get(numerical_scheme, "hyp_y", 0.0)),
            hyp_xz=float(_get(numerical_scheme, "hyp_xz", 0.0)),
            hyp_vp=float(_get(numerical_scheme, "hyp_vp", 0.0)),
            buf_zone_size=int(_get(numerical_scheme, "buf_zone_size", 2)),
            buf_zone_strength=float(_get(numerical_scheme, "buf_zone_strength", 1.0)),
            buf_zone_size_axis=int(_get(numerical_scheme, "buf_zone_size_axis", 0)),
            buf_zone_strength_axis=float(_get(numerical_scheme, "buf_zone_strength_axis", 1.0)),
        ),
        collisions=CollisionConfig(
            coll_type=str(_get(collisions, "coll_type", "none")),
            relx_type=str(_get(collisions, "relx_type", "em")),
            dens_floor=float(_get(collisions, "dens_floor", np.finfo(float).eps)),
            temp_floor=float(_get(collisions, "temp_floor", np.finfo(float).eps)),
        ),
        initial_condition=InitialConditionConfig(
            initial_perturbation=str(_get(initial, "initial_perturbation", "none")),
            use_canonical_maxw=bool(_get(initial, "use_canonical_maxw", False)),
            noise_level=float(_get(initial, "noise_level", 1.0e-3)),
            noise_seed=int(_get(initial, "noise_seed", 1)),
        ),
        field_solve=FieldSolveConfig(
            smoother=str(_get(field_solve, "smoother", "GSRB")),
            maxiter=int(_get(field_solve, "maxiter", 15)),
        ),
        metadata={
            "schema": "genejax.refactor.runtime.run_config.v1",
            "source_path": str(path),
            "groups": tuple(sorted(groups)),
        },
    )
    return run


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    if value == ():
        return ()
    return (value,)


def _species_config_from_files(
    *,
    name: str,
    mass: float,
    charge: float,
    base_dir: Path,
) -> SpeciesConfig:
    profile_path = base_dir / f"params_{name}.txt"
    if not profile_path.exists():
        return SpeciesConfig(name=name, mass=mass, charge=charge)

    groups = read_namelist_subset(profile_path)
    species = groups.get("params_species_config", {})
    density_sine = groups.get("params_profile_sine_dens", {})
    temp_sine = groups.get("params_profile_sine_temp", {})
    profile = ProfileConfig(
        density_type=str(_get(species, "profile_type_dens", "uniform")),
        temperature_type=str(_get(species, "profile_type_temp", "uniform")),
        density=float(_get(species, "density", 1.0)),
        temperature=float(_get(species, "temperature", 1.0)),
        density_sine=_sine_profile(density_sine),
        temperature_sine=_sine_profile(temp_sine),
    )
    return SpeciesConfig(
        name=name,
        mass=mass,
        charge=charge,
        temp_scaling=float(_get(species, "temp_scaling", 1.0)),
        dist_initial_type=str(_get(species, "dist_initial_type", "maxw")),
        is_isotropic=bool(_get(species, "is_isotropic", True)),
        profile=profile,
    )


def _sine_profile(group: dict[str, Any]) -> SineProfileConfig:
    return SineProfileConfig(
        rho_min=float(_get(group, "rho_min", 0.0)),
        rho_max=float(_get(group, "rho_max", 1.0)),
        amp_min=float(_get(group, "amp_min", 1.0)),
        amp_max=float(_get(group, "amp_max", 1.0)),
    )
