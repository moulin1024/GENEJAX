"""JAX-side GENEX MMS formula adapters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp

from .types import JaxFieldInputs, JaxStaticContext

if TYPE_CHECKING:
    from refactor.runtime.audit.mms import MMSParameters


def exact_distribution(static: JaxStaticContext, t):
    """Return exact MMS ``f`` in GeneJAX layout ``(phi, species, mesh, vp, mu)``."""

    arrays = static.mms_arrays
    params = _parameters(arrays)
    variables = _kinetic_variables(arrays, params, t)
    geometry = _geometry(arrays)
    root = _source_root(arrays)
    species_sources = {
        "ions": _eval_solution(geometry, "ions", variables, root),
        "electrons": _eval_solution(geometry, "electrons", variables, root),
    }
    return jnp.stack([species_sources[name] for name in static.species_names], axis=1)


def apply_exact_distribution_boundaries(f, static: JaxStaticContext, t):
    """Mirror GENEX MMS boundary replacement for stored distribution cells.

    GENEX ``op_bnd_cond_mms`` writes the manufactured distribution to real-space
    ghost cells and divertor target cells.  GeneJAX does not store the GENEX
    parallel-velocity ghost cells, so this handles the stored real-space part of
    that boundary condition.
    """

    arrays = static.mms_arrays
    exact = exact_distribution(static, t)
    boundary = (arrays["not_ghost"] != 1.0) | (arrays["not_in_target"] != 1.0)
    return jnp.where(boundary[None, None, :, None, None], exact, f)


def exact_fields(static: JaxStaticContext, t) -> dict[str, object]:
    """Return exact MMS field arrays in layout ``(phi, mesh)``."""

    arrays = static.mms_arrays
    params = _parameters(arrays)
    variables = _field_variables(arrays, params, t)
    geometry = _geometry(arrays)
    root = _source_root(arrays)
    return {
        "phi": _eval_solution(geometry, "phi", variables, root),
        "apar": _eval_solution(geometry, "apar", variables, root),
        "bpar": _eval_solution(geometry, "bpar", variables, root),
        "epar": _eval_solution(geometry, "epar", variables, root),
    }


def add_vlasov_sources(rhs, static: JaxStaticContext, t):
    """Add generated MMS Vlasov sources to a kinetic RHS."""

    arrays = static.mms_arrays
    params = _parameters(arrays)
    variables = _kinetic_variables(arrays, params, t)
    geometry = _geometry(arrays)
    root = _source_root(arrays)
    by_species = {
        "ions": _eval_source(geometry, "ions", variables, root),
        "electrons": _eval_source(geometry, "electrons", variables, root),
    }
    source = jnp.stack([by_species[name] for name in static.species_names], axis=1)
    return rhs + source * arrays["is_compute"][None, None, :, None, None]


def add_maxwell_sources(inputs: JaxFieldInputs, static: JaxStaticContext, t) -> JaxFieldInputs:
    """Add generated MMS Maxwell sources and exact target values."""

    arrays = static.mms_arrays
    params = _parameters(arrays)
    variables = _field_variables(arrays, params, t)
    geometry = _geometry(arrays)
    root = _source_root(arrays)
    mask = arrays["is_compute"][None, :]
    sources = {
        "phi": _eval_source(geometry, "phi", variables, root) * mask,
        "apar": _eval_source(geometry, "apar", variables, root) * mask,
        "bpar": _eval_source(geometry, "bpar", variables, root) * mask,
    }
    exact = exact_fields(static, t)
    target = arrays["not_in_target"][None, :] != 1.0
    return inputs._replace(
        b_qn=jnp.where(target, exact["phi"], inputs.b_qn + sources["phi"]),
        b_amps_law=jnp.where(target, exact["apar"], inputs.b_amps_law + sources["apar"]),
        b_bpar=inputs.b_bpar + sources["bpar"],
    )


def add_ohm_source(b_ohm, static: JaxStaticContext, t):
    """Add generated MMS Ohm source and exact target values."""

    arrays = static.mms_arrays
    params = _parameters(arrays)
    variables = _field_variables(arrays, params, t)
    geometry = _geometry(arrays)
    root = _source_root(arrays)
    source = _eval_source(geometry, "epar", variables, root)
    exact = exact_fields(static, t)["epar"]
    target = arrays["not_in_target"][None, :] != 1.0
    return jnp.where(target, exact, b_ohm + source * arrays["is_compute"][None, :])


def vp_terms_with_exact_ghosts(f, static: JaxStaticContext, t):
    """Return GENEX MMS ``vp`` derivative terms with exact ghost-cell values.

    GENEX stores two ghost cells around the parallel-velocity grid and, in MMS
    mode, fills those cells with the manufactured distribution before applying
    the fourth-order centered stencil.  GeneJAX keeps only the physical velocity
    cells, so this helper reconstructs the same ghost values for the stencil
    while preserving the numerical interior ``f``.
    """

    arrays = static.mms_arrays
    params = _parameters(arrays)
    vp = arrays["vp"]
    dv = vp[1] - vp[0]
    ghost_vp = jnp.concatenate(
        (
            vp[:1] - 2.0 * dv,
            vp[:1] - dv,
            vp[-1:] + dv,
            vp[-1:] + 2.0 * dv,
        )
    )
    ghost_exact = _distribution_for_vp(arrays, params, t, ghost_vp, static.species_names)
    f_ext = jnp.concatenate((ghost_exact[:, :, :, :2, :], f, ghost_exact[:, :, :, 2:, :]), axis=3)
    dfdvp = (
        -f_ext[:, :, :, 4:, :] / 12.0
        + 2.0 * f_ext[:, :, :, 3:-1, :] / 3.0
        - 2.0 * f_ext[:, :, :, 1:-3, :] / 3.0
        + f_ext[:, :, :, :-4, :] / 12.0
    ) / dv
    prefac_hyp_vp = static.static_prefactors["prefac_hyp_vp"]
    hyp_vp = -prefac_hyp_vp * (
        f_ext[:, :, :, :-4, :]
        - 4.0 * f_ext[:, :, :, 1:-3, :]
        + 6.0 * f_ext[:, :, :, 2:-2, :]
        - 4.0 * f_ext[:, :, :, 3:-1, :]
        + f_ext[:, :, :, 4:, :]
    )
    return dfdvp, hyp_vp


def exact_boundary_rhs(static: JaxStaticContext, t, quantity: str):
    """Return exact boundary RHS values for one field solve quantity."""

    values = exact_fields(static, t)[quantity]
    return values[:, static.field_solver_arrays["boundary0"]]


def exact_ghost_rhs(static: JaxStaticContext, t, quantity: str):
    """Return exact ghost-row RHS values for one field solve quantity."""

    values = exact_fields(static, t)[quantity]
    return values[:, static.field_solver_arrays["ghost0"]]


def _kinetic_variables(arrays: dict[str, object], params: MMSParameters, t) -> dict[str, object]:
    return _variable_dict(
        arrays,
        params,
        R=arrays["r"][None, :, None, None],
        Z=arrays["z"][None, :, None, None],
        phi=arrays["phi"][:, None, None, None],
        vp=arrays["vp"][None, None, :, None],
        mu=arrays["mu"][None, None, None, :],
        t=t,
    )


def _distribution_for_vp(arrays: dict[str, object], params: MMSParameters, t, vp, species_names):
    variables = _variable_dict(
        arrays,
        params,
        R=arrays["r"][None, :, None, None],
        Z=arrays["z"][None, :, None, None],
        phi=arrays["phi"][:, None, None, None],
        vp=vp[None, None, :, None],
        mu=arrays["mu"][None, None, None, :],
        t=t,
    )
    geometry = _geometry(arrays)
    root = _source_root(arrays)
    by_species = {
        "ions": _eval_solution(geometry, "ions", variables, root),
        "electrons": _eval_solution(geometry, "electrons", variables, root),
    }
    return jnp.stack([by_species[name] for name in species_names], axis=1)


def _field_variables(arrays: dict[str, object], params: MMSParameters, t) -> dict[str, object]:
    return _variable_dict(
        arrays,
        params,
        R=arrays["r"][None, :],
        Z=arrays["z"][None, :],
        phi=arrays["phi"][:, None],
        vp=0.0,
        mu=0.0,
        t=t,
    )


def _variable_dict(
    arrays: dict[str, object],
    params: MMSParameters,
    *,
    R,
    Z,
    phi,
    vp,
    mu,
    t,
) -> dict[str, object]:
    return {
        "R": R,
        "Z": Z,
        "phi": phi,
        "vp": vp,
        "mu": mu,
        "t": t,
        "omega": float(params.omega),
        "npol": int(params.npol),
        "ntor": int(params.ntor),
        "nrad": int(params.nrad),
        "q": float(params.q),
        "minorr": float(params.minor_r),
        "shear": float(params.shear),
        "ellax1": float(params.ell_ax1),
        "ellax2": float(params.ell_ax2),
        "rhomin": float(params.rho_min),
        "rhomax": float(params.rho_max),
        "Lref": float(arrays["Lref"]),
        "rhoref": float(arrays["rhoref"]),
        "betaref": float(arrays["betaref"]),
    }


def _parameters(arrays: dict[str, object]) -> MMSParameters:
    mms_reference = _mms_reference()
    values = arrays["params"]
    return mms_reference.MMSParameters(
        omega=float(values["omega"]),
        npol=int(values["npol"]),
        ntor=int(values["ntor"]),
        nrad=int(values["nrad"]),
        q=float(values["q"]),
        minor_r=float(values["minor_r"]),
        shear=float(values["shear"]),
        ell_ax1=float(values["ell_ax1"]),
        ell_ax2=float(values["ell_ax2"]),
        rho_min=float(values["rho_min"]),
        rho_max=float(values["rho_max"]),
    )


def _geometry(arrays: dict[str, object]) -> str:
    geometry = str(arrays["geometry"])
    if not geometry:
        raise ValueError("MMS is enabled, but the current equilibrium type has no GENEX MMS geometry")
    return geometry


def _source_root(arrays: dict[str, object]) -> Path:
    return Path(arrays["source_root"])


def _eval_solution(geometry: str, quantity: str, variables: dict[str, object], root: Path):
    return _mms_reference().eval_genex_mms_solution(geometry, quantity, variables, root=root, array_module=jnp)


def _eval_source(geometry: str, quantity: str, variables: dict[str, object], root: Path):
    return _mms_reference().eval_genex_mms_source(geometry, quantity, variables, root=root, array_module=jnp)


@lru_cache(maxsize=1)
def _mms_reference():
    from refactor.runtime.audit import mms as mms_reference

    return mms_reference
