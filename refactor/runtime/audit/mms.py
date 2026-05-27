"""Helpers for reproducing GENEX single-rank MMS audit cases.

GENEX generates its MMS jobs from YAML under ``cicd/mms-testing`` and validates
the final MMS error table against checked-in reference logs.  This module keeps
the GeneJAX side tied to that contract without importing GENEX's CMake
prebuilder machinery.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any

import numpy as np


MMS_COLUMNS = (
    "t",
    "l2_ions",
    "l2_electrons",
    "l2_es_pot",
    "l2_a_par",
    "l2_b_par",
    "l2_e_par",
    "linf_ions",
    "linf_electrons",
    "linf_es_pot",
    "linf_a_par",
    "linf_b_par",
    "linf_e_par",
)

GRID_GEOMETRIES = ("slab", "circular", "salpha", "dommaschk")
SINGLE_PROCESS_GRID_GEOMETRIES = ("slab", "circular", "salpha")
GRID_N_PROCS_CPU = {
    "slab": (1, 1, 16, 128),
    "circular": (1, 4, 64, 256),
    "salpha": (1, 4, 64, 256),
    "dommaschk": (2, 8, 64, 256),
}
GRID_N_LEVELS = (1, 2, 3, 4)
GENEX_MMS_SOURCE_ROOT = Path("audit/genex-public/src/mms")

_FORTRAN_FLOAT_RE = re.compile(r"(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[dD][+-]?\d+))")


@dataclass(frozen=True)
class MMSParameters:
    omega: float = 2.0 * np.pi
    npol: int = 1
    ntor: int = 1
    nrad: int = 1
    q: float = 0.854
    minor_r: float = 0.365
    shear: float = 2.184
    ell_ax1: float = 1.397e-1
    ell_ax2: float = 7.208e-2
    rho_min: float = 0.1
    rho_max: float = 0.5


DEFAULT_MMS_PARAMETERS = MMSParameters()


@dataclass(frozen=True)
class MMSCase:
    geometry: str
    resolution: int
    n_procs: int
    params: dict[str, dict[str, Any]]
    reference_path: Path | None = None

    @property
    def case_id(self) -> str:
        return f"grid/{self.geometry}/resolution_{self.resolution}"


@dataclass(frozen=True)
class RelativeError:
    l2: float
    linf: float
    l2_abs: float
    linf_abs: float
    l2_norm: float
    linf_norm: float


def single_process_grid_mms_cases(reference_root: Path | None = None) -> tuple[MMSCase, ...]:
    """Return GENEX grid MMS cases whose configured CPU run uses one MPI rank."""

    cases: list[MMSCase] = []
    for geometry in SINGLE_PROCESS_GRID_GEOMETRIES:
        for resolution, n_procs in enumerate(GRID_N_PROCS_CPU[geometry], start=1):
            if n_procs != 1:
                continue
            reference_path = None
            if reference_root is not None:
                reference_path = reference_root / f"ref_grid_{geometry}_resolution{resolution}.out"
            cases.append(
                MMSCase(
                    geometry=geometry,
                    resolution=resolution,
                    n_procs=n_procs,
                    params=grid_mms_params(geometry, resolution),
                    reference_path=reference_path,
                )
            )
    return tuple(cases)


def grid_mms_params(geometry: str, resolution: int) -> dict[str, dict[str, Any]]:
    """Build the GENEX grid MMS namelist dictionary for one geometry/resolution."""

    if geometry not in GRID_GEOMETRIES:
        raise ValueError(f"unsupported GENEX grid MMS geometry: {geometry!r}")
    if resolution < 1 or resolution > len(GRID_N_LEVELS):
        raise ValueError(f"unsupported GENEX grid MMS resolution: {resolution}")

    params = _merge_namelists(_common_grid_params(), _geometry_grid_params(geometry))
    for _ in range(2, resolution + 1):
        _scale_grid_resolution_inplace(params)
    params.setdefault("params_mesh", {})["n_levels"] = GRID_N_LEVELS[resolution - 1]
    return params


def genex_mms_effective_spacing_rz(params: dict[str, dict[str, Any]]) -> float:
    """Return the RZ spacing used by GENEX after mesh construction.

    GENEX/Parallax treats ``spacing_RZ`` as a requested spacing.  For slab MMS it
    is rounded to a ``2**n + 1`` Cartesian grid so multigrid coarsening is exact.
    Field assembly must use the generated mesh spacing, not the raw namelist
    value.
    """

    mesh = params.get("params_mesh", {})
    requested = float(mesh["spacing_RZ"])
    if int(mesh.get("equilibrium_type", -1)) != 4:
        return requested
    slab = params.get("equi_slab_params", {})
    return genex_slab_effective_spacing_rz(requested, boxsize=float(slab.get("boxsize", 1.0)))


def genex_slab_effective_spacing_rz(requested_spacing: float, *, boxsize: float = 1.0) -> float:
    """Mirror Parallax's slab mesh spacing adaptation for GENEX MMS cases."""

    if requested_spacing <= 0.0:
        raise ValueError("requested_spacing must be positive")
    if boxsize <= 0.0:
        raise ValueError("boxsize must be positive")
    nxf_requested = int(np.rint(boxsize / requested_spacing + 1.0))
    power = int(np.rint(np.log(float(nxf_requested - 1)) / np.log(2.0)))
    nx_f = 2**power + 1
    return float(boxsize / float(nx_f - 1))


def read_mms_table(path: Path) -> np.ndarray:
    """Parse the numeric MMS error table from a GENEX output/reference log."""

    rows: list[list[float]] = []
    in_table = False
    for line in Path(path).read_text().splitlines():
        if "Result of the MMS verification:" in line:
            in_table = True
            continue
        if not in_table:
            continue
        parts = line.split()
        if len(parts) != len(MMS_COLUMNS):
            if rows:
                break
            continue
        try:
            rows.append([float(part.replace("D", "E").replace("d", "e")) for part in parts])
        except ValueError:
            if rows:
                break
            continue
    if not rows:
        raise ValueError(f"no MMS verification table found in {path}")
    return np.asarray(rows, dtype=np.float64)


def read_final_mms_row(path: Path) -> dict[str, float]:
    table = read_mms_table(path)
    return dict(zip(MMS_COLUMNS, table[-1], strict=True))


def mms_rows_close(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    atol: float = 1.0e-14,
    rtol: float = 1.0e-4,
) -> dict[str, Any]:
    """GENEX ``mms_assert.py``-style row comparison with named columns."""

    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        raise ValueError(f"MMS rows have different shapes: {actual.shape} != {expected.shape}")
    close = np.isclose(actual, expected, atol=atol, rtol=rtol)
    return {
        "allclose": bool(np.all(close)),
        "failed_columns": [name for name, ok in zip(MMS_COLUMNS, close, strict=True) if not bool(ok)],
        "max_abs": float(np.max(np.abs(actual - expected))) if actual.size else 0.0,
        "atol": float(atol),
        "rtol": float(rtol),
    }


def slab_mms_solution_fields(
    r: np.ndarray | float,
    z: np.ndarray | float,
    phi: np.ndarray | float,
    t: float,
    params: MMSParameters = MMSParameters(rho_min=0.0, rho_max=1.0),
) -> dict[str, np.ndarray]:
    """Evaluate the GENEX slab MMS field solution formulas."""

    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    phase = _slab_field_phase(r_arr, z_arr, phi_arr, t, params)
    e_phase = (
        -2.0
        * params.omega
        * np.cos(params.ntor * phi_arr) ** 2
        * np.cos(params.omega * t)
        * np.sin(params.omega * t)
        * np.sin((2.0 * params.nrad * np.pi * (r_arr - params.rho_min)) / (params.rho_max - params.rho_min))
        * np.sin(2.0 * params.npol * np.pi * z_arr)
    )
    return {
        "phi": phase,
        "apar": phase,
        "bpar": 0.1 * phase,
        "epar": e_phase,
    }


def slab_mms_solution_distribution(
    r: np.ndarray | float,
    z: np.ndarray | float,
    phi: np.ndarray | float,
    vp: np.ndarray | float,
    mu: np.ndarray | float,
    t: float,
    params: MMSParameters = MMSParameters(rho_min=0.0, rho_max=1.0),
) -> np.ndarray:
    """Evaluate the GENEX slab MMS ion/electron distribution formula."""

    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    vp_arr = np.asarray(vp, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    maxwell = np.exp(-mu_arr - vp_arr**2)
    perturbation = (
        np.cos(params.ntor * phi_arr) ** 2
        * np.cos(params.omega * t) ** 2
        * np.sin((params.nrad * np.pi * (r_arr - params.rho_min)) / (params.rho_max - params.rho_min)) ** 2
        * np.sin(params.npol * np.pi * z_arr) ** 2
    )
    return 8.979356106258328e-3 * maxwell + 1.7060776601890824e-1 * maxwell * perturbation


def eval_genex_mms_file(
    geometry: str,
    filename: str,
    variables: dict[str, Any],
    *,
    root: Path = GENEX_MMS_SOURCE_ROOT,
    array_module: Any = np,
) -> dict[str, Any]:
    """Evaluate one generated GENEX MMS Fortran include file.

    The GENEX MMS source files are straight-line Fortran assignments generated
    by Wolfram scripts.  Evaluating those files directly keeps GeneJAX aligned
    with the checked-in GENEX expressions and avoids manual transcription of
    long circular/s-alpha/source formulas.
    """

    path = Path(root) / geometry / filename
    statements = _fortran_assignment_statements(path)
    namespace = _mms_eval_namespace(array_module)
    namespace.update(variables)
    out: dict[str, Any] = {}
    for lhs, rhs in statements:
        value = eval(_translate_fortran_expr(rhs), {"__builtins__": {}}, namespace)
        namespace[lhs] = value
        out[lhs] = value
    return out


def eval_genex_mms_solution(
    geometry: str,
    quantity: str,
    variables: dict[str, Any],
    *,
    root: Path = GENEX_MMS_SOURCE_ROOT,
    array_module: Any = np,
) -> Any:
    """Evaluate a GENEX MMS solution quantity from the generated include files."""

    files = {
        "ions": ("mms_solution_f_ions.txt", "mms_solution_f_ions"),
        "electrons": ("mms_solution_f_electrons.txt", "mms_solution_f_electrons"),
        "phi": ("mms_solution_es_pot.txt", "mms_solution_es_pot"),
        "apar": ("mms_solution_a_par.txt", "mms_solution_a_par"),
        "bpar": ("mms_solution_b_par.txt", "mms_solution_b_par"),
        "epar": ("mms_solution_e_par.txt", "mms_solution_e_par"),
    }
    if quantity not in files:
        raise ValueError(f"unknown GENEX MMS solution quantity: {quantity!r}")
    filename, name = files[quantity]
    return eval_genex_mms_file(geometry, filename, variables, root=root, array_module=array_module)[name]


def eval_genex_mms_sources(
    geometry: str,
    variables: dict[str, Any],
    *,
    root: Path = GENEX_MMS_SOURCE_ROOT,
    array_module: Any = np,
) -> dict[str, Any]:
    """Evaluate GENEX MMS source terms for Vlasov, Maxwell, and Ohm equations."""

    namespace = dict(variables)
    namespace.update(eval_genex_mms_file(geometry, "mms_magfield.txt", namespace, root=root, array_module=array_module))
    source_files = {
        "ions": ("mms_source_ions.txt", "mms_source_ions"),
        "electrons": ("mms_source_electrons.txt", "mms_source_electrons"),
        "phi": ("mms_source_es_pot.txt", "mms_source_es_pot"),
        "apar": ("mms_source_a_par.txt", "mms_source_a_par"),
        "bpar": ("mms_source_b_par.txt", "mms_source_b_par"),
        "epar": ("mms_source_e_par.txt", "mms_source_e_par"),
    }
    out: dict[str, Any] = {}
    for key, (filename, name) in source_files.items():
        values = eval_genex_mms_file(geometry, filename, namespace, root=root, array_module=array_module)
        namespace.update(values)
        out[key] = values[name]
    return out


def eval_genex_mms_source(
    geometry: str,
    quantity: str,
    variables: dict[str, Any],
    *,
    root: Path = GENEX_MMS_SOURCE_ROOT,
    array_module: Any = np,
) -> Any:
    """Evaluate one GENEX MMS source term from the generated include files."""

    source_files = {
        "ions": ("mms_source_ions.txt", "mms_source_ions"),
        "electrons": ("mms_source_electrons.txt", "mms_source_electrons"),
        "phi": ("mms_source_es_pot.txt", "mms_source_es_pot"),
        "apar": ("mms_source_a_par.txt", "mms_source_a_par"),
        "bpar": ("mms_source_b_par.txt", "mms_source_b_par"),
        "epar": ("mms_source_e_par.txt", "mms_source_e_par"),
    }
    if quantity not in source_files:
        raise ValueError(f"unknown GENEX MMS source quantity: {quantity!r}")
    namespace = dict(variables)
    namespace.update(eval_genex_mms_file(geometry, "mms_magfield.txt", namespace, root=root, array_module=array_module))
    filename, name = source_files[quantity]
    return eval_genex_mms_file(geometry, filename, namespace, root=root, array_module=array_module)[name]


def genex_mms_exact_arrays(
    geometry: str,
    *,
    r: np.ndarray,
    z: np.ndarray,
    phi: np.ndarray,
    vp: np.ndarray,
    mu: np.ndarray,
    t: float,
    params: MMSParameters,
    root: Path = GENEX_MMS_SOURCE_ROOT,
    array_module: Any = np,
) -> dict[str, Any]:
    """Build exact GENEX MMS arrays with GeneJAX's toroidal array layout."""

    r_arr = array_module.asarray(r, dtype=array_module.float64)
    z_arr = array_module.asarray(z, dtype=array_module.float64)
    phi_arr = array_module.asarray(phi, dtype=array_module.float64)
    vp_arr = array_module.asarray(vp, dtype=array_module.float64)
    mu_arr = array_module.asarray(mu, dtype=array_module.float64)

    field_vars = _mms_variable_dict(
        params,
        R=r_arr[None, :],
        Z=z_arr[None, :],
        phi=phi_arr[:, None],
        vp=0.0,
        mu=0.0,
        t=t,
    )
    kinetic_vars = _mms_variable_dict(
        params,
        R=r_arr[None, :, None, None],
        Z=z_arr[None, :, None, None],
        phi=phi_arr[:, None, None, None],
        vp=vp_arr[None, None, :, None],
        mu=mu_arr[None, None, None, :],
        t=t,
    )
    ions = eval_genex_mms_solution(geometry, "ions", kinetic_vars, root=root, array_module=array_module)
    electrons = eval_genex_mms_solution(geometry, "electrons", kinetic_vars, root=root, array_module=array_module)
    return {
        "f": array_module.stack([ions, electrons], axis=1),
        "phi": eval_genex_mms_solution(geometry, "phi", field_vars, root=root, array_module=array_module),
        "apar": eval_genex_mms_solution(geometry, "apar", field_vars, root=root, array_module=array_module),
        "bpar": eval_genex_mms_solution(geometry, "bpar", field_vars, root=root, array_module=array_module),
        "epar": eval_genex_mms_solution(geometry, "epar", field_vars, root=root, array_module=array_module),
    }


def genex_mms_error_report(
    actual: dict[str, np.ndarray],
    exact: dict[str, np.ndarray],
    *,
    kinetic_weights: np.ndarray | None = None,
    field_weights: np.ndarray | None = None,
) -> dict[str, RelativeError]:
    """Return GENEX-style relative errors for exact/manufactured arrays."""

    return {
        "ions": relative_error(actual["f"][:, 0], exact["f"][:, 0], kinetic_weights),
        "electrons": relative_error(actual["f"][:, 1], exact["f"][:, 1], kinetic_weights),
        "phi": relative_error(actual["phi"], exact["phi"], field_weights),
        "apar": relative_error(actual["apar"], exact["apar"], field_weights),
        "bpar": relative_error(actual["bpar"], exact["bpar"], field_weights),
        "epar": relative_error(actual["epar"], exact["epar"], field_weights),
    }


def relative_error(actual: np.ndarray, exact: np.ndarray, weights: np.ndarray | None = None) -> RelativeError:
    """Compute the relative L2 and Linf errors used by GENEX MMS diagnostics."""

    actual = np.asarray(actual, dtype=np.float64)
    exact = np.asarray(exact, dtype=np.float64)
    if actual.shape != exact.shape:
        raise ValueError(f"MMS arrays have different shapes: {actual.shape} != {exact.shape}")
    if weights is None:
        weights_arr = np.ones_like(exact, dtype=np.float64)
    else:
        weights_arr = np.asarray(weights, dtype=np.float64)
        weights_arr = np.broadcast_to(weights_arr, exact.shape)
    delta = exact - actual
    l2_abs = float(np.sqrt(np.sum(weights_arr * delta**2)))
    l2_norm = float(np.sqrt(np.sum(weights_arr * exact**2)))
    linf_abs = float(np.max(np.abs(delta))) if delta.size else 0.0
    linf_norm = float(np.max(np.abs(exact))) if exact.size else 0.0
    eps = np.finfo(np.float64).eps
    return RelativeError(
        l2=l2_abs / (l2_norm + eps),
        linf=linf_abs / (linf_norm + eps),
        l2_abs=l2_abs,
        linf_abs=linf_abs,
        l2_norm=l2_norm,
        linf_norm=linf_norm,
    )


def mms_parameters_for_case(case: MMSCase) -> MMSParameters:
    params = case.params.get("params_mms", {})
    return MMSParameters(
        omega=float(params.get("omega", DEFAULT_MMS_PARAMETERS.omega)),
        npol=int(params.get("npol", DEFAULT_MMS_PARAMETERS.npol)),
        ntor=int(params.get("ntor", DEFAULT_MMS_PARAMETERS.ntor)),
        nrad=int(params.get("nrad", DEFAULT_MMS_PARAMETERS.nrad)),
        q=float(params.get("q", DEFAULT_MMS_PARAMETERS.q)),
        minor_r=float(params.get("minor_r", DEFAULT_MMS_PARAMETERS.minor_r)),
        shear=float(params.get("shear", DEFAULT_MMS_PARAMETERS.shear)),
        ell_ax1=float(params.get("ell_ax1", DEFAULT_MMS_PARAMETERS.ell_ax1)),
        ell_ax2=float(params.get("ell_ax2", DEFAULT_MMS_PARAMETERS.ell_ax2)),
        rho_min=float(params.get("rho_min", DEFAULT_MMS_PARAMETERS.rho_min)),
        rho_max=float(params.get("rho_max", DEFAULT_MMS_PARAMETERS.rho_max)),
    )


def _slab_field_phase(
    r: np.ndarray,
    z: np.ndarray,
    phi: np.ndarray,
    t: float,
    params: MMSParameters,
) -> np.ndarray:
    return (
        np.cos(params.ntor * phi) ** 2
        * np.cos(params.omega * t) ** 2
        * np.sin((2.0 * params.nrad * np.pi * (r - params.rho_min)) / (params.rho_max - params.rho_min))
        * np.sin(2.0 * params.npol * np.pi * z)
    )


def _fortran_assignment_statements(path: Path) -> list[tuple[str, str]]:
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"&\s*\n\s*", "", text)
    statements: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("!"):
            continue
        lhs, sep, rhs = line.partition("=")
        if not sep:
            raise ValueError(f"expected assignment in {path}: {raw!r}")
        statements.append((lhs.strip(), rhs.strip()))
    return statements


def _translate_fortran_expr(expr: str) -> str:
    expr = _FORTRAN_FLOAT_RE.sub(lambda match: match.group("number").replace("D", "E").replace("d", "e"), expr)
    expr = re.sub(r"(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)_GP\b", r"\g<number>", expr)
    expr = re.sub(r"\bCos\s*\(", "cos(", expr)
    expr = re.sub(r"\bSin\s*\(", "sin(", expr)
    expr = re.sub(r"\bTan\s*\(", "tan(", expr)
    expr = re.sub(r"\bExp\s*\(", "exp(", expr)
    expr = re.sub(r"\bSqrt\s*\(", "sqrt(", expr)
    expr = re.sub(r"\bATan\s*\(", "atan(", expr)
    return expr


def _mms_eval_namespace(array_module: Any) -> dict[str, Any]:
    def atan_fortran(y, x=None):
        if x is None:
            return array_module.arctan(y)
        return array_module.arctan2(y, x)

    return {
        "Pi": array_module.pi,
        "pi": array_module.pi,
        "cos": array_module.cos,
        "sin": array_module.sin,
        "tan": array_module.tan,
        "exp": array_module.exp,
        "sqrt": array_module.sqrt,
        "atan": atan_fortran,
        "arctan": array_module.arctan,
        "arctan2": array_module.arctan2,
    }


def _mms_variable_dict(
    params: MMSParameters,
    *,
    R: Any,
    Z: Any,
    phi: Any,
    vp: Any,
    mu: Any,
    t: float,
    Lref: float = 1.0,
    rhoref: float = 1.0,
    betaref: float = 1.0,
) -> dict[str, Any]:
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
        "Lref": float(Lref),
        "rhoref": float(rhoref),
        "betaref": float(betaref),
    }


def _common_grid_params() -> dict[str, dict[str, Any]]:
    return {
        "params_mesh": {
            "spacing_RZ": 0.0368,
            "n_points_phi": 12,
            "n_points_vp": 10,
            "n_points_mu": 4,
            "length_vp": 3.5,
            "length_mu": 16,
        },
        "params_parallelization": {
            "n_procs_phi": 1,
            "n_procs_vp": 1,
            "n_procs_mu": 1,
            "n_procs_sp": 1,
        },
        "params_field_solve": {"restol_zero": 1.0e-8},
        "params_normalization": {"n_ref": 1.0, "B_ref": 0.14142, "T_ref": 1.0, "L_ref": 1.0},
        "params_numerical_scheme": {"buf_zone_size": 0},
        "params_species": {
            "names": ["ions", "electrons"],
            "charges": [1.0, -1.0],
            "masses": [1.0, 1.0],
            "temp_scalings": [1.0, 1.0],
        },
        "params_time_loop": {
            "dt": 0.0125,
            "n_timesteps": 50,
            "steps_diagnostics": 25,
            "steps_checkpoint": 1000,
            "time_stepping_scheme": "rk4",
            "run_mms": True,
            "wrap_up_time": 0,
        },
        # GENEX defaults both flutter and nonlinear polarization to enabled.
        # Keep them explicit so the generated MMS sources and GeneJAX runtime
        # cannot drift if parser defaults change.
        "params_gyrokinetic_system": {
            "with_bpar": True,
            "with_em_flutter": True,
            "with_nlin_polarization": True,
        },
    }


def _geometry_grid_params(geometry: str) -> dict[str, dict[str, Any]]:
    if geometry == "slab":
        return {
            "params_mesh": {"equilibrium_type": 4, "n_points_phi": 16, "n_points_vp": 16},
            "equi_slab_params": {"yperiodic": False, "boxsize": 1.0, "sol": False},
            "params_mms": {"rho_min": 0.0, "rho_max": 1.0},
        }
    if geometry == "circular":
        return {
            "params_mesh": {"equilibrium_type": 2},
            "equi_circular_params": {
                "rhomin": 0.1,
                "rhomax": 0.5,
                "qtype": 0,
                "rhoq_ref": 0.0,
                "q_ref": 0.86,
                "shear": 0.0,
                "theta_limiter": 0.0,
                "dtheta_limiter": 0.0,
                "rho_limiter": 1.0,
            },
            "params_mms": {"q": 0.86, "shear": 0.0, "minor_r": 1.0, "rho_min": 0.1, "rho_max": 0.5},
        }
    if geometry == "salpha":
        return {
            "params_mesh": {"equilibrium_type": 5},
            "equi_salpha_params": {
                "minor_r": 1.0,
                "q_ref": 0.86,
                "rhomin": 0.1,
                "L_ref": 1.0,
                "shear": 2.12,
                "B_ref": 0.14142,
                "rhomax": 0.5,
            },
            "params_mms": {"minor_r": 1.0, "shear": 2.12, "q": 0.86, "rho_min": 0.1, "rho_max": 0.5},
        }
    if geometry == "dommaschk":
        return {
            "params_mesh": {
                "equilibrium_type": 6,
                "spacing_RZ": 0.0065,
                "n_points_phi": 6,
                "only_first_field_period": True,
            },
            "params_equi_dommaschk": {
                "rhomin": 0.477,
                "rhomax": 1.001,
                "bndry_from_file": True,
                "outer_bndry_file": "default",
                "outer_bndry_var": "polygon_042",
                "inner_bndry_file": "default",
                "inner_bndry_var": "polygon_020",
                "rho_from_file": True,
                "rho_file": "default",
                "exclusion_from_file": False,
            },
            "params_mms": {"omega": 62.83185307179586, "ntor": 5, "rho_min": 0.477, "rho_max": 1.001},
            "params_time_loop": {"dt": 0.00125},
            "params_normalization": {"L_ref": 10.0},
            "params_numerical_scheme": {"buf_zone_strength": 0.0},
            "params_parallelization": {"n_procs_phi": 2},
        }
    raise ValueError(f"unsupported GENEX grid MMS geometry: {geometry!r}")


def _scale_grid_resolution_inplace(params: dict[str, dict[str, Any]]) -> None:
    for namelist, names in {
        "params_mesh": ("n_levels", "n_points_phi", "n_points_vp", "n_points_mu"),
        "params_time_loop": ("n_timesteps", "steps_diagnostics"),
    }.items():
        for name in names:
            if name not in params.get(namelist, {}):
                continue
            value = params[namelist][name] * 2
            if name == "n_points_mu":
                value = min(value, 24)
            params[namelist][name] = value
    for namelist, names in {
        "params_mesh": ("spacing_RZ",),
        "params_time_loop": ("dt",),
    }.items():
        for name in names:
            if name in params.get(namelist, {}):
                params[namelist][name] = params[namelist][name] / 2


def _merge_namelists(*sources: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for source in sources:
        for namelist, values in source.items():
            if values == "delete":
                merged.pop(namelist, None)
                continue
            target = merged.setdefault(namelist, {})
            for key, value in values.items():
                if value == "delete":
                    target.pop(key, None)
                else:
                    target[key] = value
    return merged
