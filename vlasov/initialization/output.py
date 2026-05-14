"""HDF5 output and summary helpers for Vlasov initialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import jax
import numpy as np

from .types import VlasovInitialization


def write_initialization_h5(path: Path, init: VlasovInitialization) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = init.timestep.state
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.vlasov.initialization.v1"
        h5.attrs["equilibrium_domain"] = str(init.mesh.path)
        if init.fieldline_mapping is not None:
            h5.attrs["fieldline_mapping"] = str(init.fieldline_mapping.path)
        h5.attrs["dt"] = init.timestep.dt
        h5.attrs["timestep_scheme"] = "rk4"
        h5.attrs["initial_perturbation"] = init.config.initial_condition.initial_perturbation
        h5.attrs["initialization_backend"] = "jax"
        h5.attrs["jax_default_backend"] = jax.default_backend()
        h5.create_dataset("r_points", data=init.mesh.point_r)
        h5.create_dataset("z_points", data=init.mesh.point_z)
        h5.create_dataset("point_i", data=init.mesh.point_i)
        h5.create_dataset("point_j", data=init.mesh.point_j)
        h5.create_dataset("point_rho", data=init.mesh.point_rho)
        h5.create_dataset("point_profile_rho", data=init.mesh.point_profile_rho)
        h5.create_dataset("point_district", data=init.mesh.point_district)
        h5.create_dataset("point_psi_norm", data=init.mesh.point_psi_norm)
        h5.create_dataset("point_absB", data=init.mesh.point_absB)
        h5.create_dataset("point_normb_tor_times_r", data=init.mesh.point_normb_tor_times_r)
        h5.create_dataset("point_curl_normb_y", data=init.mesh.point_curl_normb_y)
        h5.create_dataset("active_points", data=init.mesh.active_points)
        h5.create_dataset("ghost_points", data=init.mesh.ghost_points)
        h5.create_dataset("boundary_points", data=init.mesh.boundary_points)
        h5.create_dataset("inner_points", data=init.mesh.inner_points)
        h5.create_dataset("vp", data=init.velocity_grid.vp)
        h5.create_dataset("vp_weights", data=init.velocity_grid.vp_weights)
        h5.create_dataset("mu", data=init.velocity_grid.mu)
        h5.create_dataset("mu_weights", data=init.velocity_grid.mu_weights)
        h5.create_dataset("phi", data=init.phi_grid.phi)
        h5.create_dataset("rk4_nodes", data=init.timestep.nodes)
        h5.create_dataset("rk4_weights", data=init.timestep.weights)
        h5.create_dataset("distribution", data=state.distribution, compression="gzip")
        h5.create_dataset("density", data=state.density, compression="gzip")
        h5.create_dataset("temperature", data=state.temperature, compression="gzip")
        h5.create_dataset("electrostatic_potential", data=state.electrostatic_potential)
        h5.create_dataset("parallel_vector_potential", data=state.parallel_vector_potential)
        if init.canonical_rho is not None:
            h5.create_dataset("canonical_rho", data=init.canonical_rho, compression="gzip")
        if init.fieldline_mapping is not None:
            group = h5.create_group("fieldline_mapping")
            group.attrs["source"] = str(init.fieldline_mapping.path)
            group.create_dataset("csr_indptr", data=init.fieldline_mapping.matrix.indptr)
            group.create_dataset("csr_indices", data=init.fieldline_mapping.matrix.indices)
            group.create_dataset("csr_data", data=init.fieldline_mapping.matrix.data)
        h5.create_dataset(
            "metadata_json",
            data=json.dumps(summary(init), indent=2, sort_keys=True),
        )


def summary(init: VlasovInitialization) -> dict[str, Any]:
    state = init.timestep.state
    return {
        "equilibrium_domain": str(init.mesh.path),
        "initialization_backend": "jax",
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "timings": dict(init.timings),
        "fieldline_mapping": str(init.fieldline_mapping.path) if init.fieldline_mapping is not None else None,
        "n_points": init.mesh.n_points,
        "n_active": int(init.mesh.active_points.size),
        "n_inner": int(init.mesh.inner_points.size),
        "n_boundary": int(init.mesh.boundary_points.size),
        "n_ghost": int(init.mesh.ghost_points.size),
        "spacing_r": init.mesh.spacing_r,
        "spacing_z": init.mesh.spacing_z,
        "n_phi": int(init.phi_grid.phi.size),
        "n_vp": int(init.velocity_grid.vp.size),
        "n_mu": int(init.velocity_grid.mu.size),
        "vp_min": float(np.min(init.velocity_grid.vp)),
        "vp_max": float(np.max(init.velocity_grid.vp)),
        "vp_weight_sum": float(np.sum(init.velocity_grid.vp_weights)),
        "mu_min": float(np.min(init.velocity_grid.mu)),
        "mu_max": float(np.max(init.velocity_grid.mu)),
        "mu_weight_sum": float(np.sum(init.velocity_grid.mu_weights)),
        "n_species": len(init.config.species),
        "profile_rho_policy": (
            "genex-numerical: district SOL/PRIVFLUX/WALL/DOME/OUT evaluates profiles at rho=1"
        ),
        "distribution_initial": "genex-nonspectral maxw: dens*(pi*T)^(-3/2)*exp(-(mu*absB+vp^2)/T)",
        "quasineutrality_correction": "enabled: electron distribution rescaled from velocity-space charge moments",
        "quasineutrality_area": "GENEX non-spectral: vpw*muw*pi*(absB + prefac_bps(species)*vp*curl_normb_y)",
        "canonical_maxwellian": "enabled" if init.canonical_rho is not None else "disabled",
        "canonical_rho_shape": list(init.canonical_rho.shape) if init.canonical_rho is not None else None,
        "normalization": {
            "m_ref": init.config.normalization.m_ref,
            "T_ref": init.config.normalization.t_ref,
            "n_ref": init.config.normalization.n_ref,
            "L_ref": init.config.normalization.l_ref,
            "B_ref": init.config.normalization.b_ref,
            "rho_ref": init.config.normalization.rho_ref,
        },
        "initial_condition": {
            "initial_perturbation": init.config.initial_condition.initial_perturbation,
            "noise_level": init.config.initial_condition.noise_level,
            "noise_seed": init.config.initial_condition.noise_seed,
            "use_canonical_maxw": init.config.initial_condition.use_canonical_maxw,
        },
        "state_shape": list(state.distribution.shape),
        "distribution_min": float(np.min(state.distribution)),
        "distribution_max": float(np.max(state.distribution)),
        "density_min": float(np.min(state.density)),
        "density_max": float(np.max(state.density)),
        "temperature_min": float(np.min(state.temperature)),
        "temperature_max": float(np.max(state.temperature)),
        "fieldline_mapping_shape": (
            list(init.fieldline_mapping.matrix.shape) if init.fieldline_mapping is not None else None
        ),
        "fieldline_mapping_nnz": (
            int(init.fieldline_mapping.matrix.nnz) if init.fieldline_mapping is not None else 0
        ),
        "operators": init.operators.__dict__,
        "timestep": {
            "scheme": "rk4",
            "dt": init.timestep.dt,
            "nodes": init.timestep.nodes.tolist(),
            "weights": init.timestep.weights.tolist(),
        },
    }
