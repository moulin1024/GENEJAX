"""State conversion between host runtime records and JAX backend records."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from genejax.jax.types import JaxState
from genejax.io.state import FieldState, SimulationState, SpeciesState, StaticContext

from .config import configure_jax


def to_jax_state(
    host_state: SimulationState,
    host_context: StaticContext,
    *,
    field_layout: str = "compressed",
) -> JaxState:
    """Stack host species/plane state into a JAX-first state."""

    configure_jax()

    field_layout = _validate_field_layout(field_layout)
    phi = _field_to_planes(host_state.fields.phi, jnp)
    apar = _field_to_planes(host_state.fields.apar, jnp)
    bpar = _field_to_planes(host_state.fields.bpar, jnp)
    expected_n_phi = int(host_context.run.mesh.n_points_phi)
    if int(phi.shape[0]) != expected_n_phi:
        raise ValueError(
            f"JAX runtime requires a full toroidal field state with n_phi={expected_n_phi}; "
            f"got phi shape {tuple(phi.shape)}."
        )
    if field_layout == "structured":
        phi = _field_to_structured_tiles(phi, host_context, jnp)
        apar = _field_to_structured_tiles(apar, host_context, jnp)
        bpar = _field_to_structured_tiles(bpar, host_context, jnp)
    by_name = {item.name: item.distribution for item in host_state.species}
    f_items = []
    for species in host_context.run.species:
        dist = np.asarray(by_name[species.name], dtype=np.float64)
        if dist.ndim != 4:
            raise ValueError(
                f"JAX runtime requires full toroidal distributions with shape "
                f"(n_phi, n_mesh, n_vp, n_mu); {species.name!r} has shape {dist.shape}."
            )
        if int(dist.shape[0]) != expected_n_phi:
            raise ValueError(
                f"distribution for {species.name!r} has n_phi={dist.shape[0]}, expected {expected_n_phi}."
            )
        f_items.append(jnp.asarray(dist, dtype=jnp.float64))
    f = jnp.stack(f_items, axis=1)
    return JaxState(
        time=jnp.asarray(float(host_state.time), dtype=jnp.float64),
        step_index=jnp.asarray(int(host_state.step_index), dtype=jnp.int32),
        phi=phi,
        apar=apar,
        bpar=bpar,
        f=f,
    )


def from_jax_state(jax_state: JaxState, host_context: StaticContext) -> SimulationState:
    """Convert a JAX-first state back to the existing host/audit state."""

    f = _distribution_from_jax_layout(jax_state.f, host_context)
    phi = _field_from_jax_layout(jax_state.phi, host_context)
    apar = _field_from_jax_layout(jax_state.apar, host_context)
    bpar = _field_from_jax_layout(jax_state.bpar, host_context)
    expected_n_phi = int(host_context.run.mesh.n_points_phi)
    if f.ndim != 5 or int(f.shape[0]) != expected_n_phi:
        raise ValueError(
            f"JAX state must be full toroidal with leading n_phi={expected_n_phi}; got f shape {f.shape}."
        )
    if phi.ndim != 2 or int(phi.shape[0]) != expected_n_phi:
        raise ValueError(
            f"field arrays must be full toroidal with leading n_phi={expected_n_phi}; got phi shape {phi.shape}."
        )
    species = []
    for index, item in enumerate(host_context.run.species):
        dist = f[:, index, :, :, :]
        species.append(SpeciesState(name=item.name, distribution=dist))
    return SimulationState(
        time=float(np.asarray(jax_state.time)),
        step_index=int(np.asarray(jax_state.step_index)),
        fields=FieldState(phi=phi, apar=apar, bpar=bpar),
        species=tuple(species),
        metadata={
            "schema": "genejax.workflows.jax_runtime.state.v1",
            "state_kind": "jax_execution_roundtrip",
            "state_topology": "toroidal",
            "n_phi": expected_n_phi,
            "field_layout": _jax_field_layout(jax_state.phi),
            "distribution_layout": _jax_distribution_layout(jax_state.f),
            "distribution_axes": ("phi", "mesh", "vp", "mu"),
        },
    )


def replace_jax_fields(state: JaxState, *, phi, apar, bpar) -> JaxState:
    """Return ``state`` with field arrays replaced."""

    return state._replace(phi=phi, apar=apar, bpar=bpar)


def _field_to_planes(value, jnp_module=jnp):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"field array must be full toroidal with shape (n_phi, n_mesh); got {arr.shape}"
        )
    return jnp_module.asarray(arr, dtype=jnp_module.float64)


def _field_to_structured_tiles(value, host_context: StaticContext, jnp_module=jnp):
    arr = jnp_module.asarray(value, dtype=jnp_module.float64)
    if arr.ndim != 2:
        raise ValueError(f"field arrays must be compressed before structured conversion; got shape {arr.shape}.")
    cart_i, cart_j = _field_mesh_local_indices(host_context)
    shape_i = int(np.max(cart_i)) + 1
    shape_j = int(np.max(cart_j)) + 1
    return jnp_module.zeros(
        (int(arr.shape[0]), shape_i, shape_j),
        dtype=jnp_module.float64,
    ).at[:, jnp_module.asarray(cart_i), jnp_module.asarray(cart_j)].set(arr, unique_indices=True)


def _field_from_jax_layout(value, host_context: StaticContext) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"field arrays must be compressed or structured tiles; got shape {arr.shape}.")
    local_i, local_j = _field_mesh_local_indices(host_context)
    return arr[:, local_i, local_j]


def _distribution_from_jax_layout(value, host_context: StaticContext) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 5:
        return arr
    if arr.ndim != 6:
        raise ValueError(f"distribution arrays must be compressed or structured tiles; got shape {arr.shape}.")
    local_i, local_j = _field_mesh_local_indices(host_context)
    return arr[:, :, local_i, local_j, :, :]


def _field_mesh_local_indices(host_context: StaticContext) -> tuple[np.ndarray, np.ndarray]:
    field_mesh = host_context.metadata.get("field_mesh", {})
    cart_i = np.asarray(field_mesh.get("cart_i"), dtype=np.int32)
    cart_j = np.asarray(field_mesh.get("cart_j"), dtype=np.int32)
    if cart_i.size == 0 or cart_j.size == 0:
        raise ValueError("structured field tile conversion requires field_mesh cart_i/cart_j metadata")
    return cart_i - int(np.min(cart_i)), cart_j - int(np.min(cart_j))


def _validate_field_layout(field_layout: str) -> str:
    layout = str(field_layout)
    if layout not in {"compressed", "structured"}:
        raise ValueError(f"unknown JAX field layout {field_layout!r}; expected 'compressed' or 'structured'.")
    return layout


def _jax_field_layout(value) -> str:
    ndim = int(np.ndim(value))
    if ndim == 2:
        return "compressed"
    if ndim == 3:
        return "structured"
    return f"unknown_ndim_{ndim}"


def _jax_distribution_layout(value) -> str:
    ndim = int(np.ndim(value))
    if ndim == 5:
        return "compressed"
    if ndim == 6:
        return "structured"
    return f"unknown_ndim_{ndim}"
