"""Distributed MPI RZ HYPRE field owner for RZ-sharded device meshes."""

from __future__ import annotations

import ctypes as ct
from typing import Any

import jax
import jax.ffi
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from genejax.backend.jax._cuda_build import c_layout
from genejax.backend.jax.compat import shard_map
from genejax.backend.jax.hypre.packing import pack_model_blob
from genejax.backend.jax.hypre.runtime import (
    RegisteredModel,
    ensure_runtime_mode,
    ffi_target_name,
    next_model_id,
    num_ipc_workers,
)
from genejax.model.policies import HyprePolicy, resolve_execution_policies


class HypreRZFieldOwner:
    """Distributed MPI RZ HYPRE field owner over ``(phi, rz, mu, species)`` meshes.

    Each ``(phi, mu, species)`` lane forms an independent MPI communicator across
    its ``rz_partitions`` devices via ``MPI_Comm_split``, solving the distributed
    ``HYPRE_ParCSRMatrix`` system directly across GPUs in parallel.
    """

    def __init__(
        self,
        model: Any,
        layout: Any,
        *,
        hypre_policy: HyprePolicy | None = None,
    ) -> None:
        self.model = model
        self.layout = layout
        self.policy = model.policies["field"]["policy"]
        if self.policy.bpar_mode not in {"source", "zero"}:
            raise ValueError(f"unsupported RZ Bpar mode: {self.policy.bpar_mode}")
        exec_policies = resolve_execution_policies(model=model)
        resolved_hypre = exec_policies.hypre if hypre_policy is None else hypre_policy
        self.hypre_policy = resolved_hypre
        self.velocity_axes = ("mu", "species")
        self.lanes = int(layout.mesh.shape["mu"]) * int(layout.mesh.shape["species"])

        lib, mode = ensure_runtime_mode(resolved_hypre, observability=exec_policies.observability)
        self._mode = mode
        self._reg = self._register_rz_model(
            lib, mode, model, layout, resolved_hypre, trace=exec_policies.observability.hypre_trace,
        )
        self._model_id = int(self._reg.model_id)
        self._maxwell_target = ffi_target_name("genejax_hypre_solve_maxwell", mode)
        self._ohm_target = ffi_target_name("genejax_hypre_solve_ohm", mode)

        f, u = layout.field_spec, layout.unique_field_spec
        self.maxwell = self._lift(self._maxwell, (u,) * 4 + (f,) * 2, (f, f, f, P()))
        self.ohm = self._lift(self._ohm, (u, u, f), (f, P()))

    def _register_rz_model(
        self,
        lib: ct.CDLL,
        mode: str,
        model: Any,
        layout: Any,
        hypre_policy: HyprePolicy,
        *,
        trace: bool,
    ) -> RegisteredModel:
        model_id = next_model_id()
        mesh_devices = layout.mesh.devices  # shape (phi, rz, mu, species)
        phi_p, rz_p, mu_p, sp_p = mesh_devices.shape
        rz_plan = layout.rz_plan
        rz_groups = tuple(np.asarray(g, dtype=np.int32) for g in rz_plan.groups)
        owned_ids = np.asarray(rz_plan.distribution.owned_ids, dtype=np.int32)
        owned_valid = np.asarray(rz_plan.distribution.owned_valid, dtype=bool)
        width = int(rz_plan.distribution.width)

        dev_coord: dict[int, tuple[int, int]] = {}
        for ip in range(phi_p):
            for ir in range(rz_p):
                for im in range(mu_p):
                    for isp in range(sp_p):
                        dev = mesh_devices[ip, ir, im, isp]
                        color = (ip * mu_p + im) * sp_p + isp
                        dev_coord[int(dev.id)] = (ir, color)

        err_buf = ct.create_string_buffer(256)
        if mode == "gpu_ipc":
            local_devs = jax.local_devices()
            n = num_ipc_workers()
            if len(local_devs) != n:
                raise RuntimeError(
                    f"Expected {n} local GPUs for IPC RZ registration, got {len(local_devs)}"
                )
            bufs = []
            for dev in local_devs:
                ir, color = dev_coord.get(int(dev.id), (0, -1))
                blob = pack_model_blob(
                    model_id,
                    model.field_static,
                    model.field_caches,
                    self.policy,
                    hypre_policy,
                    trace=trace,
                    rz_groups=rz_groups,
                    rz_rank=ir,
                    rz_color=color,
                    owned_ids=owned_ids,
                    owned_valid=owned_valid,
                    width=width,
                )
                bufs.append(ct.create_string_buffer(blob, len(blob)))
            ptrs = (ct.c_void_p * n)(*[ct.addressof(b) for b in bufs])
            sizes = (ct.c_size_t * n)(*[len(b) for b in bufs])
            rc = lib.genejax_hypre_register_ipc_model(n, ptrs, sizes, err_buf, len(err_buf))
        else:
            dev = jax.local_devices()[0]
            ir, color = dev_coord[int(dev.id)]
            blob = pack_model_blob(
                model_id,
                model.field_static,
                model.field_caches,
                self.policy,
                hypre_policy,
                trace=trace,
                rz_groups=rz_groups,
                rz_rank=ir,
                rz_color=color,
                owned_ids=owned_ids,
                owned_valid=owned_valid,
                width=width,
            )
            use_gpu = 1 if mode == "gpu_direct" else 0
            buf = ct.create_string_buffer(blob, len(blob))
            rc = lib.genejax_hypre_register_direct_model(
                use_gpu, ct.addressof(buf), len(blob), err_buf, len(err_buf),
            )
        if rc != 0:
            raise RuntimeError(f"HYPRE distributed RZ registration failed: {err_buf.value.decode()}")
        return RegisteredModel(model_id, mode, lib)

    def _lift(self, fn, inputs, outputs):
        return jax.jit(
            shard_map(fn, mesh=self.layout.mesh, in_specs=inputs, out_specs=outputs, check_rep=False)
        )

    def _guess(self, value):
        count = value.shape[0] // self.lanes
        lane = jax.lax.axis_index("mu") * self.layout.mesh.shape["species"] + jax.lax.axis_index("species")
        return jax.lax.dynamic_slice_in_dim(value, lane * count, count)

    def _assembly_source(self, value):
        packed = jax.lax.all_gather(value, "rz", axis=1, tiled=True)
        return packed[:, jnp.asarray(self.layout.rz_plan.global_to_packed)]

    def _replicate(self, value):
        return jax.lax.all_gather(value, self.velocity_axes, axis=0, tiled=True)

    def _diagnostics(self, value):
        return jax.lax.pmax(jax.lax.optimization_barrier(value), ("phi", *self.velocity_axes))

    def _maxwell(self, co, qn, amp, bpar, guess_phi, guess_apar):
        co_g, qn_g, amp_g = map(self._assembly_source, (co, qn, amp))
        gp = self._guess(guess_phi)
        ga = self._guess(guess_apar)
        out_types = (
            jax.ShapeDtypeStruct(gp.shape, jnp.float64),
            jax.ShapeDtypeStruct(ga.shape, jnp.float64),
            jax.ShapeDtypeStruct((2, 3), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            self._maxwell_target,
            out_types,
            input_layouts=(c_layout(2),) * 5,
            output_layouts=(c_layout(2), c_layout(2), c_layout(2)),
        )
        phi_loc, apar_loc, diag = call(
            co_g, qn_g, amp_g, gp, ga, model_id=np.int64(self._model_id),
        )
        bpar_out = bpar if self.policy.bpar_mode == "source" else jnp.zeros_like(bpar)
        return (
            self._replicate(phi_loc),
            self._replicate(apar_loc),
            self._replicate(bpar_out),
            self._diagnostics(diag),
        )

    def _ohm(self, lam, source, guess):
        lam_g, src_g = map(self._assembly_source, (lam, source))
        ge = self._guess(guess)
        out_types = (
            jax.ShapeDtypeStruct(ge.shape, jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        )
        call = jax.ffi.ffi_call(
            self._ohm_target,
            out_types,
            input_layouts=(c_layout(2),) * 3,
            output_layouts=(c_layout(2), c_layout(1)),
        )
        epar_loc, diag = call(lam_g, src_g, ge, model_id=np.int64(self._model_id))
        return self._replicate(epar_loc), self._diagnostics(diag)
