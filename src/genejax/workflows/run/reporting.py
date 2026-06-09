"""Runtime run synchronization and status helpers."""

from __future__ import annotations


def sync_global_run(name: str) -> None:
    import jax

    if int(jax.process_count()) <= 1:
        return
    from jax.experimental import multihost_utils

    multihost_utils.sync_global_devices(name)


def aggregate_run_all_finite(local_finite: bool) -> bool:
    import numpy as np

    local = 1 if bool(local_finite) else 0
    try:
        import jax

        if int(jax.process_count()) <= 1:
            return bool(local)
        from jax.experimental import multihost_utils

        values = np.asarray(multihost_utils.process_allgather(np.asarray([local], dtype=np.int32))).reshape(-1)
        return bool(np.all(values == 1))
    except Exception as exc:  # pragma: no cover - best-effort final status aggregation
        print(f"[run] finite status aggregation failed: {exc!r}", flush=True)
        return bool(local)


def run_primary_print(is_primary: bool, message: str) -> None:
    if is_primary:
        print(message, flush=True)


def block_jax(value) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            block_jax(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            block_jax(item)
        return
    if hasattr(value, "_asdict"):
        for item in value:
            block_jax(item)


def jax_state_finite(state) -> bool:
    import jax
    import jax.numpy as jnp
    import numpy as np

    @jax.jit
    def finite_check(f, phi, apar, bpar):
        return (
            jnp.all(jnp.isfinite(f))
            & jnp.all(jnp.isfinite(phi))
            & jnp.all(jnp.isfinite(apar))
            & jnp.all(jnp.isfinite(bpar))
        )

    finite = finite_check(state.f, state.phi, state.apar, state.bpar)
    return bool(np.asarray(jax.device_get(finite)))
