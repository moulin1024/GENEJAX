import pytest

from genejax.jax.distributed import validate_runtime_sharding_ready
from genejax.jax.sharding import (
    FieldShardingConfig,
    KineticShardingConfig,
    RuntimeShardingConfig,
    field_partition_spec,
    kinetic_f_partition_spec,
    sharding_report,
)
from genejax.jax.types import JaxState
from genejax.workflows.build_restart.sharded import read_parallelization_config


class _Shape:
    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)


class _Parallel:
    n_procs_phi = 4
    n_procs_sp = 1
    n_procs_vp = 1
    n_procs_mu = 1


def test_phi_only_runtime_config_reports_separate_kinetic_and_field_axes():
    config = RuntimeShardingConfig.from_parallelization(_Parallel())
    report = sharding_report(config)

    assert config.shape == (4, 1, 1, 1)
    assert config.active_axes == ("phi",)
    assert config.field == FieldShardingConfig(phi=4, mesh=1)
    assert report["kinetic_axes"] == ["phi", "sp", "vp", "mu"]
    assert report["kinetic_active_axes"] == ["phi"]
    assert report["field_active_axes"] == ["phi"]
    assert report["supported_runtime_axes"] == ["phi", "sp", "vp", "mu"]
    assert report["placeholder_axes"] == []
    assert "rz" not in report["kinetic_axes"]


def test_partition_specs_reserve_rz_without_binding_fields_to_velocity_axes():
    assert tuple(kinetic_f_partition_spec()) == ("phi", "sp", None, "vp", "mu")
    assert tuple(field_partition_spec()) == ("phi", None)


def test_validate_runtime_sharding_ready_accepts_phi_only_state():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4))


def test_validate_runtime_sharding_ready_accepts_velocity_axis():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4, vp=3))


def test_validate_runtime_sharding_ready_accepts_species_axis():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4, sp=2))


def test_validate_runtime_sharding_ready_accepts_mu_axis():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 4)),
    )

    validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4, mu=2))


def test_validate_runtime_sharding_ready_rejects_nondivisible_species_axis():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 3, 5, 3, 4)),
    )

    with pytest.raises(ValueError, match="n_sp divisible by sp_partitions"):
        validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4, sp=2))


def test_validate_runtime_sharding_ready_rejects_nondivisible_mu_axis():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 3, 5)),
    )

    with pytest.raises(ValueError, match="n_mu divisible by mu_partitions"):
        validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4, mu=2))


def test_validate_runtime_sharding_ready_rejects_nondivisible_vp_axis():
    state = JaxState(
        time=0.0,
        step_index=0,
        phi=_Shape((8, 5)),
        apar=_Shape((8, 5)),
        bpar=_Shape((8, 5)),
        f=_Shape((8, 2, 5, 5, 4)),
    )

    with pytest.raises(ValueError, match="n_vp divisible by vp_partitions"):
        validate_runtime_sharding_ready(state, KineticShardingConfig(phi=4, vp=2))


def test_params_parallelization_rejects_rz_placeholder_axis(tmp_path):
    params = tmp_path / "params_in.txt"
    params.write_text(
        """
&params_parallelization
n_procs_phi = 2
n_procs_rz = 2
/
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="n_procs_rz"):
        read_parallelization_config(params)
