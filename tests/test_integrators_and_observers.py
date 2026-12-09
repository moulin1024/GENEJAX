"""Unit tests for backend-neutral integrators, ResidualRegister, LoweredStageBundle, and RuntimeObserver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import log2
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from genejax.backend.jax.residual_register import DeviceResidualRegister
from genejax.backend.stage_bundle import LoweredStageBundle, ResidualRegister
from genejax.observers import (
    SECTION_ATTRIBUTES,
    NullObserver,
    RuntimeObserver,
    TimingObserver,
    attach_section_profiler,
    build_timing_observer,
)
from genejax.state import DynamicState, FieldState
from genejax.timestep.integrators import (
    FeLsrk54Integrator,
    FERK4Integrator,
    RK4Integrator,
)

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "genejax"


@dataclass(frozen=True)
class _FakeDiag:
    maxwell: int = 1
    ohm: Any | None = None


class _ScalarStageBundle:
    """Pure NumPy LoweredStageBundle for u' = -0.5*u^2 - 0.5*phi, phi = u^2 -> u(t)=1/(1+t)."""

    def __init__(self, *, residual_register: ResidualRegister | None = None) -> None:
        self._operator = "scalar_nonlinear_rhs"
        self._residual_register = residual_register
        self.counts = {"maxwell": 0, "ohm": 0, "rhs": 0, "cached_first": 0}
        self.sync_calls = 0

    @property
    def operator(self) -> Any:
        return self._operator

    @property
    def field_bridge(self) -> Any:
        return self

    @property
    def residual_register(self) -> ResidualRegister | None:
        return self._residual_register

    @property
    def source_bpar_mode(self) -> bool:
        return False

    def log_for(self, distribution: Any) -> Any:
        return 1.0

    def place_fields(self, fields: FieldState) -> FieldState:
        return fields

    def rhs(self, u: np.ndarray, stage_args: tuple[Any, ...]) -> np.ndarray:
        self.counts["rhs"] += 1
        phi = stage_args[0]
        return -0.5 * (u * u) - 0.5 * phi

    def solve_maxwell(self, distribution: Any, fields: FieldState) -> tuple[FieldState, Any]:
        self.counts["maxwell"] += 1
        u2 = distribution * distribution
        return FieldState(phi=u2, apar=u2, bpar=0.0 * u2, epar=fields.epar), _FakeDiag()

    def solve_ohm(
        self,
        distribution: Any,
        fields: FieldState,
        log: Any,
        *,
        retain_endpoint_rhs: bool = False,
    ) -> tuple[FieldState, Any, Any | None]:
        self.counts["ohm"] += 1
        updated = replace(fields, epar=distribution * distribution)
        retained = None
        if retain_endpoint_rhs:
            retained = self.rhs(distribution, (updated.phi, updated.apar, updated.bpar, updated.epar, log))
        return updated, "ohm_ok", retained

    def source_bpar(self, distribution: Any, fields: FieldState) -> FieldState:
        return fields

    def rk4_first(
        self,
        original: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        k = self.rhs(original, stage_args)
        return original + weight_dt * k, original + scale_dt * k

    def rk4_cached_first(
        self,
        original: Any,
        cached_rhs: Any,
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        self.counts["cached_first"] += 1
        return original + weight_dt * cached_rhs, original + scale_dt * cached_rhs

    def rk4_advance(
        self,
        original: Any,
        accumulated: Any,
        stage: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
        scale_dt: float,
    ) -> tuple[Any, Any]:
        k = self.rhs(stage, stage_args)
        return accumulated + weight_dt * k, original + scale_dt * k

    def rk4_final(
        self,
        stage: Any,
        accumulated: Any,
        stage_args: tuple[Any, ...],
        weight_dt: float,
    ) -> Any:
        k = self.rhs(stage, stage_args)
        return accumulated + weight_dt * k

    def synchronize(self, values: Any) -> None:
        self.sync_calls += 1


class _FakeResidualRegister:
    """Backend-neutral swappable ResidualRegister supporting device/host simulation."""

    def __init__(self, bundle: _ScalarStageBundle, *, storage_kind: str = "device") -> None:
        self.bundle = bundle
        self._storage_kind = storage_kind
        self._last_stage_timing: dict[str, float] = {}
        self.stage_calls = 0
        self.cached_stage_calls = 0
        self.released = 0

    @property
    def storage_kind(self) -> str:
        return self._storage_kind

    @property
    def last_stage_timing(self) -> dict[str, float]:
        return self._last_stage_timing

    def advance_stage(
        self,
        distribution: Any,
        residual: Any,
        stage_args: tuple[Any, ...],
        *,
        stage_index: int,
        a: float,
        b: float,
        dt: float,
        is_last: bool,
        cached_rhs: Any | None = None,
        observer: Any | None = None,
    ) -> tuple[Any, Any]:
        self.stage_calls += 1
        if stage_index == 0 and cached_rhs is not None:
            self.cached_stage_calls += 1
            k = cached_rhs
        else:
            k = self.bundle.rhs(distribution, stage_args)
        residual = dt * k if stage_index == 0 else a * residual + dt * k
        distribution = distribution + b * residual
        if self._storage_kind == "pinned_host":
            self._last_stage_timing = {"host_load": 0.001, "host_store": 0.002}
            if observer is not None:
                observer.record_host_timing(self._last_stage_timing)
        if is_last and self._storage_kind == "pinned_host":
            residual = None
        return distribution, residual

    def release(self, residual: Any) -> None:
        self.released += 1


def _initial_scalar_state() -> DynamicState:
    one = np.asarray(1.0, dtype=np.float64)
    return DynamicState(
        time=0.0,
        step=0,
        distribution=one,
        fields=FieldState(phi=one, apar=one, bpar=0.0 * one, epar=one),
    )


def test_rk4_integrator_fourth_order_and_observer_protocol() -> None:
    errors = []
    for n_steps in (10, 20, 40):
        bundle = _ScalarStageBundle()
        observer = build_timing_observer(enabled=True)
        assert isinstance(bundle, LoweredStageBundle)
        assert isinstance(observer, RuntimeObserver)
        integrator = RK4Integrator(bundle, observer=observer)
        plan = SimpleNamespace(dt=1.0 / n_steps)
        state = _initial_scalar_state()
        for _ in range(n_steps):
            state = integrator.step(plan, state).state
        assert observer.last_timing is not None
        assert {"maxwell", "ohm", "kinetic_fused", "other"}.issubset(observer.last_timing)
        assert bundle.sync_calls == n_steps
        errors.append(abs(float(state.distribution) - 0.5))
    assert min(log2(e1 / e2) for e1, e2 in zip(errors[:-1], errors[1:], strict=True)) > 3.8


def test_ferk4_integrator_fourth_order_history_and_cached_rhs() -> None:
    errors = []
    for n_steps in (20, 40, 80):
        bundle = _ScalarStageBundle()
        integrator = FERK4Integrator(bundle, cache_endpoint_rhs=True)
        plan = SimpleNamespace(dt=1.0 / n_steps)
        state = _initial_scalar_state()
        for step in range(n_steps):
            before = dict(bundle.counts)
            state = integrator.step(plan, state).state
            if step >= 3:
                assert bundle.counts["maxwell"] - before["maxwell"] == 1
                assert bundle.counts["ohm"] - before["ohm"] == 1
                assert bundle.counts["cached_first"] - before["cached_first"] == 1
        errors.append(abs(float(state.distribution) - 0.5))
    assert min(log2(e1 / e2) for e1, e2 in zip(errors[:-1], errors[1:], strict=True)) > 3.8

    # Mutating state invalidates history and cached RHS cleanly.
    replaced = replace(state, distribution=state.distribution.copy())
    integrator.step(plan, replaced)
    assert len(integrator.history) == 2


@pytest.mark.parametrize("storage_kind", ["device", "pinned_host"])
def test_lsrk54_integrator_with_swappable_residual_registers(storage_kind: str) -> None:
    errors = []
    for n_steps in (20, 40, 80):
        bundle = _ScalarStageBundle()
        register = _FakeResidualRegister(bundle, storage_kind=storage_kind)
        assert isinstance(register, ResidualRegister)
        observer = TimingObserver()
        reuse_rhs = storage_kind == "device"
        integrator = FeLsrk54Integrator(
            bundle,
            register=register,
            observer=observer,
            reuse_endpoint_rhs=reuse_rhs,
            extrapolate_endpoint_guess_enabled=True,
        )
        plan = SimpleNamespace(dt=1.0 / n_steps)
        state = _initial_scalar_state()
        for step in range(n_steps):
            before_maxwell = bundle.counts["maxwell"]
            state = integrator.step(plan, state).state
            if step >= 3:
                assert bundle.counts["maxwell"] - before_maxwell == 1
        assert register.released == n_steps
        assert register.stage_calls == 5 * n_steps
        if reuse_rhs:
            assert register.cached_stage_calls == n_steps
        if storage_kind == "pinned_host":
            assert observer.last_host_timing["host_load"] == pytest.approx(0.005)
            assert observer.last_host_timing["host_store"] == pytest.approx(0.010)
        else:
            assert observer.last_host_timing == {}
        errors.append(abs(float(state.distribution) - 0.5))
    assert min(log2(e1 / e2) for e1, e2 in zip(errors[:-1], errors[1:], strict=True)) > 3.8


def test_observers_and_section_profiler_attachment() -> None:
    null_obs = build_timing_observer(enabled=False)
    assert isinstance(null_obs, NullObserver)
    null_obs.on_step_start()
    assert null_obs.observe_section("x", lambda a, b: a + b, 2, 3) == 5
    null_obs.on_step_end()
    assert null_obs.last_timing is None

    dummy_runner = SimpleNamespace(**{attr: (lambda x=i: x) for i, (attr, _) in enumerate(SECTION_ATTRIBUTES)})
    profiler = attach_section_profiler(dummy_runner, endpoint_input_builder=lambda x: x)
    assert dummy_runner.profiler is profiler
    assert hasattr(dummy_runner, "endpoint_input_builder")


def test_device_residual_register_rejects_unknown_storage() -> None:
    with pytest.raises(ValueError, match="device or hbm"):
        DeviceResidualRegister(SimpleNamespace(), storage_kind="disk")


def test_slice4_modules_respect_loc_budget() -> None:
    new_core_files = (
        SOURCE_ROOT / "observers" / "__init__.py",
        SOURCE_ROOT / "observers" / "contracts.py",
        SOURCE_ROOT / "observers" / "timing.py",
        SOURCE_ROOT / "observers" / "profiler.py",
        SOURCE_ROOT / "backend" / "stage_bundle.py",
        SOURCE_ROOT / "backend" / "jax" / "field_bridge.py",
        SOURCE_ROOT / "backend" / "jax" / "residual_register.py",
        SOURCE_ROOT / "backend" / "jax" / "stage_bundle.py",
        SOURCE_ROOT / "timestep" / "extrapolation.py",
        SOURCE_ROOT / "timestep" / "integrators.py",
        SOURCE_ROOT / "timestep" / "bounded_runner.py",
        SOURCE_ROOT / "timestep" / "lsrk54_runner.py",
        SOURCE_ROOT / "timestep" / "profiled_runner.py",
    )
    for path in new_core_files:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        assert loc <= 380, f"{path.name} exceeded 380 LOC budget ({loc} lines)"

    for path in (
        SOURCE_ROOT / "timestep" / "process_local_slicing.py",
        SOURCE_ROOT / "timestep" / "process_local_runner.py",
    ):
        loc = len(path.read_text(encoding="utf-8").splitlines())
        assert loc <= 500, f"{path.name} exceeded 500 LOC review threshold ({loc} lines)"
