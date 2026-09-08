"""Keep independent numerical test modules from retaining each other's executables."""

import gc
import sys

import pytest


@pytest.fixture(scope="module", autouse=True)
def release_module_executables():
    yield
    # Runs stay intact: this is only teardown between independent test modules.
    if "jax" in sys.modules:
        sys.modules["jax"].clear_caches()
    gc.collect()


def pytest_runtest_setup(item):
    if item.get_closest_marker("gpu") is not None:
        jax = pytest.importorskip("jax")
        try:
            devices = jax.devices()
        except RuntimeError as exc:
            pytest.skip(f"JAX GPU unavailable: {exc}")
        if not any(device.platform == "gpu" for device in devices):
            pytest.skip("requires an available JAX GPU device")
