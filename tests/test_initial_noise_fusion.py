"""Regression coverage for deterministic noise with bounded GPU temporaries."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.workflows.initial_state import _fused_deterministic_noise


@pytest.mark.parametrize("offsets", [(0, 0, 0, 0), (3, 1, 4, 2)])
def test_fused_noise_matches_integer_reference(offsets):
    shape = (3, 2, 7, 4, 5)
    f = np.linspace(0.1, 2.0, np.prod(shape)).reshape(shape)
    mask = np.asarray([0, 1, 1, 0, 1, 0, 1], dtype=np.float64)
    phi, species, point, vp, mu = np.indices(shape, dtype=np.int64)
    p0, s0, v0, m0 = offsets
    key = (7 + (species+s0+1)*1000003 + (phi+p0+1)*10007
           + (point+1)*101 + (vp+v0+1)*17 + mu+m0+1)
    noise = ((key*1103515245+12345) % 2147483648).astype(np.float64)/2147483648
    expected = f*(1 + 1e-3*noise*mask[None, None, :, None, None])
    actual = _fused_deterministic_noise(jnp.asarray(f), jnp.asarray(mask), 7, 1e-3, *offsets)
    np.testing.assert_allclose(actual, expected, rtol=3e-16, atol=0)


@pytest.mark.gpu
def test_full_case_noise_has_no_full_size_gpu_temporaries():
    # Compile abstract inputs: do not allocate the 20-GiB distribution.
    if jax.default_backend() != "gpu":
        pytest.skip("GPU compiler required")
    compiled = _fused_deterministic_noise.lower(
        jax.ShapeDtypeStruct((32, 2, 26918, 80, 20), jnp.float64),
        jax.ShapeDtypeStruct((26918,), jnp.float64), 7, 1e-3, 0, 0, 0, 0,
    ).compile()
    assert compiled.memory_analysis().temp_size_in_bytes < 1024*1024
