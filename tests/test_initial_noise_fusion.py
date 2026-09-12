"""Regression coverage for deterministic noise with bounded GPU temporaries."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.workflows.initial_state import _fused_deterministic_noise, _fused_initial_broadcast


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


@pytest.mark.parametrize('mesh_rows',[None,np.array([3,1,8,0,6,2,10],dtype=np.int64)])
@pytest.mark.parametrize('noise_level',[0.,1e-3])
def test_broadcast_noise_matches_existing(mesh_rows,noise_level):
    plane = jnp.asarray(np.linspace(.1,2.,2*7*4*5).reshape(2,7,4,5))
    mask = jnp.asarray([0,1,1,0,1,0,1],dtype=jnp.float64)
    args = (mask,7,noise_level,3,1,4,2,mesh_rows)
    reference = _fused_deterministic_noise(jnp.broadcast_to(plane[None],(5,*plane.shape)),*args)
    actual = _fused_initial_broadcast(plane,*args,n_phi=5)
    np.testing.assert_array_equal(actual,reference)


@pytest.mark.gpu
def test_target_broadcast_noise_workspace():
    if jax.default_backend() != 'gpu':
        pytest.skip('GPU compiler required')
    plane = jax.ShapeDtypeStruct((1,212387,80,20),jnp.float64)
    compiled = _fused_initial_broadcast.lower(plane,
        jax.ShapeDtypeStruct((212387,),jnp.float64),7,1e-3,0,0,0,0,n_phi=16).compile()
    stats = compiled.memory_analysis()
    assert stats.output_size_in_bytes == 43496857600
    assert stats.argument_size_in_bytes < 2800000000
    assert stats.temp_size_in_bytes < 1024*1024
