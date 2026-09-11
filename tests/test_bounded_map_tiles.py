import jax
import jax.numpy as jnp
import numpy as np
import pytest
from genejax.kinetic import _stencils


@pytest.mark.parametrize("rows", [128, 512, 1024])
def test_bounded_interpolation_tiles_match_full_gather(monkeypatch, rows):
    monkeypatch.setattr(_stencils, "_MAP_BATCH_ROWS", rows)
    rng = np.random.default_rng(43)
    values = jnp.asarray(rng.normal(size=(1031, 80)))
    indices = jnp.asarray(rng.integers(0, 1031, size=(1031, 16)))
    weights = jnp.asarray(rng.normal(size=(1031, 16)))
    expected = jnp.sum(weights[..., None] * values[indices], axis=1)
    actual = jax.jit(lambda x: _stencils.padded_map_apply(
        x, {"indices": indices, "data": weights}))(values)
    np.testing.assert_allclose(actual, expected, rtol=2.e-12, atol=2.e-12)


@pytest.mark.parametrize("rows", [128, 4096])
@pytest.mark.parametrize("hyper", [False, True])
def test_fused_toroidal_tiles_match_separate_maps(monkeypatch, rows, hyper):
    monkeypatch.setattr(_stencils, "_MAP_BACKEND", "tile")
    monkeypatch.setattr(_stencils, "_MAP_BATCH_ROWS", rows)
    rng = np.random.default_rng(54)
    values = jnp.asarray(rng.normal(size=(5, 1031, 80, 5)))
    maps = {name: {"indices": jnp.asarray(rng.integers(0, 1031, size=(1031, 16))),
                   "data": jnp.asarray(rng.normal(size=(1031, 16)))}
            for name in ("mm", "m", "p", "pp")}
    prefac = {kind + name: jnp.asarray(rng.normal(size=1031))
              for kind in ("cd_", "hyp_") for name in ("mm", "m", "o", "p", "pp")}
    monkeypatch.setattr(_stencils, "_FUSE_Y_MAPS", False)
    reference = jax.jit(lambda x: _stencils.y_first_hyper_toroidal(
        x[2], x, maps, prefac, 2, with_hyp_y=hyper))(values)
    monkeypatch.setattr(_stencils, "_FUSE_Y_MAPS", True)
    actual = jax.jit(lambda x: _stencils.y_first_hyper_toroidal(
        x[2], x, maps, prefac, 2, with_hyp_y=hyper))(values)
    for result, expected in zip(actual, reference):
        np.testing.assert_allclose(result, expected, rtol=2.e-12, atol=2.e-12)


@pytest.mark.parametrize("batched", [False, True])
def test_csr_interpolation_matches_padded_maps(monkeypatch, batched):
    from scipy import sparse
    from genejax.kinetic.static_operator import _jax_padded_maps
    rng = np.random.default_rng(61)
    matrix = sparse.random(131, 131, density=.12, format="csr", random_state=rng,
                            data_rvs=rng.standard_normal)
    # Include an empty row, as in maps outside the computational domain.
    matrix.data[matrix.indptr[3]:matrix.indptr[4]] = 0
    matrix.eliminate_zeros()
    monkeypatch.setenv("GENEJAX_MAP_BACKEND", "csr")
    mapping = _jax_padded_maps({"p": matrix}, 131, jnp)["p"]
    values = jnp.asarray(rng.normal(size=((2, 131, 8, 5) if batched else (131, 8, 5))))
    monkeypatch.setattr(_stencils, "_MAP_BACKEND", "tile")
    fn = lambda x: _stencils.padded_map_apply(x, mapping)
    reference = jax.jit(jax.vmap(fn) if batched else fn)(values)
    monkeypatch.setattr(_stencils, "_MAP_BACKEND", "csr")
    fn = lambda x: _stencils.padded_map_apply(x, mapping)
    actual = jax.jit(jax.vmap(fn) if batched else fn)(values)
    np.testing.assert_allclose(actual, reference, rtol=2.e-12, atol=2.e-12)
