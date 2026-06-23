from __future__ import annotations

import inspect

import numpy as np
import pytest

from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.kinetic.terms.static_vlasov import (
    StaticVlasovDiagnostics,
    StaticVlasovPlan,
    build_static_vlasov_field_coefficient,
    build_static_vlasov_rhs,
    static_vlasov_field_vp_advection,
    static_vlasov_phi_advection,
    static_vlasov_vp_advection,
)
from genejax_refactor.math_ops.stencils import (
    centered_periodic_derivative_4th,
    centered_vp_derivative_4th,
)


def test_static_vlasov_vp_advection_uses_precomputed_derivative() -> None:
    import jax.numpy as jnp

    distribution = jnp.ones((1, 1, 2, 4, 1))
    vp = jnp.linspace(-1.0, 1.0, 4)
    dfdvp = jnp.ones_like(distribution) * 2.0
    vp_advection = jnp.asarray(3.0)

    rhs = static_vlasov_vp_advection(distribution, vp, vp_advection, dfdvp=dfdvp)

    np.testing.assert_allclose(np.asarray(rhs), np.asarray(-6.0 * jnp.ones_like(distribution)))


def test_static_vlasov_phi_advection_uses_periodic_derivative() -> None:
    import jax.numpy as jnp

    dphi = 0.5
    distribution = jnp.arange(6 * 1 * 1 * 2 * 1, dtype=jnp.float32).reshape((6, 1, 1, 2, 1))
    phi_advection = jnp.ones_like(distribution) * 2.0

    rhs = static_vlasov_phi_advection(distribution, dphi, phi_advection)

    expected = -phi_advection * centered_periodic_derivative_4th(distribution, dphi, axis=0)
    np.testing.assert_allclose(np.asarray(rhs), np.asarray(expected))


def test_build_static_vlasov_rhs_computes_migrated_subterms() -> None:
    import jax.numpy as jnp

    vp = jnp.linspace(-1.0, 1.0, 5)
    distribution = jnp.arange(6 * 1 * 2 * 5 * 1, dtype=jnp.float32).reshape((6, 1, 2, 5, 1))
    vp_advection = jnp.ones_like(distribution) * 0.25
    phi_advection = jnp.ones_like(distribution) * -0.5
    inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "vp": vp,
            "vp_advection": vp_advection,
            "dphi": 0.2,
            "phi_advection": phi_advection,
        },
    )

    result = build_static_vlasov_rhs(inputs)

    expected = -vp_advection * centered_vp_derivative_4th(
        distribution,
        vp,
    ) - phi_advection * centered_periodic_derivative_4th(distribution, 0.2, axis=0)
    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(expected))
    assert isinstance(result.diagnostics, StaticVlasovDiagnostics)
    assert result.diagnostics.subterms.names == ("vp_advection", "phi_advection")
    assert result.diagnostics.math_ops == (
        "centered_vp_derivative_4th",
        "centered_periodic_derivative_4th",
    )
    assert result.diagnostics.reused_dfdvp is False
    assert result.diagnostics.reused_dfdphi is False


def test_build_static_vlasov_rhs_reports_reused_derivatives() -> None:
    import jax.numpy as jnp

    vp = jnp.linspace(-1.0, 1.0, 5)
    distribution = jnp.ones((6, 1, 2, 5, 1))
    dfdvp = jnp.ones_like(distribution)
    dfdphi = jnp.ones_like(distribution) * -2.0
    inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "vp": vp,
            "vp_advection": 0.25,
            "dphi": 0.2,
            "phi_advection": -0.5,
        },
    )

    result = build_static_vlasov_rhs(inputs, dfdvp=dfdvp, dfdphi=dfdphi)

    assert isinstance(result.diagnostics, StaticVlasovDiagnostics)
    assert result.diagnostics.reused_dfdvp is True
    assert result.diagnostics.reused_dfdphi is True


def test_production_static_vlasov_prefers_vp_halo_kernel() -> None:
    import jax.numpy as jnp

    calls = []
    distribution = jnp.ones((2, 1, 3, 4, 1))
    fields = {
        "phi": jnp.ones((2, 3)),
        "apar": jnp.ones((2, 3)) * 2.0,
        "bpar": jnp.ones((2, 3)) * 3.0,
    }
    vp_halo = jnp.ones((2, 1, 3, 8, 1)) * 4.0
    dfdvp = jnp.ones_like(distribution) * 5.0

    def halo_kernel(f, phi, apar, bpar, halo, species_params, arrays, prefactors):
        calls.append(("halo", halo.shape))
        return f + halo[..., 2:6, :]

    def terms_kernel(f, phi, apar, bpar, dfdvp_arg, hyp_vp, species_params, arrays, prefactors):
        calls.append(("terms", dfdvp_arg.shape))
        return f + dfdvp_arg

    inputs = KineticTermInputs(
        distribution=distribution,
        fields=fields,
        static_arrays={
            "production_static_rhs": True,
            "static_toroidal_kernel_with_vp_halo": halo_kernel,
            "static_toroidal_kernel_with_vp_terms": terms_kernel,
            "static_toroidal_kernel": lambda f, *args: f,
            "static_species_params": jnp.ones((1, 5)),
            "static_arrays": {},
            "static_prefactors": {},
        },
    )

    result = build_static_vlasov_rhs(inputs, dfdvp=dfdvp, vp_halo=vp_halo)

    assert calls == [("halo", vp_halo.shape)]
    assert result.diagnostics.reused_dfdvp is True
    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(distribution + 4.0))


def test_static_toroidal_kernel_accepts_vp_halo_stack() -> None:
    from genejax_refactor.kinetic.static_operator import static_toroidal_kernel

    assert "vp_halo_stack" in inspect.signature(static_toroidal_kernel).parameters


def test_vp_halo_static_stencil_matches_zero_boundary_stencil() -> None:
    import jax.numpy as jnp

    from genejax_refactor.kinetic._stencils import vp_terms_all
    from genejax_refactor.kinetic.static_operator import vp_terms_from_halo_all, vp_terms_from_halo_mu

    distribution = jnp.asarray(np.arange(3 * 6 * 2, dtype=np.float64).reshape((3, 6, 2)))
    halo = jnp.concatenate(
        (
            jnp.zeros_like(distribution[:, :2, :]),
            distribution,
            jnp.zeros_like(distribution[:, :2, :]),
        ),
        axis=1,
    )

    dfdvp, hyp_vp = vp_terms_from_halo_all(
        halo,
        distribution,
        jnp.asarray(2.0, dtype=jnp.float64),
        jnp.asarray(3.0, dtype=jnp.float64),
        with_hyp_vp=True,
    )
    expected_dfdvp, expected_hyp_vp = vp_terms_all(
        distribution,
        jnp.asarray(2.0, dtype=jnp.float64),
        jnp.asarray(3.0, dtype=jnp.float64),
        with_hyp_vp=True,
    )

    np.testing.assert_allclose(np.asarray(dfdvp), np.asarray(expected_dfdvp))
    np.testing.assert_allclose(np.asarray(hyp_vp), np.asarray(expected_hyp_vp))

    mu_index = 1
    dfdvp_mu, hyp_vp_mu = vp_terms_from_halo_mu(
        halo[:, :, mu_index],
        distribution[:, :, mu_index],
        jnp.asarray(2.0, dtype=jnp.float64),
        jnp.asarray(3.0, dtype=jnp.float64),
        with_hyp_vp=True,
    )
    np.testing.assert_allclose(np.asarray(dfdvp_mu), np.asarray(expected_dfdvp[:, :, mu_index]))
    np.testing.assert_allclose(np.asarray(hyp_vp_mu), np.asarray(expected_hyp_vp[:, :, mu_index]))


def test_build_static_vlasov_field_coefficient_interpolates_fields() -> None:
    import jax.numpy as jnp

    distribution = jnp.ones((2, 3, 2, 4, 1))
    phi = jnp.asarray(
        [
            [1.0, 2.0, 4.0, 8.0],
            [10.0, 20.0, 40.0, 80.0],
        ]
    )
    indices = jnp.asarray([[0, 2], [1, 3]])
    weights = jnp.asarray([[0.25, 0.75], [0.5, 0.5]])
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"phi": phi},
        static_arrays={
            "field_interp_indices": indices,
            "field_interp_weights": weights,
        },
    )

    coefficient = build_static_vlasov_field_coefficient(inputs, "phi")

    expected_mesh = jnp.asarray(
        [
            [0.25 * 1.0 + 0.75 * 4.0, 0.5 * 2.0 + 0.5 * 8.0],
            [0.25 * 10.0 + 0.75 * 40.0, 0.5 * 20.0 + 0.5 * 80.0],
        ]
    )
    assert coefficient.shape == (2, 1, 2, 1, 1)
    np.testing.assert_allclose(np.asarray(coefficient[:, 0, :, 0, 0]), np.asarray(expected_mesh))


def test_build_static_vlasov_field_coefficient_requires_field() -> None:
    import jax.numpy as jnp

    inputs = KineticTermInputs(
        distribution=jnp.ones((1, 1, 1, 2, 1)),
        static_arrays={
            "field_interp_indices": jnp.asarray([[0]]),
            "field_interp_weights": jnp.asarray([[1.0]]),
        },
    )

    with pytest.raises(ValueError, match="fields\\['phi'\\]"):
        build_static_vlasov_field_coefficient(inputs, "phi")


def test_static_vlasov_field_vp_advection_uses_interpolated_coefficient() -> None:
    import jax.numpy as jnp

    vp = jnp.linspace(-1.0, 1.0, 4)
    distribution = jnp.arange(2 * 1 * 2 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 2, 4, 1))
    phi = jnp.asarray(
        [
            [1.0, 2.0, 4.0, 8.0],
            [10.0, 20.0, 40.0, 80.0],
        ]
    )
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"phi": phi},
        static_arrays={
            "vp": vp,
            "field_interp_indices": jnp.asarray([[0, 2], [1, 3]]),
            "field_interp_weights": jnp.asarray([[0.25, 0.75], [0.5, 0.5]]),
        },
    )

    rhs = static_vlasov_field_vp_advection(inputs, "phi")

    coefficient = build_static_vlasov_field_coefficient(inputs, "phi")
    expected = -coefficient * centered_vp_derivative_4th(distribution, vp)
    np.testing.assert_allclose(np.asarray(rhs), np.asarray(expected))


def test_build_static_vlasov_rhs_adds_field_vp_advection_subterm() -> None:
    import jax.numpy as jnp

    vp = jnp.linspace(-1.0, 1.0, 4)
    distribution = jnp.arange(2 * 1 * 2 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 2, 4, 1))
    phi = jnp.asarray(
        [
            [1.0, 2.0, 4.0, 8.0],
            [10.0, 20.0, 40.0, 80.0],
        ]
    )
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"phi": phi},
        static_arrays={
            "vp": vp,
            "vp_advection": 0.25,
            "field_vp_advection_field": "phi",
            "field_interp_indices": jnp.asarray([[0, 2], [1, 3]]),
            "field_interp_weights": jnp.asarray([[0.25, 0.75], [0.5, 0.5]]),
        },
    )

    result = build_static_vlasov_rhs(inputs)

    dfdvp = centered_vp_derivative_4th(distribution, vp)
    coefficient = build_static_vlasov_field_coefficient(inputs, "phi")
    expected = -0.25 * dfdvp - coefficient * dfdvp
    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(expected))
    assert isinstance(result.diagnostics, StaticVlasovDiagnostics)
    assert result.diagnostics.subterms.names == ("vp_advection", "field_vp_advection")
    assert result.diagnostics.math_ops == ("centered_vp_derivative_4th", "weighted_gather_sum")


def test_build_static_vlasov_rhs_uses_typed_plan() -> None:
    import jax.numpy as jnp

    vp = jnp.linspace(-1.0, 1.0, 4)
    distribution = jnp.arange(2 * 1 * 2 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 2, 4, 1))
    phi = jnp.asarray(
        [
            [1.0, 2.0, 4.0, 8.0],
            [10.0, 20.0, 40.0, 80.0],
        ]
    )
    inputs = KineticTermInputs(
        distribution=distribution,
        fields={"phi": phi},
        static_arrays={
            "vp": vp,
            "vp_advection": 0.25,
            "dphi": 0.5,
            "phi_advection": 0.1,
            "field_interp_indices": jnp.asarray([[0, 2], [1, 3]]),
            "field_interp_weights": jnp.asarray([[0.25, 0.75], [0.5, 0.5]]),
        },
    )
    plan = StaticVlasovPlan(
        include_vp_advection=False,
        include_phi_advection=True,
        field_vp_advection_field="phi",
    )

    result = build_static_vlasov_rhs(inputs, plan=plan)

    expected = static_vlasov_phi_advection(
        distribution,
        0.5,
        0.1,
    ) + static_vlasov_field_vp_advection(inputs, "phi")
    np.testing.assert_allclose(np.asarray(result.rhs), np.asarray(expected))
    assert isinstance(result.diagnostics, StaticVlasovDiagnostics)
    assert result.diagnostics.subterms.names == ("phi_advection", "field_vp_advection")
    assert result.diagnostics.math_ops == (
        "centered_periodic_derivative_4th",
        "centered_vp_derivative_4th",
        "weighted_gather_sum",
    )


def test_build_static_vlasov_rhs_rejects_empty_plan() -> None:
    import jax.numpy as jnp

    inputs = KineticTermInputs(
        distribution=jnp.ones((1, 1, 1, 4, 1)),
        static_arrays={"vp": jnp.linspace(-1.0, 1.0, 4)},
    )

    with pytest.raises(ValueError, match="at least one subterm"):
        build_static_vlasov_rhs(inputs, plan=StaticVlasovPlan(include_vp_advection=False))


def test_build_static_vlasov_rhs_field_vp_advection_requires_named_field() -> None:
    import jax.numpy as jnp

    inputs = KineticTermInputs(
        distribution=jnp.ones((1, 1, 1, 4, 1)),
        static_arrays={
            "vp": jnp.linspace(-1.0, 1.0, 4),
            "vp_advection": 0.25,
            "field_vp_advection_field": "phi",
            "field_interp_indices": jnp.asarray([[0]]),
            "field_interp_weights": jnp.asarray([[1.0]]),
        },
    )

    with pytest.raises(ValueError, match="fields\\['phi'\\]"):
        build_static_vlasov_rhs(inputs)


def test_build_static_vlasov_rhs_requires_vp_advection() -> None:
    import jax.numpy as jnp

    inputs = KineticTermInputs(
        distribution=jnp.ones((1, 1, 1, 4, 1)),
        static_arrays={"vp": jnp.linspace(-1.0, 1.0, 4)},
    )

    with pytest.raises(ValueError, match="vp_advection"):
        build_static_vlasov_rhs(inputs)
