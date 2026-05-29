from __future__ import annotations

import genejax.gyrokinetics as gk


def test_gyrokinetics_exports_state_system_and_equation_facade() -> None:
    fields = gk.PlasmaFields(
        electrostatic_potential="phi",
        parallel_vector_potential="apar",
        parallel_magnetic_perturbation="bpar",
    )
    state = gk.PlasmaState(
        time=0.0,
        step_index=0,
        distribution=gk.KineticDistribution(values="f"),
        fields=fields,
    )

    assert state.electrostatic_potential == "phi"
    assert gk.fields_from_plasma(state) is fields
    assert callable(gk.gyrokinetic_rhs)
    assert callable(gk.rk4_step)
