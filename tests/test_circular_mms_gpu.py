"""Whole-workflow manufactured-solution accuracy on a circular equilibrium."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from circular_mms import CircularMMS, request, write_case
from genejax.workflows import run_case

pytestmark = pytest.mark.gpu
FIELD_NAMES = ("phi", "apar", "bpar", "epar")


def _run(params, output, *, dt, steps, restart=None):
    cases = []

    def factory(model):
        case = CircularMMS(model)
        cases.append(case)
        return case.sources()

    artifacts = run_case(
        request(params, output, dt=dt, steps=steps, restart=restart),
        source_factory=factory,
    )
    return artifacts, cases[0]


def _errors(case, state):
    exact = np.asarray(case.exact(state.time))
    actual = np.asarray(state.distribution)
    mask = np.asarray(case.mask)[0, 0, :, 0, 0]
    velocity = case.model.velocity_grid
    # Species-dependent guiding-centre phase-space volume, including B_parallel*.
    b = np.asarray(case.geom[:, 0])[None, None, :, None, None]
    curl = np.asarray(case.geom[:, 4])[None, None, :, None, None]
    bps = b + np.asarray(case.p) * np.asarray(case.v) * curl
    weights = (
        case.r[None, None, :, None, None]
        * mask[None, None, :, None, None]
        * np.pi
        * bps
        * velocity.vp_weights[None, None, None, :, None]
        * velocity.mu_weights[None, None, None, None, :]
    )
    errors = {}
    max_errors = {}
    for species in range(2):
        key = f"f{species}"
        delta = actual[:, species] - exact[:, species]
        errors[key] = float(
            np.sqrt(
                np.sum(weights[:, species] * delta**2)
                / np.sum(weights[:, species] * exact[:, species] ** 2)
            )
        )
        max_errors[key] = float(np.max(np.abs(delta)) / np.max(np.abs(exact[:, species])))
    fields = np.asarray(case.exact_fields(state.time))
    for i, key in enumerate(FIELD_NAMES):
        delta = np.asarray(getattr(state.fields, key)) - fields[..., i]
        errors[key] = float(
            np.sqrt(
                np.sum(case.r[None, :] * mask * delta**2)
                / np.sum(case.r[None, :] * mask * fields[..., i] ** 2)
            )
        )
        max_errors[key] = float(np.max(np.abs(delta)) / np.max(np.abs(fields[..., i])))
    return errors, max_errors


def _check_outputs(artifacts):
    state = artifacts.run_result.state
    checkpoint = max(
        artifacts.output_dir.glob("part_*/checkpoint_1.nc"),
        key=lambda path: int(path.parent.name.split("_")[1]),
    )
    part = checkpoint.parent
    with Dataset(part / "checkpoint_1.nc") as ds:
        np.testing.assert_allclose(
            np.asarray(ds["dist_func"][0]).transpose(3, 0, 4, 2, 1),
            state.distribution,
            rtol=1.0e-13,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(ds["time"][0], state.time, rtol=0, atol=1.0e-14)
    with Dataset(part / "em_fields.nc") as ds:
        for variable, key in [("es_pot", "phi"), ("A_par", "apar"), ("B_par", "bpar")]:
            np.testing.assert_allclose(
                ds[variable][-1], getattr(state.fields, key), rtol=1.0e-13, atol=1.0e-14
            )
        np.testing.assert_allclose(ds["time"][-1], state.time, rtol=0, atol=1.0e-14)
    summary = json.loads((artifacts.output_dir / "genejax_run_summary.json").read_text())
    assert summary["final_step"] == state.step
    assert summary["final_time"] == pytest.approx(state.time)


def _snapshot(state):
    return {
        "f": np.asarray(state.distribution),
        **{key: np.asarray(getattr(state.fields, key)) for key in FIELD_NAMES},
    }


@pytest.fixture
def case_directory():
    # Keep generated meshes and checkpoints off the node's /tmp partition.
    root = Path(__file__).resolve().parents[1] / ".validation" / "circular-mms"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=root))


def test_circular_electromagnetic_bgk_mms_and_restart(case_directory: Path):
    """A short production run with analytic error, output, and restart checks."""
    params = write_case(case_directory, spacing=0.01, nphi=16, nvp=64, nmu=8)
    artifacts, case = _run(params, case_directory / "uninterrupted", dt=0.025, steps=4)
    state = artifacts.run_result.state
    assert all(device.platform == "gpu" for device in state.distribution.devices())
    assert case.model.kinetic_static_arrays["static"]["production_static_rhs"]
    assert case.model.kinetic_static_arrays["collision"]["production_collision_rhs"]
    np.testing.assert_allclose(case.geom[:, 0], case.model.mesh["abs_b"][0], rtol=1.0e-10)
    np.testing.assert_allclose(
        case.geom[:, 4], case.model.mesh["curl_normb_y"][0], rtol=1.0e-7, atol=1.0e-9
    )
    exact = np.asarray(case.exact(state.time))
    assert np.min(exact) >= 0
    evolution = np.linalg.norm(np.asarray(state.distribution) - np.asarray(case.exact(0.0)))
    assert evolution / np.linalg.norm(exact) > 1.0e-4
    errors, max_errors = _errors(case, state)
    report = {"shape": list(state.distribution.shape), "errors": errors, "max_errors": max_errors}
    (case_directory / "mms-results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    # The refined mesh must resolve every field to 1% in L2 and 2% in max norm.
    for key, bound in {
        "f0": 1.0e-5,
        "f1": 1.0e-5,
        "phi": 0.01,
        "apar": 0.01,
        "bpar": 0.01,
        "epar": 0.01,
    }.items():
        assert errors[key] < bound, report
        assert max_errors[key] < 2 * bound, report
    _check_outputs(artifacts)
    reference = _snapshot(state)
    # Cadence is one: part_3 holds step two of the already completed run.
    # Reuse that checkpoint instead of executing a separate first-half run.
    resumed, _ = _run(
        params,
        case_directory / "resumed",
        dt=0.025,
        steps=2,
        restart=artifacts.output_dir / "part_3" / "checkpoint_1.nc",
    )
    _check_outputs(resumed)
    assert resumed.run_result.state.step == 4
    assert resumed.run_result.state.time == pytest.approx(0.1)
    restarted = _snapshot(resumed.run_result.state)
    for key in reference:
        np.testing.assert_allclose(
            restarted[key], reference[key], rtol=2.0e-8, atol=2.0e-10, err_msg=f"restarted {key}"
        )
