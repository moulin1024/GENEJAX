import pytest

from genejax.workflows.preprocess_cli import _preflight_phi_sharding


def _write_params(path, *, n_phi: int, n_procs_phi: int) -> None:
    path.write_text(
        f"""
&params_mesh
n_points_phi = {n_phi}
/
&params_parallelization
n_procs_phi = {n_procs_phi}
/
""",
        encoding="utf-8",
    )


def test_phi_sharding_preflight_warns_for_small_local_phi(tmp_path, capsys):
    params = tmp_path / "params_in.txt"
    _write_params(params, n_phi=32, n_procs_phi=16)

    _preflight_phi_sharding(params)

    captured = capsys.readouterr()
    assert "local_phi=2" in captured.out
    assert "halo_amplification=3" in captured.out
    assert "WARNING" in captured.out


def test_phi_sharding_preflight_accepts_recommended_local_phi(tmp_path, capsys):
    params = tmp_path / "params_in.txt"
    _write_params(params, n_phi=32, n_procs_phi=8)

    _preflight_phi_sharding(params)

    captured = capsys.readouterr()
    assert "local_phi=4" in captured.out
    assert "WARNING" not in captured.out


def test_phi_sharding_preflight_rejects_local_phi_smaller_than_halo(tmp_path):
    params = tmp_path / "params_in.txt"
    _write_params(params, n_phi=16, n_procs_phi=16)

    with pytest.raises(SystemExit, match="smaller than halo_width"):
        _preflight_phi_sharding(params)


def test_phi_sharding_preflight_rejects_nondivisible_phi(tmp_path):
    params = tmp_path / "params_in.txt"
    _write_params(params, n_phi=30, n_procs_phi=16)

    with pytest.raises(SystemExit, match="requires.*divisible"):
        _preflight_phi_sharding(params)
