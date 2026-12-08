import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import su2

HDR = '"Inner_Iter","rms[A_Rho]","rms[A_nu]"\n'


def _hist(tmp_path, rows):
    p = tmp_path / "history.csv"
    p.write_text(HDR + "".join(f"{i},{a},{b}\n" for i, a, b in rows))
    return str(p)


def test_converged_all_columns(tmp_path):
    h = su2.check_converged(_hist(tmp_path, [(0, -5.6, -1.8), (5999, -7.95, -5.3)]), 6000, -9, 1.5)
    assert h["rms[A_nu]"] == -5.3


def test_turb_column_diverged(tmp_path):
    with pytest.raises(RuntimeError, match="A_nu"):
        su2.check_converged(_hist(tmp_path, [(0, -5.6, -1.8), (5999, -7.95, 0.5)]), 6000, -9, 1.5)


def test_turb_column_stalled(tmp_path):
    with pytest.raises(RuntimeError, match="A_nu"):
        su2.check_converged(_hist(tmp_path, [(0, -5.6, -1.8), (5999, -7.95, -3.0)]), 6000, -9, 1.5)


def test_first_column_not_converged(tmp_path):
    with pytest.raises(RuntimeError, match="nao convergiu"):
        su2.check_converged(_hist(tmp_path, [(0, -5.6, -1.8), (5999, -6.0, -5.3)]), 6000, -9, 1.5)


def test_tiny_initial_column_ok(tmp_path):
    # RhoV do primal RANS: comeca em -10.2 e termina em -9.96 -> nao e divergencia
    su2.check_converged(_hist(tmp_path, [(0, -1.0, -10.21), (600, -9.1, -9.96)]), 6000, -9, 1.5)


def test_column_grew(tmp_path):
    with pytest.raises(RuntimeError, match="A_nu"):
        su2.check_converged(_hist(tmp_path, [(0, -5.6, -7.0), (5999, -7.95, -5.0)]), 6000, -9, 1.5)


def test_evaluate_rejects_failed_design(tmp_path, monkeypatch):
    import json
    import numpy as np
    from su2opt.pipeline import Pipeline

    o = Pipeline.__new__(Pipeline)
    o._stamped = True
    o.c = type("C", (), {"work": str(tmp_path), "fail_penalty": 1.0, "obj_col": "CD", "mesh_ffd": "m.su2",
                         "adj_suffix": "_cd", "history": "history.csv", "obj_normalized": False,
                         "morph_dir": None})()
    calls = []

    def primal(d, mesh, keys=None):
        calls.append(d)
        if mesh != "m.su2":
            raise su2.SolverFailure(f"{d}/history.csv: nao convergiu")
        return {"CD": 0.02, "CL": 0.3, "AoA": 2.0, "rms[Rho]": -9.0}

    monkeypatch.setattr(o, "step2_deform", lambda d, dv, out=None: None, raising=False)
    monkeypatch.setattr(o, "step3_primal", primal, raising=False)
    monkeypatch.setattr(o, "step4_adjoint", lambda d, m, p, s, k=None: {"rms[A_Rho]": -8.0}, raising=False)
    monkeypatch.setattr(o, "step5_dot", lambda d, m, a, s, k=None: np.ones(2), raising=False)
    r = o.evaluate(np.array([1e-3, 0.0]))
    assert r["J"] == 0.04 and r["grad"] is None and "nao convergiu" in r["failed"]
    n = len(calls)
    assert o.evaluate(np.array([1e-3, 0.0]))["J"] == 0.04 and len(calls) == n  # cache
    assert open(os.path.join(tmp_path, "opt_hist.csv")).read().count("FALHOU:direct") == 1


# ---------------- executaveis e lancador MPI -------------------------------------------------------------------
def test_executable_from_su2_run(tmp_path, monkeypatch):
    exe = tmp_path / "SU2_CFD"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("SU2_RUN", str(tmp_path))
    assert su2.executable("SU2_CFD") == str(exe)
    monkeypatch.setenv("SU2_RUN", str(tmp_path / "nada"))
    with pytest.raises(SystemExit, match="SU2_RUN"):
        su2.executable("SU2_CFD")


def test_mpi_prefix(monkeypatch):
    monkeypatch.delenv("SU2_MPIRUN", raising=False)
    monkeypatch.setattr(su2, "mpi_flavor", lambda: "other")
    assert su2.mpi_prefix(4) == ["mpirun", "-np", "4"]               # MPICH/Intel: sem opcoes do Open MPI
    monkeypatch.setattr(su2, "mpi_flavor", lambda: "openmpi")
    p = su2.mpi_prefix(4)
    assert p[:2] == ["mpirun", "--oversubscribe"] and p[-2:] == ["-np", "4"]
    assert ("--allow-run-as-root" in p) == (os.geteuid() == 0)
    monkeypatch.setenv("SU2_MPIRUN", "srun -n")
    assert su2.mpi_prefix(8) == ["srun", "-n", "8"]
    monkeypatch.delenv("SU2_MPIRUN")
    monkeypatch.setattr(su2, "mpi_flavor", lambda: None)
    with pytest.raises(SystemExit, match="mpirun"):
        su2.mpi_prefix(2)


def test_negative_volume_is_registered(tmp_path, monkeypatch):
    """Volume negativo no SU2_DEF -> design rejeitado, motivo em result.json e status FALHOU:deform no opt_hist.csv."""
    import json
    import numpy as np
    from su2opt.pipeline import Pipeline

    log = tmp_path / "SU2_DEF.log"
    log.write_text("Computing volumes...\nThere are 0 elements with negative volume.\n")
    su2.check_deform(str(log))                                   # 0 -> passa
    log.write_text("There are 37 elements with negative volume.\n")
    with pytest.raises(su2.SolverFailure, match="37 elementos com volume negativo"):
        su2.check_deform(str(log))

    o = Pipeline.__new__(Pipeline)
    o._stamped = True
    o.c = type("C", (), {"work": str(tmp_path), "fail_penalty": 1.0, "obj_col": "CD", "mesh_ffd": "m.su2",
                         "adj_suffix": "_cd", "history": "history.csv", "obj_normalized": False,
                         "morph_dir": None})()

    def deform(d, dv, out=None):
        raise su2.SolverFailure(f"{d}/SU2_DEF.log: 37 elementos com volume negativo apos a deformacao")

    monkeypatch.setattr(o, "step2_deform", deform, raising=False)
    monkeypatch.setattr(o, "step3_primal", lambda d, mesh, keys=None: {"CD": 0.02, "CL": 0.3, "rms[Rho]": -9.0},
                        raising=False)
    monkeypatch.setattr(o, "step4_adjoint", lambda *a, **k: {"rms[A_Rho]": -8.0}, raising=False)
    monkeypatch.setattr(o, "step5_dot", lambda *a, **k: np.ones(2), raising=False)
    r = o.evaluate(np.array([0.0, 2e-3]))
    assert r["grad"] is None and "volume negativo" in r["failed"]
    key = o.design_dir(np.array([0.0, 2e-3]))[0]
    assert "volume negativo" in json.load(open(tmp_path / f"dsn_{key}" / "result.json"))["failed"]
    assert "FALHOU:deform" in open(tmp_path / "opt_hist.csv").read()
