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
                         "adj_suffix": "_cd", "history": "history.csv", "obj_normalized": False})()
    calls = []

    def primal(d, mesh, keys=None):
        calls.append(d)
        if mesh != "m.su2":
            raise su2.SolverFailure(f"{d}/history.csv: nao convergiu")
        return {"CD": 0.02, "CL": 0.3, "AoA": 2.0, "rms[Rho]": -9.0}

    monkeypatch.setattr(o, "step2_deform", lambda d, dv: None, raising=False)
    monkeypatch.setattr(o, "step3_primal", primal, raising=False)
    monkeypatch.setattr(o, "step4_adjoint", lambda d, m, p, s, k=None: {"rms[A_Rho]": -8.0}, raising=False)
    monkeypatch.setattr(o, "step5_dot", lambda d, m, a, s, k=None: np.ones(2), raising=False)
    r = o.evaluate(np.array([1e-3, 0.0]))
    assert r["J"] == 0.04 and r["grad"] is None and "nao convergiu" in r["failed"]
    n = len(calls)
    assert o.evaluate(np.array([1e-3, 0.0]))["J"] == 0.04 and len(calls) == n  # cache
    assert open(os.path.join(tmp_path, "opt_hist.csv")).read().count("FALHOU:direct") == 1
