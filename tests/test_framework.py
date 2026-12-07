"""Config (4 arquivos), registro de restricoes e montagem do adjunto combinado (C_L fixo), sem SU2."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import su2
from su2opt.config import Case
from su2opt.constraints import ConstraintSet
from su2opt.constraints.aero import AeroBound
from su2opt.pipeline import Pipeline

RANS = os.path.join(os.path.dirname(__file__), "..", "cases", "oneram6_rans")


def copy_case(tmp_path):
    d = tmp_path / "caso"
    d.mkdir()
    for f in ("design.yaml", "solver.cfg", "constraints.yaml", "optimizer.yaml", "solver_adjoint.cfg"):
        shutil.copy(os.path.join(RANS, f), d / f)
    return d


def test_case_autodetect():
    c = Case(RANS)
    assert c.markers == ["WING"] and c.sym_markers == ["SYMMETRY"] and c.monitoring == ["WING"]
    assert (c.objective, c.adj_suffix, c.obj_col) == ("DRAG", "_cd", "CD")
    assert c.viscous and c.fixed_cl and c.stage_cfg["adjoint"]["CFL_NUMBER"] == "10"
    assert [y["type"] for y in c.constraints] == ["thickness", "le_radius", "volume", "buffet"]


def test_unknown_key_is_an_error(tmp_path):
    d = copy_case(tmp_path)
    with open(d / "optimizer.yaml", "a") as f:
        f.write("max_iter: 3\n")          # erro de digitacao (o certo e maxiter)
    with pytest.raises(SystemExit, match="max_iter"):
        Case(str(d))


def test_disable_constraint(tmp_path):
    d = copy_case(tmp_path)
    txt = open(d / "constraints.yaml").read().replace("enabled: true", "enabled: false")
    open(d / "constraints.yaml", "w").write(txt)
    assert "buffet" not in [y["type"] for y in Case(str(d)).constraints]


def test_aero_bound_normalization():
    a = AeroBound("BUFFET", max_rel=1.0)
    a.set_baseline(2e-3)
    res = {"functionals": {"BUFFET": {"value": 2.5e-3, "grad": [1e-3, -2e-3]}}}
    g, J = a.value_and_grad(res)
    assert np.isclose(g[0], -0.25) and np.allclose(J, [[-0.5, 1.0]])
    assert a.value_and_grad({"failed": "x"})[0][0] == -1.0
    with pytest.raises(SystemExit):
        AeroBound("BUFFET", max=1, viscous=False)


def test_functional_combo_cfg(tmp_path, monkeypatch):
    """C_L fixo: dF/dCL por diferenca central em alfa e adjunto de F - dF/dCL * CL com sufixo _combo."""
    c = Case(RANS)
    c.work = str(tmp_path)
    p = Pipeline(c)
    d = tmp_path / "dsn"
    (d / "direct").mkdir(parents=True)
    (d / "direct" / "history.csv").write_text('"Inner_Iter","rms[Rho]","CL","AoA","Buffet"\n0,-1,0.1,1,1\n10,-10,0.26,2.5,1e-3\n')
    for f in ("restart_flow.dat", "flow.meta"):
        (d / "direct" / f).write_text("x")
    seen = {}

    def primal(dd, mesh, keys=None):
        a = float(keys["AOA"])
        seen.setdefault("aoa", []).append(a)
        assert keys["FIXED_CL_MODE"] == "NO" and keys["DISCARD_INFILES"] == "YES"
        assert not os.path.islink(os.path.join(dd, "flow.meta"))   # copia, nao link
        return {"Buffet": 1e-3 + 2e-4 * (a - 2.5), "CL": 0.26 + 0.1 * (a - 2.5)}

    def adjoint(dd, mesh, pd, suffix, keys=None):
        seen["adj"] = (suffix, keys)
        return {"Sens_AoA": 0.0}

    def dot(dd, mesh, ad, suffix, keys=None):
        seen["dot"] = (suffix, keys)
        return np.zeros(3)

    monkeypatch.setattr(p, "step3_primal", primal)
    monkeypatch.setattr(p, "step4_adjoint", adjoint)
    monkeypatch.setattr(p, "step5_dot", dot)
    out = p.functional(str(d), "mesh.su2", "BUFFET")
    assert np.allclose(sorted(seen["aoa"]), [2.45, 2.55])
    assert np.isclose(out["dF_dCL"], 2e-3) and out["value"] == 1e-3
    suffix, keys = seen["adj"]
    assert suffix == "_combo" and keys["OBJECTIVE_FUNCTION"] == "( LIFT, BUFFET )"
    assert keys["MARKER_MONITORING"] == "( WING, WING )" and keys["OBJECTIVE_WEIGHT"].startswith("( -2.0") and keys["OBJECTIVE_WEIGHT"].endswith(", 1.0 )")
    assert "HISTORY_OUTPUT" not in seen["dot"][1]


def set_condition(d, block):
    txt = open(d / "optimizer.yaml").read()
    txt = txt[:txt.index("condition:")] + block
    open(d / "optimizer.yaml", "w").write(txt)


def test_condition_fixed_alpha(tmp_path):
    d = copy_case(tmp_path)
    set_condition(d, "condition:\n  mode: fixed_alpha\n  alpha: 2.5\n")
    txt = open(d / "constraints.yaml").read().replace("enabled: false", "enabled: true")
    open(d / "constraints.yaml", "w").write(txt)
    c = Case(str(d))
    assert not c.fixed_cl and c.condition_keys == {"FIXED_CL_MODE": "NO", "AOA": "2.5"}
    assert "LIFT" in [y.get("functional") for y in c.constraints]
    p = Pipeline(c)
    assert p._cfg("adjoint", {})["FIXED_CL_MODE"] == "NO" and p._cfg("primal", {})["AOA"] == "2.5"


def test_condition_errors(tmp_path):
    d = copy_case(tmp_path)
    set_condition(d, "condition:\n  mode: fixed_alpha\n  target_cl: 0.3\n")
    with pytest.raises(SystemExit, match="target_cl"):
        Case(str(d))
    with pytest.raises(SystemExit, match="LIFT"):
        AeroBound("LIFT", min_rel=1.0, fixed_cl=True)   # a C_L fixo uma restricao de C_L nao tem efeito


def test_stamp_blocks_mixed_cache(tmp_path):
    d = copy_case(tmp_path)
    c = Case(str(d))
    c.work = str(tmp_path / "work")
    Pipeline(c).check_stamp()                 # cria work/stamp.json
    set_condition(d, "condition:\n  mode: fixed_alpha\n")
    c2 = Case(str(d))
    c2.work = c.work
    with pytest.raises(SystemExit, match="condition"):
        Pipeline(c2).check_stamp()
