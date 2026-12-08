"""Config (4 arquivos), registro de restricoes e montagem do adjunto combinado (C_L fixo), sem SU2."""
import json
import re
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


# ---------------- objetivo combinado, sufixo com varios marcadores, boundaries, PREENCHER -----------------------
from su2opt.config import adj_suffix, objective_keys   # noqa: E402

CASES = os.path.join(os.path.dirname(__file__), "..", "cases")


def test_adj_suffix_and_objective_keys():
    assert adj_suffix(["DRAG"], 1) == "_cd"
    assert adj_suffix(["DRAG"], 2) == "_combo"          # SU2 repete o objetivo por marcador -> nObj > 1
    assert adj_suffix(["DRAG", "BUFFET"], 1) == "_combo"
    k = objective_keys(["DRAG", "BUFFET"], [2.0, 0.5], ["A", "B"])
    assert k["OBJECTIVE_FUNCTION"] == "( DRAG, DRAG, BUFFET, BUFFET )"
    assert k["MARKER_MONITORING"] == "( A, B, A, B )"
    assert [float(x) for x in k["OBJECTIVE_WEIGHT"].strip("() ").split(",")] == [2.0, 2.0, 0.5, 0.5]


def with_objective(tmp_path, block, cond="condition:\n  mode: fixed_alpha\n  alpha: 0\n"):
    d = copy_case(tmp_path)
    set_condition(d, cond + block)
    return d


def test_objective_block(tmp_path):
    d = with_objective(tmp_path, "objective:\n  BUFFET: 1.0\n  DRAG: 2.0\n")
    c = Case(str(d))
    assert c.obj_terms == ["DRAG", "BUFFET"] and c.obj_weights == [2.0, 1.0] and c.adj_suffix == "_combo"
    c.work = str(tmp_path / "work")
    os.makedirs(c.work)
    json.dump({"DRAG": 0.02, "BUFFET": -1e-3}, open(os.path.join(c.work, "objective_norm.json"), "w"))
    p = Pipeline(c)
    assert np.isclose(p.objective_value({"CD": 0.01, "Buffet": 2e-3}), 2 * 0.5 + 2.0)
    k = p.objective_run_keys()
    assert k["OBJECTIVE_FUNCTION"] == "( DRAG, BUFFET )" and np.allclose(
        [float(x) for x in k["OBJECTIVE_WEIGHT"].strip("() ").split(",")], [0.1, 1.0])   # max 1
    assert np.isclose(p.objective_grad_scale(), 1000.0)
    assert "objective" in c.stamp()


@pytest.mark.parametrize("block,cond,msg", [
    ("objective:\n  DRAG: 1\n  BUFFET: 1\n", "condition:\n  mode: fixed_cl\n  target_cl: 0.26\n", "alfa fixo"),
    ("objective:\n  DRAG: 1\n  LIFT: -1\n", "condition:\n  mode: fixed_alpha\n", "termo de forca"),
    ("objective:\n  DRAG: 1\n  XYZ: 1\n", "condition:\n  mode: fixed_alpha\n", "XYZ")])
def test_objective_errors(tmp_path, block, cond, msg):
    with pytest.raises(SystemExit, match=msg):
        Case(str(with_objective(tmp_path, block, cond)))


def test_objective_buffet_needs_viscous(tmp_path):
    d = tmp_path / "eu"
    shutil.copytree(os.path.join(CASES, "oneram6_euler"), d, ignore=shutil.ignore_patterns("work", "logs", "*.su2"))
    with open(d / "optimizer.yaml", "a") as f:
        f.write("objective:\n  DRAG: 1\n  BUFFET: 1\n")
    with pytest.raises(SystemExit, match="viscoso"):
        Case(str(d))


def boundaries_case(tmp_path, bnd):
    d = copy_case(tmp_path)
    (d / "m.su2").write_text("NDIME= 3\nNMARK= 3\nMARKER_TAG= FAIR\nMARKER_TAG= LEG\nMARKER_TAG= FAR\n")
    y = open(d / "design.yaml").read().replace("mesh: mesh_ONERAM6_turb_hexa_43008.su2", "mesh: m.su2")
    open(d / "design.yaml", "w").write(y + bnd)
    cfg = "".join(l for l in open(d / "solver.cfg") if not l.startswith(("MARKER_", "DV_MARKER")))
    open(d / "solver.cfg", "w").write(cfg)
    return d


def test_boundaries_generate_markers(tmp_path):
    d = boundaries_case(tmp_path, "boundaries:\n  deform: [FAIR]\n  walls: [FAIR, LEG]\n  farfield: [FAR]\n")
    c = Case(str(d))
    assert c.markers == ["FAIR"] and c.monitoring == ["FAIR", "LEG"] and c.adj_suffix == "_combo"
    k = Pipeline(c)._cfg("primal", {})
    assert k["MARKER_HEATFLUX"] == "( FAIR, 0.0, LEG, 0.0 )" and k["MARKER_FAR"] == "( FAR )"
    assert k["DV_MARKER"] == "( FAIR )" and "MARKER_SYM" not in k


@pytest.mark.parametrize("bnd,msg", [
    ("boundaries:\n  deform: [FAIR]\n  walls: [FAIR]\n  farfield: [FAR]\n", "sem condicao"),
    ("boundaries:\n  deform: [FAIRX]\n  walls: [FAIRX, LEG]\n  farfield: [FAR]\n", "nao existem")])
def test_boundaries_errors(tmp_path, bnd, msg):
    with pytest.raises(SystemExit, match=msg):
        Case(str(boundaries_case(tmp_path, bnd)))


def test_fill_marker_detected(tmp_path):
    d = copy_case(tmp_path)
    with open(d / "solver.cfg", "a") as f:
        f.write("REYNOLDS_NUMBER= PREENCHER\n% PREENCHER em comentario nao conta\n")
    with pytest.raises(SystemExit, match=r"solver.cfg:\d+: REYNOLDS_NUMBER= PREENCHER"):
        Case(str(d))


def test_max_displacement(tmp_path):
    d = copy_case(tmp_path)
    y = open(d / "design.yaml").read()
    open(d / "design.yaml", "w").write(y.replace("bound: 0.5", "max_displacement: 0.05"))
    assert np.isclose(Case(str(d)).dv_bound, 0.05 / 0.01)
    open(d / "design.yaml", "w").write(y.replace("bound: 0.5", "bound: 0.5\n  max_displacement: 0.05"))
    with pytest.raises(SystemExit, match="max_displacement"):
        Case(str(d))


def test_param_python_config(tmp_path):
    """param: python: forma de 1 caixa vira boxes[0]; boxes + protect; sem FFD_DEFINITION no cfg; stamp muda;
    chaves so do modo python recusadas no modo su2."""
    d = copy_case(tmp_path)
    y = open(d / "design.yaml").read()
    open(d / "design.yaml", "w").write("param: python\n" + y)
    c = Case(str(d))
    assert c.param == "python" and len(c.ffd_boxes) == 1 and c.ffd_boxes[0]["tag"] == c.ffd_tag
    assert "FFD_DEFINITION" not in Pipeline(c)._cfg("deform", {})
    (tmp_path / "b").mkdir()
    assert c.stamp()["param"][0] == "python" and "param" not in Case(str(copy_case(tmp_path / "b"))).stamp()
    box = "    - {tag: A, degree: [2, 2, 1], definition: [" + ", ".join(["0"] * 24) + "]}\n"
    two = ("param: python\nffd:\n  boxes:\n" + box + box.replace("A,", "B,") +
           "  protect: {markers: auto, blend: 0.01}\n")
    body = re.sub(r"ffd:.*?\n(?=\S)", "", y, flags=re.S)
    open(d / "design.yaml", "w").write(two + body)
    c = Case(str(d))
    assert [b["tag"] for b in c.ffd_boxes] == ["A", "B"] and c.ffd_protect["blend"] == 0.01
    open(d / "design.yaml", "w").write(two.replace("B,", "A,") + body)
    with pytest.raises(SystemExit, match="repetidas"):
        Case(str(d))
    open(d / "design.yaml", "w").write(two.replace("param: python\n", "") + body)
    with pytest.raises(SystemExit, match="so existe com param: python"):
        Case(str(d))


def test_cluster_queue_paths(tmp_path):
    """cluster.yaml com runner: queue: malha relativa a raiz da rede, pastas SIMULATION/SANDBOX/POSPROC e
    malhas deformadas ao lado da baseline; cfg com caminhos do servidor."""
    d = copy_case(tmp_path)
    root = tmp_path / "rede"
    (root / "MESH" / "caso").mkdir(parents=True)
    y = open(d / "design.yaml").read()
    mesh = re.search(r"^mesh:\s*(\S+)", y, re.M).group(1)
    shutil.copy(os.path.join(RANS, mesh), root / "MESH" / "caso" / "base.su2")
    open(d / "design.yaml", "w").write(re.sub(r"^mesh:.*$", "mesh: MESH/caso/base.su2", y, flags=re.M))
    (d / "cluster.yaml").write_text(f'runner: queue\nroot_windows: "{root}"\nroot_unix: "/srv/p"\nncpus: 8\n')
    c = Case(str(d))
    assert c.mesh == os.path.join(str(root), "MESH/caso/base.su2")
    assert c.work == os.path.join(str(root), "SIMULATION", c.name) and c.sandbox.endswith(os.path.join("SANDBOX", c.name))
    p = Pipeline(c)
    k = p._cfg("primal", {"MESH_FILENAME": c.mesh, "SOLUTION_FILENAME": "../direct/restart_flow.dat"})
    assert k["MESH_FILENAME"] == "/srv/p/MESH/caso/base.su2" and k["SOLUTION_FILENAME"] == "../direct/restart_flow.dat"
    assert p.design_mesh("abc", "x").endswith(os.path.join("MESH", "caso", "base_abc.su2"))
