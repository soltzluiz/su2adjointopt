"""python run.py <caso> smoke: confere no cluster (ou local) tudo o que o framework usa do SU2, num caso minimo.

Euler 2D, malha 16x16 com parede embaixo (WALL), 4 jobs em sequencia em SANDBOX/<caso>/smoke/:
    primal   SU2_CFD     restart nao compacto + PRIMITIVE no CSV de superficie (y+ no RANS)
    adjoint  SU2_CFD_AD  solucao do primal por caminho relativo (../primal/restart_flow) + flow.meta copiado
    dot      SU2_DOT_AD  DV_KIND=SURFACE_FILE -> surface_sens.csv (dJ/dX por no)
    deform   SU2_DEF     DV_KIND=SURFACE_FILE -> malha deformada + surface_deformed.csv com os nos onde mandamos
Cada job usa 2 processos (a malha e pequena demais para o ncpus do caso).
"""
import os
import shutil

import numpy as np

from . import su2
from .env_check import _mesh as _square_far

N = 16
COMMON = """SOLVER= EULER
MACH_NUMBER= 0.5
AOA= 1.0
FREESTREAM_PRESSURE= 101325.0
FREESTREAM_TEMPERATURE= 288.15
REF_DIMENSIONALIZATION= FREESTREAM_VEL_EQ_MACH
MARKER_EULER= ( WALL )
MARKER_FAR= ( FAR )
MARKER_MONITORING= ( WALL )
MARKER_PLOTTING= ( WALL )
OBJECTIVE_FUNCTION= DRAG
MESH_FILENAME= ../mesh.su2
MESH_FORMAT= SU2
CONV_NUM_METHOD_FLOW= JST
TIME_DISCRE_FLOW= EULER_IMPLICIT
CFL_NUMBER= 2.0
ITER= 30
RESTART_FILENAME= restart_flow
RESTART_ADJ_FILENAME= restart_adj
SURFACE_FILENAME= surface_flow
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY )
DEFORM_LINEAR_SOLVER= FGMRES
DEFORM_LINEAR_SOLVER_ITER= 500
DEFORM_CONSOLE_OUTPUT= YES
DV_MARKER= ( WALL )
"""


def _mesh(path):
    """Quadrado [0,1]^2 com N x N quads; aresta de baixo = WALL, resto = FAR."""
    _square_far(path, N)
    txt = open(path).read()
    head, bnd = txt.split("NMARK= 1\n")
    lines = bnd.splitlines()[2:]
    wall = [ln for ln in lines[:N]]               # as N primeiras arestas sao as de baixo (env_check._mesh)
    far = lines[N:]
    with open(path, "w", newline="\n") as f:
        f.write(head + f"NMARK= 2\nMARKER_TAG= WALL\nMARKER_ELEMS= {len(wall)}\n" + "\n".join(wall) +
                f"\nMARKER_TAG= FAR\nMARKER_ELEMS= {len(far)}\n" + "\n".join(far) + "\n")


def _cfg(d, name, extra):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    with open(p, "w", newline="\n") as f:
        f.write(COMMON + "".join(f"{k}= {v}\n" for k, v in extra.items()))
    return p


def run(case, runner):
    root = os.path.join(case.sandbox, "smoke")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    _mesh(os.path.join(root, "mesh.su2"))
    res = {}

    def step(name, exe, extra, expect, check):
        d = os.path.join(root, name)
        cfg = _cfg(d, name + ".cfg", extra)
        try:
            runner.run(exe, cfg, d, 2, expect, name, ncpus=2)
            msg = check(d)
            res[name] = ("ok", msg)
        except (su2.SolverFailure, OSError, ValueError, KeyError) as e:
            res[name] = ("FALHOU", str(e)[:300])
        print(f"  {name:8s} {exe:11s} {res[name][0]}  {res[name][1]}", flush=True)
        return res[name][0] == "ok"

    def chk_primal(d):
        head = open(os.path.join(d, "surface_flow.csv")).readline()
        if "Pressure" not in head:
            raise ValueError("surface_flow.csv sem campos PRIMITIVE (WRT_RESTART_COMPACT=NO nao funcionou)")
        return "restart nao compacto e PRIMITIVE no CSV de superficie"

    def chk_adj(d):
        return "solucao do primal lida por caminho relativo"

    def chk_dot(d):
        head = [h.strip().strip('"') for h in open(os.path.join(d, "surface_sens.csv")).readline().split(",")]
        for k in ("PointID", "Sensitivity_x", "Sensitivity_y"):
            if k not in head:
                raise ValueError(f"surface_sens.csv sem {k}")
        a = np.loadtxt(os.path.join(d, "surface_sens.csv"), delimiter=",", skiprows=1, ndmin=2)
        return f"surface_sens.csv com {len(a)} nos, |dJ/dX| max {np.abs(a[:, 3:5]).max():.3e}"

    def chk_def(d):
        a = np.loadtxt(os.path.join(d, "surface_deformed.csv"), delimiter=",", skiprows=1, ndmin=2)
        want = {int(r[0]): r[1:3] for r in np.loadtxt(os.path.join(d, "surface_positions.dat"), ndmin=2)}
        err = max(np.abs(a[i, 1:3] - want[int(a[i, 0])]).max() for i in range(len(a)) if int(a[i, 0]) in want)
        if err > 1e-10:
            raise ValueError(f"SU2_DEF nao pos os nos onde o arquivo mandou (erro {err:.2e})")
        return f"nos da parede na posicao pedida (erro {err:.1e})"

    ok = step("primal", "SU2_CFD", {"MATH_PROBLEM": "DIRECT", "OUTPUT_FILES": "( RESTART, SURFACE_CSV )",
                                    "VOLUME_OUTPUT": "( COORDINATES, SOLUTION, PRIMITIVE )",
                                    "WRT_RESTART_COMPACT": "NO"},
              ["restart_flow.dat", "surface_flow.csv"], chk_primal)
    if ok:
        d = os.path.join(root, "adjoint")
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(root, "primal", "flow.meta")):
            shutil.copyfile(os.path.join(root, "primal", "flow.meta"), os.path.join(d, "flow.meta"))
        ok = step("adjoint", "SU2_CFD_AD", {"MATH_PROBLEM": "DISCRETE_ADJOINT",
                                            "SOLUTION_FILENAME": "../primal/restart_flow",
                                            "OUTPUT_FILES": "( RESTART )"}, ["restart_adj_cd.dat"], chk_adj)
    if ok:
        step("dot", "SU2_DOT_AD", {"MATH_PROBLEM": "DISCRETE_ADJOINT", "SOLUTION_ADJ_FILENAME": "../adjoint/restart_adj",
                                   "DV_KIND": "SURFACE_FILE", "DV_PARAM": "( 1.0 )", "DV_VALUE": "0.0",
                                   "OUTPUT_FILES": "( SURFACE_CSV )", "SURFACE_SENS_FILENAME": "surface_sens"},
             ["surface_sens.csv"], chk_dot)
    # deformacao: parede sobe 0.01*sin(pi x) (todos os nos da parede no arquivo)
    d = os.path.join(root, "deform")
    os.makedirs(d, exist_ok=True)
    pts = np.loadtxt([ln for ln in open(os.path.join(root, "mesh.su2")).read().split("NPOIN=")[1]
                     .split("NMARK=")[0].splitlines()[1:] if ln.strip()])
    wall = sorted({int(t) for ln in open(os.path.join(root, "mesh.su2")).read().split("MARKER_TAG= WALL")[1]
                   .split("MARKER_TAG=")[0].splitlines()[2:] if ln.strip() for t in ln.split()[1:3]})
    xy = pts[wall, :2].copy()
    xy[:, 1] += 0.01 * np.sin(np.pi * xy[:, 0])
    np.savetxt(os.path.join(d, "surface_positions.dat"), np.c_[wall, xy], fmt=["%d", "%.15e", "%.15e"])
    step("deform", "SU2_DEF", {"DV_KIND": "SURFACE_FILE", "DV_PARAM": "( 1.0 )", "DV_VALUE": "0.0",
                               "DV_FILENAME": "surface_positions.dat", "MESH_OUT_FILENAME": "mesh_def.su2",
                               "OUTPUT_FILES": "( SURFACE_CSV )"}, ["mesh_def.su2", "surface_deformed.csv"], chk_def)
    bad = [k for k, v in res.items() if v[0] != "ok"]
    print("smoke ok: o SU2 do cluster tem tudo o que o framework usa" if not bad and len(res) == 4 else
          f"smoke com problemas em {bad or 'etapas nao rodadas'} (ver {root})")
    return not bad and len(res) == 4
