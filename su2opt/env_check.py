"""Diagnostico da instalacao (python run.py env): SU2, MPI e Python, sem precisar de um caso.

Roda um Euler 2D minimo (malha 8x8 gerada aqui, 3 iteracoes) com 1 e 2 processos: pega executavel ausente,
SU2 compilado sem MPI e falhas do MPI da maquina antes de gastar horas num caso real.
"""
import importlib
import os
import shutil
import tempfile

from . import su2

EXES = ("SU2_DEF", "SU2_CFD", "SU2_CFD_AD", "SU2_DOT_AD")
PY = ("numpy", "scipy", "yaml", "matplotlib", "pytest")

CFG = """SOLVER= EULER
MATH_PROBLEM= DIRECT
MACH_NUMBER= 0.2
AOA= 0.0
FREESTREAM_PRESSURE= 101325.0
FREESTREAM_TEMPERATURE= 288.15
MARKER_FAR= ( FAR )
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
CONV_NUM_METHOD_FLOW= JST
TIME_DISCRE_FLOW= EULER_IMPLICIT
CFL_NUMBER= 1.0
ITER= 3
OUTPUT_FILES= ( RESTART )
RESTART_FILENAME= restart_flow
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY )
"""


def _mesh(path, n=8):
    """Quadrado [0,1]^2 com n x n quads, um marcador FAR no contorno."""
    idx = lambda i, j: j * (n + 1) + i
    pts = [f"{i / n:.6f} {j / n:.6f} {idx(i, j)}" for j in range(n + 1) for i in range(n + 1)]
    els = [f"9 {idx(i, j)} {idx(i + 1, j)} {idx(i + 1, j + 1)} {idx(i, j + 1)} {j * n + i}"
           for j in range(n) for i in range(n)]
    bnd = ([(idx(i, 0), idx(i + 1, 0)) for i in range(n)] + [(idx(n, j), idx(n, j + 1)) for j in range(n)] +
           [(idx(i + 1, n), idx(i, n)) for i in range(n)] + [(idx(0, j + 1), idx(0, j)) for j in range(n)])
    with open(path, "w") as f:
        f.write(f"NDIME= 2\nNELEM= {len(els)}\n" + "\n".join(els) + f"\nNPOIN= {len(pts)}\n" + "\n".join(pts) +
                f"\nNMARK= 1\nMARKER_TAG= FAR\nMARKER_ELEMS= {len(bnd)}\n" +
                "\n".join(f"3 {a} {b}" for a, b in bnd) + "\n")


def _hint(log):
    txt = open(log).read() if os.path.exists(log) else ""
    if "MPI_Win_create" in txt or "osc" in txt.lower() and "component" in txt.lower():
        return ("falha de MPI_Win_create (Open MPI 4.x em container/VM): tente export OMPI_MCA_osc=pt2pt "
                "(nao existe no Open MPI 5)")
    if "Error" in txt:
        line = [ln for ln in txt.splitlines() if "Error" in ln][0]
        return line.strip()[:200]
    return f"ver {log}"


def check():
    ok = True
    print(f"SU2_RUN={os.environ.get('SU2_RUN', '(nao definido: usa o PATH)')}")
    for e in EXES:
        try:
            print(f"  {e:11s} {su2.executable(e)}")
        except SystemExit as err:
            print(f"  {e:11s} FALTA - {err}")
            ok = False
    flavor = su2.mpi_flavor()
    custom = os.environ.get("SU2_MPIRUN")
    print(f"MPI: {'SU2_MPIRUN=' + custom if custom else (flavor or 'mpirun nao encontrado')}"
          + (f"  OMPI_MCA_osc={os.environ['OMPI_MCA_osc']}" if "OMPI_MCA_osc" in os.environ else ""))
    for m in PY:
        try:
            v = getattr(importlib.import_module(m), "__version__", "?")
            print(f"  python {m:10s} {v}")
        except ImportError:
            print(f"  python {m:10s} FALTA (pip install {'pyyaml' if m == 'yaml' else m})")
            ok = ok and m in ("matplotlib", "pytest")      # opcionais: so o 'cp' e os testes usam
    if not ok:
        print("instalacao incompleta")
        return False

    d = tempfile.mkdtemp(prefix="su2opt_env_")
    try:
        _mesh(os.path.join(d, "mesh.su2"))
        with open(os.path.join(d, "t.cfg"), "w") as f:
            f.write(CFG)
        for n in ((1, 2) if flavor or custom else (1,)):
            try:
                su2.run("SU2_CFD", os.path.join(d, "t.cfg"), d, n, ["restart_flow.dat"])
                print(f"  SU2_CFD com {n} processo(s): ok")
            except su2.SolverFailure:
                print(f"  SU2_CFD com {n} processo(s): FALHOU - {_hint(os.path.join(d, 'SU2_CFD.log'))}")
                ok = False
                break
            os.remove(os.path.join(d, "restart_flow.dat"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok" if ok else "ha problemas (acima)")
    return ok
