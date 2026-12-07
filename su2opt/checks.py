"""Verificacoes que o usuario roda ANTES de otimizar um caso novo.

    check   pre-voo: deteccao automatica, convencao dos eixos da caixa, restricoes montam, SU2_DEF x ffd.py
    grad    adjunto x diferencas finitas (frente, tras e central) nos DVs de maior gradiente
"""
import os

import numpy as np

from . import ffd, su2
from .config import OBJECTIVES
from .constraints import ConstraintSet
from .pipeline import FORCED


def junctions(m, dvs, deform, max_cp_disp):
    """Nos da superficie deformavel que tambem pertencem a OUTRO marcador (parede vizinha, simetria): se o FFD
    pode move-los, a pele ganha um degrau/dobra na juncao (a vizinha nao deforma). Devolve
    [(marcador, n de nos compartilhados, deslocamento maximo possivel)] so para os que se movem."""
    loc = -np.ones(len(m["xyz"]), int)
    loc[m["ffd_nodes"]] = np.arange(len(m["ffd_nodes"]))
    mine = set(np.unique(np.concatenate([np.ravel(m["markers"][k]) for k in deform])).tolist())
    B = np.abs(ffd.b_matrix(m, dvs)) * np.array([np.linalg.norm(d[3]) for d in dvs])
    out = []
    for k, els in m["markers"].items():
        if k in deform:
            continue
        shared = np.array(sorted(mine & set(np.unique(np.ravel(els)).tolist())), int)
        if len(shared) == 0:
            continue
        disp = B[loc[shared]].sum(1).max() * max_cp_disp
        if disp > 1e-12:
            out.append((k, len(shared), disp))
    return out


def preflight(case, pipe):
    c, m = case, pipe.mesh
    obj = (" + ".join(f"{w:g}*{t}/|{t}0|" for t, w in zip(c.obj_terms, c.obj_weights)) if c.obj_normalized
           else f"{c.objective} (coluna {c.obj_col})")
    print(f"caso {c.name}: SOLVER={c.solver}  objetivo={obj} (adjunto *{c.adj_suffix})"
          f"  C_L fixo={c.fixed_cl}")
    print(f"paredes={c.markers}  simetria={c.sym_markers}  monitorados={c.monitoring}  caixa={pipe.tag} "
          f"grau={m['ffd_degree']}")
    print(f"camadas fixas={pipe.fix}  DVs={pipe.ndv}  direcoes={c.dv_directions}  scale={c.dv_scale} bound={c.dv_bound}")
    print(f"etapas com solver_<etapa>.cfg: {[s for s, v in c.stage_cfg.items() if v] or 'nenhuma'}")

    # convencao i=corda, j=envergadura, k=espessura: extensao da superficie ao longo das arestas da caixa
    C, X = m["ffd_corners"], m["xyz"][m["ffd_nodes"]]
    ext = [np.ptp(X @ (e / np.linalg.norm(e))) for e in (C[1] - C[0], C[3] - C[0], C[4] - C[0])]
    print(f"extensao da superficie ao longo de i/j/k: {np.round(ext, 4)}")
    wing = {"thickness", "le_radius"} & {y["type"] for y in c.constraints}
    if wing:   # cortes em v = cte e espessura em w: so fazem sentido com a convencao de asa
        if not ext[2] < min(ext[0], ext[1]):
            raise SystemExit(f"{sorted(wing)} exige k (espessura) como a menor extensao (i=corda, j=envergadura)")
        if ext[1] < ext[0]:
            print("  aviso: extensao em j (envergadura) menor que em i (corda) - conferir a ordem dos vertices")

    # toda a superficie deformavel tem que estar na caixa: o SU2_DEF ignora sem erro os nos que nao consegue mapear
    # (caixa torcida, nao-paralelepipedo: README, achado 42) e eles ficam parados enquanto os vizinhos andam
    wall = np.unique(np.concatenate([np.ravel(m["markers"][k]) for k in c.markers]))
    out = np.setdiff1d(wall, m["ffd_nodes"])
    if len(out):
        raise SystemExit(f"{len(out)} de {len(wall)} nos de {c.markers} fora da caixa FFD (ou nao mapeados pelo SU2_DEF; "
                         f"ver 'Inside FFD, Mapped' em {os.path.dirname(c.mesh_ffd)}/SU2_DEF.log). Aumente a caixa ou, "
                         f"se ela nao e um paralelepipedo, feche-a (vertices 5-8 = 1-4 + a mesma aresta k)")
    cp = c.dv_scale * c.dv_bound
    print(f"deslocamento maximo de um ponto de controle: {cp:.4g} (unidade da malha; scale {c.dv_scale:.4g} x bound "
          f"{c.dv_bound:.4g})")
    for k, n, disp in junctions(m, pipe.dvs, c.markers, cp):
        print(f"  aviso: {n} nos da juncao com {k} podem andar ate {disp:.3g}: {k} nao deforma -> degrau/dobra na pele. "
              f"Ponha essa juncao numa face da caixa (camada fixa) ou fixe camadas em design.yaml/dv/fix")
    for k, v in FORCED.items():
        if c.cfg.get(k, v).split()[0] != v:
            print(f"  aviso: {k}={c.cfg[k]} no solver.cfg sera sobrescrito por {v} (ver pipeline.FORCED)")
    wrt = c.cfg.get("OUTPUT_WRT_FREQ", "1").strip("() ").split(",")[0]
    if int(float(wrt)) < 1000:
        print("  aviso: OUTPUT_WRT_FREQ baixo grava arquivos a cada poucas iteracoes (lento)")

    cons = ConstraintSet(c, pipe)   # tambem verifica nos da parede dentro da caixa e cortes nas estacoes
    print(f"restricoes: {len(cons.names)} ({len(cons.geo.names) if cons.geo else 0} geometricas"
          f"{', aerodinamicas: ' + str(cons.functionals) if cons.functionals else ''})")
    if cons.geo:
        for it in cons.geo.items:
            if hasattr(it, "report"):
                print("  " + it.report())
        rel = [it._q0 for it in cons.geo.items if not getattr(it, "absolute", False)]
        if rel:
            q0 = np.concatenate(rel)
            print(f"  q0 geometrico (relativas) min/max = {q0.min():.4g}/{q0.max():.4g}")
        if len(cons.geo.names) > 1000:
            print(f"  aviso: {len(cons.geo.names)} restricoes geometricas; o SLSQP fica lento (aumente a folga minima "
                  "ou amostre a ferragem mais esparsa longe da pele)")

    rng = np.random.default_rng(0)
    dv = 0.1 * c.dv_scale * rng.uniform(-1, 1, pipe.ndv)
    d = os.path.join(c.work, "check_ffd")
    pipe.step2_deform(d, dv)
    dX = ffd.read_su2(os.path.join(d, "mesh_def.su2"))["xyz"][m["ffd_nodes"]] - X
    err = np.abs(dX - ffd.displacement(m, pipe.dvs, dv)).max()
    print(f"SU2_DEF x ffd.py: erro max {err:.2e} (deslocamento max {np.abs(dX).max():.2e})")
    if err > 1e-8 * max(1.0, np.abs(X).max()):
        raise SystemExit("FFD Python diverge do SU2_DEF")
    print("pre-voo ok. Proximo: 'grad' (adjunto x diferencas finitas) antes de otimizar.")


def grad_check(case, pipe, n=2, h=1e-3, functional=None):
    """Compara o gradiente adjunto com diferencas finitas do primal (a C_L fixo, se o caso for a C_L fixo).
    functional=None testa o objetivo; um nome (ex.: BUFFET) testa o adjunto da restricao aerodinamica.
    Frente e tras separados: se diferem, a funcao tem degrau/joelho em dv=0 (README, achado 15) e a central engana."""
    fun = [functional] if functional else []
    base = pipe.evaluate(np.zeros(pipe.ndv), fun)
    col = OBJECTIVES[functional][1] if functional else case.obj_col or case.objective
    value = (lambda hh: hh[col]) if functional else pipe.objective_value
    F0 = base["functionals"][functional]["value"] if functional else base["J"]
    g = np.array(base["functionals"][functional]["grad"] if functional else base["grad"])
    print(f"{col}: F0={F0:.6g}  |grad|max={np.abs(g).max():.3e}")
    if functional and "dF_dCL" in base["functionals"][functional]:
        f = base["functionals"][functional]
        print(f"  C_L fixo: dF/dCL={f['dF_dCL']:.4e}  dF/da={f['dF_dalpha']:.4e}/grau  dCL/da={f['dCL_dalpha']:.4e}/grau"
              f"  Sens_AoA/(dF/da) do adjunto combinado={f.get('sens_aoa_ratio', float('nan')):.2e} (ideal 0)")
    for k in np.argsort(-np.abs(g))[:n]:
        F = []
        for s in (+1, -1):
            dv = np.zeros(pipe.ndv)
            dv[k] = s * h
            d = os.path.join(case.work, "fd", f"dv{k}_h{h:g}_{'p' if s > 0 else 'm'}")
            hist = os.path.join(d, "direct", case.history)
            if os.path.exists(hist):   # reaproveita a rodada de um teste anterior
                hh = su2.read_history(hist)
            else:
                pipe.step2_deform(os.path.join(d, "deform"), dv)
                hh = pipe.step3_primal(os.path.join(d, "direct"), os.path.join(d, "deform", "mesh_def.su2"))
            F.append(value(hh))
        fw, bw, fd = (F[0] - F0) / h, (F0 - F[1]) / h, (F[0] - F[1]) / (2 * h)
        err = lambda ref: abs(g[k] - ref) / abs(ref) if ref else float("inf")
        print(f"DV {k} {pipe.dvs[k][:3]} dir {pipe.dvs[k][3]}: adj={g[k]:+.5e}  central={fd:+.5e} ({err(fd):.2%})"
              f"  frente={fw:+.5e} ({err(fw):.2%})  tras={bw:+.5e} ({err(bw):.2%})", flush=True)
        if abs(fw - bw) > 0.2 * max(abs(fw), abs(bw)):
            print(f"  aviso: frente e tras diferem {abs(fw - bw) / max(abs(fw), abs(bw)):.0%}: funcao nao suave em "
                  f"dv=0 (degrau no solver) ou h grande; compare o adjunto com o lado suave / repita com h menor")
