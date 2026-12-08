"""SLSQP sobre o pipeline: escalonamento, objetivo normalizado, restricoes do constraints.yaml.

    x = dv / scale         (design.yaml/dv/scale; |x| <= bound)
    f(x) = J(dv) / |J0|    (J = OBJECTIVE_FUNCTION do solver.cfg, J0 no baseline)
    g(x) >= 0              (constraints.yaml; geometricas em Python, aerodinamicas por adjunto)
Cada avaliacao vai pelo cache do pipeline: retomar uma otimizacao refaz o caminho sem rodar o SU2.
"""
import glob
import json
import os
import shutil

import numpy as np
from scipy.optimize import minimize

from .constraints import ConstraintSet


def optimize(case, pipe, maxiter=None):
    c, n = case, pipe.ndv
    cons = ConstraintSet(case, pipe)
    fun = cons.functionals
    ev = lambda x: pipe.evaluate(x * c.dv_scale, fun)
    r0 = pipe.evaluate(np.zeros(n), fun)
    cons.set_baseline(r0)
    J0 = abs(r0["J"])
    print(f"{n} DVs, {len(cons.names)} restricoes, funcionais extras por design: {fun or 'nenhum'}", flush=True)

    def jac(x):
        e = ev(x)
        if e["grad"] is None:   # o SLSQP so pede gradiente em ponto aceito; ponto penalizado nunca e aceito
            raise RuntimeError(f"gradiente pedido em design rejeitado: {e['failed']}")
        return np.array(e["grad"]) * c.dv_scale / J0

    gc = lambda x: cons.evaluate(x * c.dv_scale, ev(x))[0]
    gj = lambda x: cons.evaluate(x * c.dv_scale, ev(x))[1] * c.dv_scale
    r = minimize(lambda x: ev(x)["J"] / J0, np.zeros(n), jac=jac, method="SLSQP",
                 bounds=[(-c.dv_bound, c.dv_bound)] * n,
                 constraints=[{"type": "ineq", "fun": gc, "jac": gj}] if cons.names else [],
                 options={"maxiter": maxiter or c.maxiter, "ftol": c.ftol, "disp": True})
    np.savetxt(os.path.join(c.work, "x_opt.dat"), r.x * c.dv_scale)
    os.makedirs(c.posproc, exist_ok=True)       # resumo tambem na pasta de pos-processamento (POSPROC no modo fila)
    np.savetxt(os.path.join(c.posproc, "x_opt.dat"), r.x * c.dv_scale)
    hist = os.path.join(c.work, "opt_hist.csv")
    if os.path.exists(hist):
        shutil.copyfile(hist, os.path.join(c.posproc, "opt_hist.csv"))
    print(r.message)
    summary(case, pipe, cons, r.x * c.dv_scale)


def summary(case, pipe, cons, dv):
    """Design final x baseline, restricoes ativas, designs rejeitados."""
    fun = cons.functionals
    r0, r = pipe.evaluate(np.zeros(len(dv)), fun), pipe.evaluate(dv, fun)
    print(f"{case.obj_col or case.objective}: {r0['J']:.7f} -> {r['J']:.7f} ({r['J'] / r0['J'] - 1:+.2%})   design {pipe.design_dir(dv)[0]}")
    for t, v in r.get("terms", {}).items():
        print(f"  termo {t}: {r0['terms'][t]:.6e} -> {v:.6e} ({v / r0['terms'][t] - 1:+.2%})")
    for f in fun:
        print(f"{f}: {r0['functionals'][f]['value']:.4e} -> {r['functionals'][f]['value']:.4e}")
    g = cons.evaluate(dv, r)[0]
    for nm, v in zip(cons.names, g):
        if v < 1e-3:
            print(f"  ativa: {nm}  g={v:.2e}")
    nf = sum(1 for p in glob.glob(os.path.join(case.work, "dsn_*", "result.json")) if "failed" in json.load(open(p)))
    print(f"designs rejeitados (falha do SU2) em {case.work}: {nf}")
