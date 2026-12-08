"""su2opt - otimizacao de forma FFD + adjunto discreto do SU2, uma chamada de executavel por etapa.

    python run.py env                             diagnostico da instalacao (SU2, MPI, Python), sem caso

    python run.py <caso> setup                    1. cria a caixa FFD na malha (SU2_DEF FFD_SETTING), uma vez
    python run.py <caso> check                    pre-voo: deteccao, eixos da caixa, restricoes, SU2_DEF x ffd.py
    python run.py <caso> eval                     etapas 2-5 no baseline (+ funcionais das restricoes)
    python run.py <caso> grad [n] [h] [FUNCIONAL] adjunto x diferencas finitas (objetivo ou ex.: BUFFET)
    python run.py <caso> opt [maxiter]            SLSQP (retoma pelo cache)
    python run.py <caso> cp [design ...]          Cp em secoes: baseline x designs (padrao: melhor design)
    python run.py <caso> yplus [design]           y+ por parede (padrao: baseline); exige PRIMITIVE no VOLUME_OUTPUT
    python run.py <caso> smoke                    4 jobs minimos: confere no cluster o que o framework usa do SU2
    python run.py <caso> jobs                     estado dos jobs (modo fila): submetido/rodando/concluido/falhou
    python run.py <caso> clean                    apaga work/ (necessario apos mudar solver*.cfg ou design.yaml)

<caso> = pasta com design.yaml, solver.cfg, constraints.yaml, optimizer.yaml (ver README).
"""
import json
import glob
import os
import shutil
import sys

import numpy as np

from su2opt import cluster, smoke, checks, env_check, optimizer, post
from su2opt.config import Case
from su2opt.constraints import ConstraintSet
from su2opt.pipeline import Pipeline


def best_design(case):
    ok = []
    for p in glob.glob(os.path.join(case.work, "dsn_*", "result.json")):
        r = json.load(open(p))
        if "failed" not in r:
            ok.append((r["J"], os.path.basename(os.path.dirname(p))[4:]))
    return min(ok)[1]


def main(argv):
    if argv[:1] == ["env"]:
        sys.exit(0 if env_check.check() else 1)
    if len(argv) < 2:
        sys.exit(__doc__)
    case = Case(argv[0])
    pipe = Pipeline(case)
    cmd, args = argv[1], argv[2:]
    if cmd == "setup":
        pipe.step1_ffd_box()
    elif cmd == "check":
        checks.preflight(case, pipe)
    elif cmd == "eval":
        fun = ConstraintSet(case, pipe).functionals
        r = pipe.evaluate(np.zeros(pipe.ndv), fun)
        r = {k: v for k, v in r.items() if k != "grad"}
        r["functionals"] = {f: {k: v for k, v in d.items() if k != "grad"} for f, d in r.get("functionals", {}).items()}
        print(json.dumps(r, indent=1))
    elif cmd == "grad":
        checks.grad_check(case, pipe, int(args[0]) if args else 2, float(args[1]) if len(args) > 1 else 1e-3,
                          args[2].upper() if len(args) > 2 else None)
    elif cmd == "opt":
        optimizer.optimize(case, pipe, int(args[0]) if args else None)
    elif cmd == "cp":
        zero = pipe.design_dir(np.zeros(pipe.ndv))[0]
        post.cp_compare(case, [zero] + (args or [best_design(case)]))
    elif cmd == "yplus":
        post.yplus(case, pipe, args[0] if args else pipe.design_dir(np.zeros(pipe.ndv))[0])
    elif cmd == "smoke":
        sys.exit(0 if smoke.run(case, pipe.runner) else 1)
    elif cmd == "jobs":
        rows = cluster.job_table(case.work) + (cluster.job_table(case.sandbox) if case.sandbox != case.work else [])
        for d, st, job, age, why in rows:
            print(f"{st:10s} {age:7.1f} h  {job}  {why}")
        print(f"{len(rows)} jobs; " + ", ".join(f"{s}={sum(r[1] == s for r in rows)}"
                                                for s in ("submitted", "running", "done", "failed")))
    elif cmd == "clean":
        shutil.rmtree(case.work, ignore_errors=True)
        if case.morph_dir:
            print(f"apagado {case.work}; as malhas deformadas em {case.morph_dir} foram mantidas")
    else:
        sys.exit(f"comando desconhecido: {cmd}\n{__doc__}")


if __name__ == "__main__":
    main(sys.argv[1:])
