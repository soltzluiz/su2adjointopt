"""Converte um caso do formato antigo (case.yaml + base.cfg) para o atual (um arquivo por assunto).

    python tools/migrate_case.py cases/<caso>        # escreve design.yaml, solver.cfg, solver_<etapa>.cfg,
                                                     # constraints.yaml, optimizer.yaml; nao apaga nada
"""
import os
import shutil
import sys

import yaml


def fmt_list(v):
    return "[" + ", ".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in v) + "]"


def main(d):
    y = yaml.safe_load(open(os.path.join(d, "case.yaml")))
    ffd, dv, geo, opt = y["ffd"], y.get("dv", {}), y.get("geometry", {}), y.get("optimizer", {})
    chk = y.get("checks", {})

    corners = ffd.get("definition")
    rows = "\n".join("    " + ", ".join(f"{x:g}" for x in corners[i:i + 3]) + ("," if i < 21 else "")
                     for i in range(0, 24, 3)) if corners else ""
    design = f"""# Geometria e variaveis de projeto. Mudou algo aqui? rode 'clean' e 'setup' de novo.
name: {y.get('name', os.path.basename(d))}
mesh: {y['mesh']}
nproc: {y.get('nproc', 4)}                      # processos MPI por chamada do SU2 (SU2_NP no ambiente tem prioridade)

ffd:                          # caixa FFD (1 caixa, BEZIER). Convencao: i = corda, j = envergadura, k = espessura
  tag: {ffd.get('tag', 'BOX')}
  degree: {fmt_list(ffd.get('degree', [0, 0, 0]))}            # graus em i, j, k (pontos de controle = grau + 1)
  definition: [               # 8 vertices (x, y, z) na ordem do SU2: 4 de baixo (k=0) e 4 de cima (k=1)
{rows}
  ]

dv:
  directions: {[list(map(float, v)) for v in dv.get('directions', [[0, 0, 1]])]}   # direcoes de deslocamento dos pontos de controle
  fix: {dv.get('fix', 'auto')}                   # auto = camadas cuja face toca a superficie ficam fixas; ou {{i: [], j: [0], k: []}}
  scale: {dv.get('scale', 0.01)}                # x do otimizador = deslocamento / scale
  bound: {dv.get('bound', 1.0)}                 # |x| <= bound  (deslocamento maximo = bound * scale)
"""
    open(os.path.join(d, "design.yaml"), "w").write(design)

    shutil.copy(os.path.join(d, y["cfg"]), os.path.join(d, "solver.cfg"))
    for stage, keys in (y.get("overrides") or {}).items():
        if not keys:
            continue
        with open(os.path.join(d, f"solver_{stage}.cfg"), "w") as f:
            f.write(f"% Chaves que mudam so na etapa '{stage}' (o resto vem do solver.cfg)\n")
            for k, v in keys.items():
                f.write(f"{k}= {v}\n")

    st, xc = geo.get("stations", [0.1, 0.3, 0.5, 0.7, 0.9]), geo.get("xc", [0.05, 0.25, 0.5, 0.75])
    cons = f"""# Restricoes. Uma por item; 'enabled: false' desliga sem apagar.
# Estacoes (v) e posicoes (xc) sao fracoes PARAMETRICAS da caixa FFD (~ y/b e x/c numa caixa alinhada a asa).
constraints:
  - type: thickness           # espessura local >= min_frac * baseline
    stations: {fmt_list(st)}
    xc: {fmt_list(xc)}
    min_frac: {geo.get('t_frac', 0.95)}

  - type: le_radius           # raio do bordo de ataque >= min_frac * baseline
    stations: {fmt_list(st)}
    min_frac: {geo.get('r_frac', 0.90)}
    k_le: {geo.get('k_le', 2)}                    # vizinho do LE usado no circulo (1 em malha grossa)

  - type: volume              # volume interno >= min_frac * baseline
    min_frac: {geo.get('v_frac', 1.0)}
"""
    open(os.path.join(d, "constraints.yaml"), "w").write(cons)

    optimizer = f"""# Otimizador e criterios para aceitar um design.
method: SLSQP
maxiter: {opt.get('maxiter', 10)}
ftol: {opt.get('ftol', 1e-6)}
fail_penalty: {opt.get('fail_penalty', 1.0)}             # design que falha no SU2: J = J0 * (1 + fail_penalty) -> o SLSQP recua

acceptance:                   # rodada do SU2 aceita se...
  residual_margin: {chk.get('residual_margin', 1.5)}        # ...1a coluna rms <= CONV_RESIDUAL_MINVAL + margem (ou parou pelo criterio)
  residual_other_max: {chk.get('residual_other_max', -4)}       # ...demais colunas rms (turbulencia...) <= este valor

fixed_cl:
  dalpha: 0.05                # graus; diferenca central em alfa p/ derivada a C_L fixo de restricoes aerodinamicas
"""
    open(os.path.join(d, "optimizer.yaml"), "w").write(optimizer)
    print(f"{d}: design.yaml, solver.cfg, constraints.yaml, optimizer.yaml"
          f"{', solver_' + '/'.join(k for k, v in (y.get('overrides') or {}).items() if v) + '.cfg' if y.get('overrides') else ''}")


if __name__ == "__main__":
    main(sys.argv[1])
