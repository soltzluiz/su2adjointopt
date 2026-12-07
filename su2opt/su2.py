"""Interface com os executaveis do SU2: ler/escrever cfg, rodar, ler saidas e decidir se a rodada presta.

Nao sabe nada de otimizacao: so arquivos e processos. Quem monta as chaves de cada etapa e o pipeline.py.
"""
import csv
import os
import re
import subprocess


# --------------------------------------------------------------------------------------------------------------
# cfg
# --------------------------------------------------------------------------------------------------------------
def read_cfg(path):
    """cfg do SU2 -> dict {CHAVE: valor (str)}. Comentarios (%) sao descartados."""
    out = {}
    for line in open(path):
        line = line.split("%")[0].strip()
        m = re.match(r"([A-Z0-9_]+)\s*=\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def names(value):
    """Lista de marcadores de uma chave do cfg: '( WING, 0.0 )' -> ['WING'] (descarta numeros e NONE)."""
    toks = [t.strip() for t in value.strip("() ").split(",") if t.strip()]
    return [t for t in toks if not re.match(r"^[-+0-9.eE]+$", t) and t.upper() != "NONE"]


def write_cfg(base_cfg, overrides, path):
    """Copia base_cfg trocando as chaves de `overrides` (dict CHAVE -> str); chaves novas vao no fim.
    Trocar no lugar (e nao so acrescentar) importa: o SU2 aborta com chave duplicada."""
    left = dict(overrides)
    out = []
    with open(base_cfg) as f:
        for line in f:
            m = re.match(r"\s*([A-Z0-9_]+)\s*=", line)
            if m and m.group(1) in left:
                out.append(f"{m.group(1)}= {left.pop(m.group(1))}\n")
            else:
                out.append(line)
    out += [f"{k}= {v}\n" for k, v in left.items()]
    with open(path, "w") as f:
        f.writelines(out)


# --------------------------------------------------------------------------------------------------------------
# execucao
# --------------------------------------------------------------------------------------------------------------
class SolverFailure(RuntimeError):
    """Falha numerica/fisica de um design (SU2 rc!=0, nao convergiu, volume negativo).
    O otimizador trata como design rejeitado; qualquer outra excecao e bug e aborta."""


def run(exe, cfg, cwd, nproc=1, expect=()):
    """Roda `exe cfg` em `cwd` (mpirun se nproc>1); log em <cwd>/<exe>.log. Falha se rc!=0 ou faltar saida."""
    cmd = [exe, os.path.basename(cfg)]
    if nproc > 1:
        cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(nproc)] + cmd
    log = os.path.join(cwd, exe + ".log")
    with open(log, "w") as f:
        rc = subprocess.call(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    missing = [e for e in expect if not os.path.exists(os.path.join(cwd, e))]
    if rc != 0 or missing:
        raise SolverFailure(f"{exe} falhou (rc={rc}, faltando={missing}); ver {log}")


# --------------------------------------------------------------------------------------------------------------
# saidas
# --------------------------------------------------------------------------------------------------------------
def read_history(path, row=-1):
    """Linha `row` (padrao: ultima) de dados do history.csv como dict {coluna: float}."""
    with open(path) as f:
        rows = [r for r in csv.reader(f) if r]
    keys = [k.strip().strip('"') for k in rows[0]]
    return {k: float(v) for k, v in zip(keys, rows[1:][row])}


def read_grad(path):
    """Gradiente do SU2_DOT (of_grad.dat): uma linha por DV, ultima coluna numerica."""
    g = []
    with open(path) as f:
        for line in f:
            vals = [s for s in re.split(r"[,\s]+", line.strip()) if s]
            try:
                g.append(float(vals[-1]))
            except (ValueError, IndexError):
                continue  # cabecalho
    return g


# --------------------------------------------------------------------------------------------------------------
# a rodada presta?
# --------------------------------------------------------------------------------------------------------------
def check_converged(history, max_iter, minval, margin, other_max=-4.0):
    """Aceita a rodada se:
    - 1a coluna rms: o SU2 parou antes de ITER (atingiu CONV_RESIDUAL_MINVAL) ou rms <= minval + margin;
    - demais colunas rms (ex.: turbulencia): <= other_max e sem crescer >1 ordem acima do valor inicial.
      A excecao do 'crescer' (coluna ja abaixo de minval+margin) existe porque colunas que comecam ~0,
      como RhoV num plano de simetria, sobem sem significar divergencia."""
    h, h0 = read_history(history), read_history(history, 0)
    cols = [k for k in h if k.startswith("rms[")]
    it = int(h.get("Inner_Iter", h.get("ITER", 0)))
    if not (it < max_iter - 1 or h[cols[0]] <= minval + margin):
        raise SolverFailure(f"{history}: nao convergiu (iter {it}, {cols[0]} {h[cols[0]]:.2f} > {minval}+{margin})")
    for k in cols[1:]:
        if h[k] > other_max or (h[k] > h0[k] + 1 and h[k] > minval + margin):
            raise SolverFailure(f"{history}: {k} = {h[k]:.2f} (inicial {h0[k]:.2f}, limite {other_max})")
    return h


def check_deform(log):
    """SU2_DEF (com DEFORM_CONSOLE_OUTPUT=YES) imprime 'There are N elements with negative volume'."""
    bad = re.findall(r"There are (\d+) elements with negative volume", open(log).read())
    if bad and int(bad[-1]) > 0:
        raise SolverFailure(f"{log}: {bad[-1]} elementos com volume negativo apos a deformacao")
