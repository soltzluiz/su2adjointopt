"""Leitura da malha .su2 e FFD em Python (o mesmo que o SU2_DEF aplica, so na superficie).

O SU2_DEF (FFD_SETTING) grava em FFD_SURFACE_POINTS as coordenadas parametricas (u,v,w) de cada no da
superficie dentro da caixa. Com Bernstein (BEZIER) o deslocamento da superficie e LINEAR nos DVs:
    dX_surf = sum_d B[:, d] * dv_d * dir_d,   B[p, d] = b_i^I(u_p) b_j^J(v_p) b_k^K(w_p)
E isso que permite calcular restricoes geometricas sem chamar o SU2 (constraints/geometric.py).
Suporta 1 caixa, 1 nivel, BEZIER; o resto gera erro explicito em vez de resultado errado.
Convencao da caixa: i = corda, j = envergadura, k = espessura (o 'check' verifica).
"""
from math import comb

import numpy as np


def read_su2(path):
    """Pontos, elementos de marcador (tri/quad) e bloco FFD. Retorna dict."""
    with open(path) as f:
        lines = f.readlines()
    out = {"markers": {}}
    n = 0
    while n < len(lines):
        s = lines[n].strip()
        if s.startswith("NDIME="):
            ndim = int(s.split("=")[1])
            if ndim != 3:
                raise ValueError("so malhas 3D sao suportadas")
        elif s.startswith("NPOIN="):
            npoin = int(s.split("=")[1].split()[0])
            a = np.loadtxt(lines[n + 1:n + 1 + npoin])
            if a.shape[1] > ndim:  # coluna de indice presente
                xyz = np.empty((npoin, ndim))
                xyz[a[:, ndim].astype(int)] = a[:, :ndim]
            else:
                xyz = a[:, :ndim]
            out["xyz"] = xyz
            n += npoin
        elif s.startswith("MARKER_TAG="):
            tag = s.split("=")[1].strip()
            ne = int(lines[n + 1].split("=")[1])
            els = []
            for l in lines[n + 2:n + 2 + ne]:   # tipo VTK define o n. de nos (pode haver indice no fim)
                t = list(map(int, l.split()))
                els.append(t[1:1 + {3: 2, 5: 3, 9: 4}[t[0]]])
            out["markers"][tag] = els
            n += 1 + ne
        elif s.startswith("FFD_NBOX="):
            if int(s.split("=")[1]) != 1:
                raise ValueError("ffd.py suporta 1 caixa FFD")
        elif s.startswith("FFD_NLEVEL="):
            if int(s.split("=")[1]) != 1:
                raise ValueError("ffd.py suporta 1 nivel FFD")
        elif s.startswith("FFD_TAG="):
            out["ffd_tag"] = s.split("=")[1].strip()
        elif s.startswith("FFD_DEGREE_I="):
            out["ffd_degree"] = [int(lines[n + d].split("=")[1]) for d in range(3)]
        elif s.startswith("FFD_BLENDING="):
            if s.split("=")[1].strip() != "BEZIER":
                raise ValueError(f"{s}: ffd.py suporta so BEZIER")
        elif s.startswith("FFD_CORNER_POINTS="):
            out["ffd_corners"] = np.loadtxt(lines[n + 1:n + 9])
            n += 8
        elif s.startswith("FFD_CONTROL_POINTS="):
            nc = int(s.split("=")[1])
            if nc == 0:          # bloco FFD incompleto (ex.: so vertices): ignorado
                n += 1
                continue
            a = np.loadtxt(lines[n + 1:n + 1 + nc], ndmin=2)
            I, J, K = out["ffd_degree"]
            P = np.empty((I + 1, J + 1, K + 1, 3))
            P[a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int)] = a[:, 3:6]
            out["ffd_cp"] = P
            n += nc
        elif s.startswith("FFD_SURFACE_POINTS="):
            ns = int(s.split("=")[1])
            pts = {}
            for l in lines[n + 1:n + 1 + ns]:
                t = l.split()
                pts[int(t[1])] = (float(t[2]), float(t[3]), float(t[4]))  # dedup por no
            out["ffd_nodes"] = np.array(sorted(pts))
            out["ffd_uvw"] = np.array([pts[i] for i in out["ffd_nodes"]])
            n += ns
        n += 1
    return out


def strip_ffd(src, dst):
    """Copia a malha sem bloco FFD (a etapa 1 cria a caixa do design.yaml sem conflito com uma antiga)."""
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            if line.startswith("FFD_NBOX"):
                break
            g.write(line)


def bernstein(deg, t):
    """Matriz (len(t), deg+1) com b_i^deg(t)."""
    t = np.asarray(t)[:, None]
    i = np.arange(deg + 1)[None, :]
    c = np.array([comb(deg, k) for k in range(deg + 1)])[None, :]
    return c * t**i * (1 - t)**(deg - i)


def auto_fixed_layers(mesh, tol=1e-6):
    """Camadas da caixa cuja face toca a superficie (u, v ou w = 0 ou 1): mover essa camada
    desloca nos na fronteira da caixa (ex.: raiz no plano de simetria) -> fixas por padrao."""
    deg = mesh["ffd_degree"]
    fix = {"i": [], "j": [], "k": []}
    for a, key in enumerate("ijk"):
        c = mesh["ffd_uvw"][:, a]
        if np.any(c < tol):
            fix[key].append(0)
        if np.any(c > 1 - tol):
            fix[key].append(deg[a])
    return fix


def dv_list(degree, directions, fix):
    """DVs: (i, j, k, direcao) para todo ponto de controle fora das camadas fixas, em cada direcao."""
    I, J, K = degree
    return [(i, j, k, tuple(d)) for d in directions
            for j in range(J + 1) for i in range(I + 1) for k in range(K + 1)
            if i not in fix["i"] and j not in fix["j"] and k not in fix["k"]]


def b_matrix(mesh, dvs):
    """B (n_nos_superficie, n_dv): peso de Bernstein do ponto de controle de cada DV."""
    I, J, K = mesh["ffd_degree"]
    u, v, w = mesh["ffd_uvw"].T
    Bu, Bv, Bw = bernstein(I, u), bernstein(J, v), bernstein(K, w)
    return np.stack([Bu[:, d[0]] * Bv[:, d[1]] * Bw[:, d[2]] for d in dvs], axis=1)


def displacement(mesh, dvs, dv):
    """Deslocamento 3D dos nos FFD da superficie para o vetor dv."""
    D = np.array([d[3] for d in dvs])
    return b_matrix(mesh, dvs) @ (np.asarray(dv)[:, None] * D)
