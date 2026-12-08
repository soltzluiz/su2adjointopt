"""Leitura da malha .su2 e FFD em Python (o mesmo que o SU2_DEF aplica, so na superficie).

O SU2_DEF (FFD_SETTING) grava em FFD_SURFACE_POINTS as coordenadas parametricas (u,v,w) de cada no da
superficie dentro da caixa. Com Bernstein (BEZIER) o deslocamento da superficie e LINEAR nos DVs:
    dX_surf = sum_d B[:, d] * dv_d * dir_d,   B[p, d] = b_i^I(u_p) b_j^J(v_p) b_k^K(w_p)
E isso que permite calcular restricoes geometricas sem chamar o SU2 (constraints/geometric.py).
Suporta 1 caixa, 1 nivel, BEZIER; o resto gera erro explicito em vez de resultado errado.
Convencao da caixa: i = corda, j = envergadura, k = espessura (o 'check' verifica).
"""
import hashlib
import itertools
import os
from math import comb

import numpy as np


def flat(els):
    """Nos de uma lista de elementos (tri e quad misturados: np.ravel falha no numpy 2) -> array int."""
    return np.fromiter(itertools.chain.from_iterable(els), dtype=np.int64)


def _chunks(f, n, size=500_000):
    """Le n linhas de f em blocos (nao guarda o arquivo inteiro na memoria)."""
    while n > 0:
        k = min(n, size)
        yield list(itertools.islice(f, k))
        n -= k


def _parse_su2(path, with_ffd=True):
    """Leitura em fluxo: pontos (array), elementos de marcador, bloco FFD. O bloco NELEM (volume) e pulado sem ser
    guardado: uma malha de 6M de nos nao vira GB de strings (readlines) so para ler a superficie."""
    out = {"markers": {}}
    ndim = 3
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("NDIME="):
                ndim = int(s.split("=")[1])
                if ndim != 3:
                    raise ValueError("so malhas 3D sao suportadas")
            elif s.startswith("NELEM="):
                for _ in itertools.islice(f, int(s.split("=")[1].split()[0])):
                    pass
            elif s.startswith("NPOIN="):
                npoin = int(s.split("=")[1].split()[0])
                xyz = np.empty((npoin, ndim))
                row = 0
                for ch in _chunks(f, npoin):
                    a = np.loadtxt(ch, ndmin=2)
                    if a.shape[1] > ndim:  # coluna de indice presente
                        xyz[a[:, ndim].astype(int)] = a[:, :ndim]
                    else:
                        xyz[row:row + len(a)] = a[:, :ndim]
                    row += len(a)
                out["xyz"] = xyz
            elif s.startswith("MARKER_TAG="):
                tag = s.split("=")[1].strip()
                ne = int(next(f).split("=")[1])
                els = []
                for l in itertools.islice(f, ne):   # tipo VTK define o n. de nos (pode haver indice no fim)
                    t = l.split()
                    els.append([int(x) for x in t[1:1 + {"3": 2, "5": 3, "9": 4}[t[0]]]])
                out["markers"][tag] = els
            elif s.startswith("FFD_") and not with_ffd:
                continue    # param: python ignora um bloco FFD antigo na malha (as linhas seguintes nao casam nada)
            elif s.startswith("FFD_NBOX="):
                if int(s.split("=")[1]) != 1:
                    raise ValueError("ffd.py suporta 1 caixa FFD (varias caixas: param: python)")
            elif s.startswith("FFD_NLEVEL="):
                if int(s.split("=")[1]) != 1:
                    raise ValueError("ffd.py suporta 1 nivel FFD")
            elif s.startswith("FFD_TAG="):
                out["ffd_tag"] = s.split("=")[1].strip()
            elif s.startswith("FFD_DEGREE_I="):
                out["ffd_degree"] = [int(s.split("=")[1])] + [int(next(f).split("=")[1]) for _ in range(2)]
            elif s.startswith("FFD_BLENDING="):
                if s.split("=")[1].strip() != "BEZIER":
                    raise ValueError(f"{s}: ffd.py suporta so BEZIER")
            elif s.startswith("FFD_CORNER_POINTS="):
                out["ffd_corners"] = np.loadtxt(list(itertools.islice(f, 8)))
            elif s.startswith("FFD_CONTROL_POINTS="):
                nc = int(s.split("=")[1])
                if nc == 0:          # bloco FFD incompleto (ex.: so vertices): ignorado
                    continue
                a = np.loadtxt(list(itertools.islice(f, nc)), ndmin=2)
                I, J, K = out["ffd_degree"]
                P = np.empty((I + 1, J + 1, K + 1, 3))
                P[a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int)] = a[:, 3:6]
                out["ffd_cp"] = P
            elif s.startswith("FFD_SURFACE_POINTS="):
                pts = {}
                for l in itertools.islice(f, int(s.split("=")[1])):
                    t = l.split()
                    pts[int(t[1])] = (float(t[2]), float(t[3]), float(t[4]))  # dedup por no
                out["ffd_nodes"] = np.array(sorted(pts), int)
                out["ffd_uvw"] = np.array([pts[i] for i in out["ffd_nodes"]]).reshape(-1, 3)
    return out


CACHE_VERSION = 1


def _cache_key(path, with_ffd=True):
    st = os.stat(path)
    return f"v{CACHE_VERSION}|{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{int(with_ffd)}"


def _save_cache(m, path, key):
    arrs = {"key": np.array(key), "names": np.array(list(m["markers"]), dtype=object)}
    for n, (tag, els) in enumerate(m["markers"].items()):
        e = -np.ones((len(els), 4), np.int64)        # tri/quad (linha: 2) com -1 no fim
        for r, el in enumerate(els):
            e[r, :len(el)] = el
        arrs[f"mk{n}"] = e
    for k, v in m.items():
        if k != "markers":
            arrs["m_" + k] = np.asarray(v)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def _load_cache(path, key):
    try:
        z = np.load(path, allow_pickle=True)
        if str(z["key"]) != key:
            return None
        m = {"markers": {}}
        for n, tag in enumerate(z["names"]):
            e = z[f"mk{n}"]
            m["markers"][str(tag)] = [r[r >= 0].tolist() for r in e]
        for k in z.files:
            if k.startswith("m_"):
                v = z[k]
                m[k[2:]] = str(v) if v.dtype.kind in "UO" and v.ndim == 0 else v
        return m
    except (OSError, KeyError, ValueError):
        return None


def read_su2(path, cache=False, with_ffd=True):
    """Pontos, elementos de marcador (tri/quad) e bloco FFD. Retorna dict.
    cache=True: guarda/usa <path>.surf.npz; cache=<pasta>: guarda nessa pasta (ex.: local, malha na rede).
    Valido enquanto o .su2 tiver o mesmo caminho, tamanho e data de modificacao; senao, releitura automatica.
    with_ffd=False: ignora o bloco FFD (param: python)."""
    if not cache:
        return _parse_su2(path, with_ffd)
    key = _cache_key(path, with_ffd)
    if cache is True:
        cpath = path + ".surf.npz"
    else:
        os.makedirs(cache, exist_ok=True)
        cpath = os.path.join(cache, os.path.basename(path) + "_" +
                             hashlib.sha1(key.split("|")[1].encode()).hexdigest()[:8] + ".surf.npz")
    if os.path.exists(cpath):
        m = _load_cache(cpath, key)
        if m is not None:
            return m
    m = _parse_su2(path, with_ffd)
    try:
        _save_cache(m, cpath, key)
    except OSError as e:   # sem espaco/permissao: segue sem cache
        print(f"  aviso: cache {cpath} nao gravado ({e})")
    return m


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
