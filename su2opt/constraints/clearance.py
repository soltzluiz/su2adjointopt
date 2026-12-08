"""Restricao de ferragem interna: a pele deformada nao pode passar dos pontos XYZ da estrutura.

Para cada ponto P_k da ferragem:
    s_k = distancia COM SINAL de P_k a superficie deformavel (design.yaml/markers ou boundaries/deform),
          positiva do lado da ferragem (dentro do corpo)
    g_k = (s_k - clearance) / L >= 0,   L = deslocamento maximo que o FFD permite (normalizacao)

Distancia: minimo SUAVE (Kreisselmeier-Steinhauser) das distancias exatas ponto-triangulo dos triangulos candidatos:
    KS = d_min - ln(sum_t exp(-rho/L (d_t - d_min))) * L/rho     (<= min exato, conservador em ate L ln(N)/rho)
Assim g_k e diferenciavel mesmo quando muda o triangulo mais proximo.
Gradiente exato pelo teorema do envelope: d = min_{lambda no simplex} |P - sum lambda_i A_i|  =>
    dd/dA_i = -lambda_i* (P - c)/d     (c = ponto mais proximo; vale nas regioes de face, aresta e vertice)
Sinal: pseudonormal (face; soma das 2 faces na aresta; media ponderada por angulo no vertice) do elemento mais
proximo -> correto para superficie fechada (Baerentzen & Aanaes 2005). A orientacao dos triangulos e tornada
consistente por componente conexa e o lado "dentro" e fixado no baseline (todos os pontos tem que estar do mesmo lado).

Poda exata no baseline (Bernstein e particao da unidade: nenhum no da superficie anda mais que R = bound*scale*sum|dir|):
    - ponto com s_k0 > clearance + R nunca fica ativo -> fora;
    - um triangulo so pode virar o mais proximo de P_k se d_t0 <= d_k0 + 2R -> candidatos fixos.
"""
import os
from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


def read_points(path):
    """Arquivo texto com x y z por linha (separador espaco, virgula ou ';'; '#' comenta)."""
    pts = []
    for i, line in enumerate(open(path), 1):
        line = line.split("#")[0].replace(",", " ").replace(";", " ").strip()
        if not line:
            continue
        v = line.split()
        if len(v) != 3:
            raise SystemExit(f"{path}:{i}: esperado 'x y z', lido '{line}'")
        pts.append([float(x) for x in v])
    if not pts:
        raise SystemExit(f"{path}: nenhum ponto (formato: 'x y z' por linha, mesma unidade da malha)")
    return np.array(pts)


def closest_bary(P, A, B, C):
    """Coordenadas baricentricas (N,3) do ponto mais proximo de P em cada triangulo ABC (Ericson, RTCD 5.1.5).
    Vetorizado: as regioes sao aplicadas da ultima para a primeira, para a primeira valida prevalecer."""
    ab, ac, ap = B - A, C - A, P - A
    bp, cp = P - B, P - C
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v, w = vb / den, vc / den
        lam = np.c_[1 - v - w, v, w]                                         # interior da face
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)                        # aresta BC
        lam[m] = np.c_[np.zeros(m.sum()), 1 - t[m], t[m]]
        t = d2 / (d2 - d6)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                                  # aresta AC
        lam[m] = np.c_[1 - t[m], np.zeros(m.sum()), t[m]]
        m = (d6 >= 0) & (d5 <= d6)                                             # vertice C
        lam[m] = [0.0, 0.0, 1.0]
        t = d1 / (d1 - d3)
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                                  # aresta AB
        lam[m] = np.c_[1 - t[m], t[m], np.zeros(m.sum())]
        m = (d3 >= 0) & (d4 <= d3)                                             # vertice B
        lam[m] = [0.0, 1.0, 0.0]
        m = (d1 <= 0) & (d2 <= 0)                                              # vertice A
        lam[m] = [1.0, 0.0, 0.0]
    return lam


def orient(tri):
    """Torna a orientacao dos triangulos consistente em cada componente conexa (BFS pelas arestas com 2 triangulos).
    Devolve (tri reorientado, componente de cada triangulo, n de arestas nao-manifold ignoradas)."""
    tri = tri.copy()
    nt = len(tri)
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    t_of = np.tile(np.arange(nt), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, e, t_of = key[order], e[order], t_of[order]
    brk = np.r_[True, np.any(key[1:] != key[:-1], axis=1)]
    gid = np.cumsum(brk) - 1
    cnt = np.bincount(gid)
    nonman = int(np.sum(cnt > 2))
    nb = [[] for _ in range(nt)]
    first = np.flatnonzero(brk)
    for g in np.flatnonzero(cnt == 2):
        i = first[g]
        t1, t2 = t_of[i], t_of[i + 1]
        same = e[i, 0] == e[i + 1, 0]          # mesma direcao na aresta -> orientacoes opostas
        nb[t1].append((t2, same))
        nb[t2].append((t1, same))
    flip = np.zeros(nt, bool)
    comp = -np.ones(nt, int)
    nc = 0
    for s in range(nt):
        if comp[s] >= 0:
            continue
        comp[s] = nc
        q = deque([s])
        while q:
            a = q.popleft()
            for b, same in nb[a]:
                if comp[b] < 0:
                    comp[b] = nc
                    flip[b] = flip[a] ^ same
                    q.append(b)
        nc += 1
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri, comp, nonman


class Clearance:
    """Distancia com sinal pele-ferragem >= clearance. Modo absoluto do GeometricSet (bound/scale/jac_X)."""
    absolute = True

    def __init__(self, surf, points, clearance=0.0, rho=100.0, R=None, files=()):
        self.surf = surf
        self.tri, comp, nonman = orient(surf.tri)
        self.comp = comp
        if nonman:
            print(f"  aviso clearance: {nonman} arestas com >2 triangulos (nao-manifold) ignoradas na orientacao")
        self.R = float(R)
        self.L = self.R if self.R > 0 else 1.0
        self.rho = float(rho)
        self.clearance = float(clearance)
        X0 = surf.X0
        P = np.asarray(points, float)
        self.n_total = len(P)

        # mapa no -> triangulos e maior aresta (para a busca por vizinhanca)
        nt = len(self.tri)
        self.node_tri = sp.csr_matrix((np.ones(3 * nt), (self.tri.ravel(), np.repeat(np.arange(nt), 3))),
                                      shape=(surf.n, nt))
        hmax = max(np.linalg.norm(X0[self.tri[:, a]] - X0[self.tri[:, b]], axis=1).max() for a, b in ((0, 1), (1, 2), (2, 0)))
        tree = cKDTree(X0)
        dn = tree.query(P)[0]

        # baseline: distancia exata e lado de TODOS os pontos (o lado "dentro" vem daqui)
        pp, tt = self._candidates(tree, P, dn + hmax)
        d, lam, v = self._dist(X0, P, pp, tt)
        dk0 = np.full(len(P), np.inf)
        np.minimum.at(dk0, pp, d)
        near = self._nearest(pp, d, len(P))
        raw = self._raw_sign(X0, P, tt[near], lam[near], v[near])
        self.sigma = np.zeros(comp.max() + 1)
        for cpt in np.unique(comp[tt[near]]):
            r = raw[comp[tt[near]] == cpt]
            if np.all(r > 0) or np.all(r < 0):
                self.sigma[cpt] = r[0]
            else:
                bad = np.flatnonzero(comp[tt[near]] == cpt)[r != np.sign(np.sum(r))]
                raise SystemExit(f"clearance: {len(bad)} de {len(r)} pontos estao do outro lado da superficie no baseline "
                                 f"(ferragem cortando a pele, ou pontos fora do corpo). Indices: {bad[:20].tolist()}")
        s0 = self.sigma[comp[tt[near]]] * raw * dk0

        # poda: so os pontos que a pele consegue alcancar; candidatos que podem virar o mais proximo
        keep = np.flatnonzero(s0 < self.clearance + self.R + 1e-12 * self.L)
        self.idx, self.P, self.s0_all = keep, P[keep], s0
        if len(keep):
            pp, tt = self._candidates(tree, self.P, dk0[keep] + 2 * self.R + hmax)
            d, _, _ = self._dist(X0, self.P, pp, tt)
            ok = d <= dk0[keep][pp] + 2 * self.R + 1e-9 * self.L
            self.pp, self.tt = pp[ok], tt[ok]
        else:
            self.pp, self.tt = np.zeros(0, int), np.zeros(0, int)
        tag = lambda k: f"{files[0]}#{k}" if len(files) == 1 else f"P{k}"
        self.names = [f"folga({tag(k)})" for k in keep]
        self.bound = np.full(len(keep), self.clearance)
        self.scale = np.full(len(keep), self.L)

    # ---------------- auxiliares -----------------------------------------------------------------------------------
    def _candidates(self, tree, P, radius):
        """Pares (ponto, triangulo) com algum vertice a menos de radius do ponto."""
        pp, tt = [], []
        for k, nodes in enumerate(tree.query_ball_point(P, radius)):
            t = np.unique(self.node_tri[nodes].indices)
            pp.append(np.full(len(t), k))
            tt.append(t)
        return np.concatenate(pp), np.concatenate(tt)

    def _dist(self, X, P, pp, tt):
        A, B, C = (X[self.tri[tt, i]] for i in range(3))
        lam = closest_bary(P[pp], A, B, C)
        c = lam[:, :1] * A + lam[:, 1:2] * B + lam[:, 2:] * C
        v = P[pp] - c
        return np.linalg.norm(v, axis=1), lam, v

    @staticmethod
    def _nearest(pp, d, n):
        """Indice do par mais proximo de cada ponto."""
        order = np.lexsort((d, pp))
        first = np.r_[True, pp[order][1:] != pp[order][:-1]]
        out = np.empty(n, int)
        out[pp[order][first]] = order[first]
        return out

    def _raw_sign(self, X, P, tt, lam, v):
        """sign(pseudonormal . (P - c)) do elemento mais proximo (face, aresta ou vertice) - orientacao de self.tri."""
        A, B, C = (X[self.tri[:, i]] for i in range(3))
        fn = np.cross(B - A, C - A)
        fn /= np.linalg.norm(fn, axis=1)[:, None]
        vn = np.zeros_like(X)                                   # pseudonormal de vertice (ponderada por angulo)
        for i, (a, b, c) in enumerate(((A, B, C), (B, C, A), (C, A, B))):
            e1, e2 = b - a, c - a
            ang = np.arctan2(np.linalg.norm(np.cross(e1, e2), axis=1), np.einsum("ij,ij->i", e1, e2))
            np.add.at(vn, self.tri[:, i], ang[:, None] * fn)
        out = np.empty(len(tt))
        for j, (t, l) in enumerate(zip(tt, lam)):
            nz = np.flatnonzero(l > 0)
            if len(nz) == 3:
                N = fn[t]
            elif len(nz) == 1:
                N = vn[self.tri[t, nz[0]]]
            else:                                               # aresta: soma das faces que a compartilham
                a, b = self.tri[t, nz]
                ts = np.intersect1d(self.node_tri[a].indices, self.node_tri[b].indices)
                N = fn[ts].sum(0)
            out[j] = np.sign(N @ v[j]) or 1.0
        return out

    # ---------------- interface do GeometricSet --------------------------------------------------------------------
    def forward(self, X):
        """s (m,) distancia com sinal suavizada e estado para a Jacobiana."""
        m = len(self.idx)
        if m == 0:
            return np.zeros(0), None
        d, lam, v = self._dist(X, self.P, self.pp, self.tt)
        dmin = np.full(m, np.inf)
        np.minimum.at(dmin, self.pp, d)
        r = self.rho / self.L
        e = np.exp(-r * (d - dmin[self.pp]))
        S = np.bincount(self.pp, e, m)
        ks = dmin - np.log(S) / r
        near = self._nearest(self.pp, d, m)
        sgn = self.sigma[self.comp[self.tt[near]]] * self._raw_sign(X, self.P, self.tt[near], lam[near], v[near])
        w = e / S[self.pp]
        return sgn * ks, (sgn, w, lam, v, d)

    def jac_X(self, st):
        """ds/dX como 3 matrizes esparsas (m, n_nos), uma por componente."""
        m, n = len(self.idx), self.surf.n
        if st is None:
            return [sp.csr_matrix((0, n))] * 3
        sgn, w, lam, v, d = st
        coef = -(sgn[self.pp] * w / np.maximum(d, 1e-300))[:, None] * v     # (pares, 3): -w v/d
        rows = np.tile(self.pp, 3)
        cols = self.tri[self.tt].T.ravel()                                  # vertice 0 de todos, depois 1, 2
        out = []
        for c in range(3):
            vals = (lam.T * coef[:, c]).ravel()
            out.append(sp.csr_matrix((vals, (rows, cols)), shape=(m, n)))
        return out

    def report(self):
        s = self.s0_all
        return (f"clearance: {self.n_total} pontos, {len(self.idx)} ao alcance da pele (R={self.R:.4g}); "
                f"distancia minima no baseline {s.min():.4g} (folga exigida {self.clearance:g})"
                + (f"; {int(np.sum(s < self.clearance))} pontos JA violam no baseline" if np.any(s < self.clearance)
                   else ""))


def build(surf, case, y):
    """Pontos e folga na unidade do item ('units', padrao = a da malha) -> convertidos para a unidade da malha."""
    from ..config import UNITS
    u = str(y.get("units", case.units))
    if u not in UNITS:
        raise SystemExit(f"constraints.yaml (clearance): units '{u}' invalido; use um de {list(UNITS)}")
    f = UNITS[u] / UNITS[case.units]
    files = y["points"] if isinstance(y["points"], list) else [y["points"]]
    P = f * np.vstack([read_points(os.path.join(case.dir, fn)) for fn in files])
    # deslocamento maximo possivel de um no: |dv| <= bound*scale em cada DV (vale para varias caixas e mascara)
    R = case.dv_bound * case.dv_scale * float((np.abs(surf.B) @ np.linalg.norm(surf.D, axis=1)).max())
    return Clearance(surf, P, f * float(y.get("clearance", 0.0)), y.get("rho", 100.0), R, files)
