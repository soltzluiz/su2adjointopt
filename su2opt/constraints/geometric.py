"""Restricoes geometricas calculadas em Python na superficie deformada pelo FFD, com Jacobiana por modo reverso.

Nao chama o SU2: a superficie deformada sai de X = X0 + B (dv * D) (ffd.py), exata para BEZIER.
Os cortes sao feitos no espaco PARAMETRICO da caixa: cada no tem (u,v,w) fixo, entao o corte v = cte usa
sempre as mesmas arestas e pesos -> operadores lineares fixos sobre X, validos para DVs em qualquer direcao.

Cada restricao implementa:
    forward(X)            -> q (m,), estado        (grandezas fisicas: espessura, raio, volume)
    reverse(estado, qbar) -> X_bar (n_nos, 3)      (adjunto de q: X_bar = (dq/dX)^T qbar)
e o conjunto (GeometricSet) faz g = q/q0 - frac >= 0 e dv_bar = sum_c (B^T X_bar) * D.
Restricoes em valor absoluto (ex.: folga da ferragem, clearance.py) usam g = (q - bound)/scale.

Para criar uma restricao nova: uma classe com names, forward, reverse e frac; registrar em constraints/__init__.py.
"""
import numpy as np
import scipy.sparse as sp

from .. import ffd
from ..param import Param


# --------------------------------------------------------------------------------------------------------------
# superficie parametrizada (comum a todas as restricoes)
# --------------------------------------------------------------------------------------------------------------
def _triangles(elems):
    """Elementos de marcador (3 ou 4 nos) -> triangulos (quads em 2)."""
    tris = []
    for e in elems:
        if len(e) == 3:
            tris.append(e)
        elif len(e) == 4:
            tris += [[e[0], e[1], e[2]], [e[0], e[2], e[3]]]
        else:
            raise ValueError(f"elemento de superficie com {len(e)} nos")
    return np.array(tris)


class Surface:
    """Nos da parede dentro da caixa FFD: X0, (u,v,w), triangulos, B e direcoes dos DVs; cortes por estacao."""

    def __init__(self, mesh, param, markers, sym_markers):
        """param: param.Param (modo su2 ou python) ou, por compatibilidade, a lista de DVs (i, j, k, dir) do FFD do SU2."""
        m = ffd.read_su2(mesh) if isinstance(mesh, str) else mesh
        if not isinstance(param, Param):
            param = Param.from_su2(m, param)
        self.param = param
        nodes = param.nodes
        loc = -np.ones(len(m["xyz"]), int)
        loc[nodes] = np.arange(len(nodes))
        wall = np.unique(np.concatenate([ffd.flat(m["markers"][k]) for k in markers]))
        if np.any(loc[wall] < 0):
            raise ValueError(f"{np.sum(loc[wall] < 0)} nos de {markers} fora da caixa FFD")
        self.uvw = param.uvw      # None com varias caixas (cortes v = cte so existem com uma caixa)
        self.X0 = param.X0
        self.B = param.B
        self.D = param.D
        self.n = len(nodes)
        self.tri = loc[np.vstack([_triangles(m["markers"][k]) for k in markers])]
        e = np.vstack([self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]])
        self.edges = np.unique(np.sort(e, axis=1), axis=0)
        # ponto no plano de simetria (fecha a superficie aberta no volume); sem simetria: centroide
        symn = [ffd.flat(m["markers"][k]) for k in sym_markers if k in m["markers"]]
        self.sym_point = m["xyz"][np.unique(np.concatenate(symn))].mean(0) if symn else self.X0.mean(0)
        self._sections = {}

    def X(self, dv):
        return self.X0 + self.B @ (np.asarray(dv)[:, None] * self.D)

    def to_dv(self, Xbar):
        """Reverso do FFD: X_bar (n,3) -> dv_bar (n_dv)."""
        return np.einsum("dc,dc->d", self.B.T @ Xbar, self.D)

    def row(self, pairs):
        """Pares (no, peso) -> linha esparsa (1, n) que interpola X."""
        ii, ww = zip(*pairs)
        return sp.csr_matrix((ww, (np.zeros(len(ii), int), ii)), shape=(1, self.n))

    def section(self, v0, min_pts=4):
        """Corte v = v0: pontos (pares no/peso), (u, w), indices de extradorso/intradorso ordenados em u, LE, TE."""
        if v0 in self._sections:
            return self._sections[v0]
        if self.uvw is None or np.isnan(self.uvw).any():
            raise ValueError("cortes por estacao (thickness/le_radius) exigem uma caixa so contendo toda a superficie")
        va, vb = self.uvw[self.edges[:, 0], 1], self.uvw[self.edges[:, 1], 1]
        msk = ((va - v0) * (vb - v0) <= 0) & (va != vb)
        a, b = self.edges[msk, 0], self.edges[msk, 1]
        t = (v0 - va[msk]) / (vb[msk] - va[msk])
        u = self.uvw[a, 0] + t * (self.uvw[b, 0] - self.uvw[a, 0])
        w = self.uvw[a, 2] + t * (self.uvw[b, 2] - self.uvw[a, 2])
        _, keep = np.unique(np.round(np.c_[u, w], 10), axis=0, return_index=True)  # no exatamente no plano
        a, b, t, u, w = a[keep], b[keep], t[keep], u[keep], w[keep]
        if len(a) < min_pts:
            raise ValueError(f"estacao v={v0}: corte com {len(a)} pontos (fora da asa?)")
        pts = [[(a[p], 1 - t[p]), (b[p], t[p])] for p in range(len(a))]
        ile, ite = int(np.argmin(u)), int(np.argmax(u))
        wl = w[ile] + (w[ite] - w[ile]) * (u - u[ile]) / (u[ite] - u[ile])   # linha LE-TE em (u,w)
        up = sorted([p for p in range(len(a)) if w[p] >= wl[p] or p in (ile, ite)], key=lambda p: u[p])
        lo = sorted([p for p in range(len(a)) if w[p] <= wl[p] or p in (ile, ite)], key=lambda p: u[p])
        s = dict(pts=pts, u=u, up=up, lo=lo, ile=ile, ite=ite)
        self._sections[v0] = s
        return s


# --------------------------------------------------------------------------------------------------------------
# restricoes
# --------------------------------------------------------------------------------------------------------------
class Thickness:
    """Espessura local t = |X_ext - X_int| em u fixo de cada estacao (x/c parametrico). Restricao: t >= frac * t0."""

    def __init__(self, surf, stations, xc, min_frac=0.95):
        Pu, Pl, self.names = [], [], []
        for vs in stations:
            s = surf.section(vs)
            u, pts = s["u"], s["pts"]
            for f in xc:
                us = u[s["ile"]] + f * (u[s["ite"]] - u[s["ile"]])
                for side, P in ((s["up"], Pu), (s["lo"], Pl)):
                    uu = u[side]
                    j = int(np.clip(np.searchsorted(uu, us) - 1, 0, len(uu) - 2))
                    w = (us - uu[j]) / (uu[j + 1] - uu[j])
                    P.append(surf.row([(nd, wt * (1 - w)) for nd, wt in pts[side[j]]] +
                                      [(nd, wt * w) for nd, wt in pts[side[j + 1]]]))
                self.names.append(f"t(v={vs:.2f},u={f:.2f})")
        self.Pu, self.Pl = sp.vstack(Pu).tocsr(), sp.vstack(Pl).tocsr()
        self.frac = np.full(len(self.names), float(min_frac))

    def forward(self, X):
        dif = self.Pu @ X - self.Pl @ X
        t = np.linalg.norm(dif, axis=1)
        return t, dif / t[:, None]

    def reverse(self, nrm, qbar):
        g = qbar[:, None] * nrm
        return self.Pu.T @ g - self.Pl.T @ g


def menger(P):
    """Raio do circulo pelos 3 pontos P (3,3) e dr/dP (3,3) (formula de Menger, 3D)."""
    a, b, c = np.linalg.norm(P[1] - P[2]), np.linalg.norm(P[0] - P[2]), np.linalg.norm(P[0] - P[1])
    e1, e2 = P[1] - P[0], P[2] - P[0]
    cr = np.cross(e1, e2)
    n = np.linalg.norm(cr)                      # = 2 * area
    r = a * b * c / (2 * n)
    dP = np.zeros((3, 3))
    for (i, j), L in (((1, 2), a), ((0, 2), b), ((0, 1), c)):
        g = (r / L) * (P[i] - P[j]) / L
        dP[i] += g
        dP[j] -= g
    ch = cr / n
    dn_de1, dn_de2 = np.cross(e2, ch), np.cross(ch, e1)
    dP[1] += -r / n * dn_de1
    dP[2] += -r / n * dn_de2
    dP[0] -= -r / n * (dn_de1 + dn_de2)
    return r, dP


class LERadius:
    """Raio do bordo de ataque: circulo pelo LE e pelo k_le-esimo ponto de cada lado. Restricao: r >= frac * r0.
    k_le pequeno em malha grossa (1o vizinho); em malha fina k_le=2 fica menos sensivel a ruido de 1 no."""

    def __init__(self, surf, stations, min_frac=0.90, k_le=2):
        P = []
        for vs in stations:
            s = surf.section(vs, min_pts=2 * k_le + 2)
            for p in (s["up"][k_le], s["ile"], s["lo"][k_le]):
                P.append(surf.row(s["pts"][p]))
        self.P = sp.vstack(P).tocsr()
        self.nst = len(stations)
        self.names = [f"rLE(v={vs:.2f})" for vs in stations]
        self.frac = np.full(self.nst, float(min_frac))

    def forward(self, X):
        r, dr = zip(*(menger(Q) for Q in (self.P @ X).reshape(self.nst, 3, 3)))
        return np.array(r), np.array(dr)

    def reverse(self, dr, qbar):
        return self.P.T @ (qbar[:, None, None] * dr).reshape(-1, 3)


class Volume:
    """Volume interno: sum_tri det(p0-c, p1-c, p2-c)/6 com c no plano de simetria. Restricao: V >= frac * V0."""

    def __init__(self, surf, min_frac=1.0):
        self.tri, self.c = surf.tri, surf.sym_point
        self.sign = 1.0
        self.sign = np.sign(self.forward(surf.X0)[0][0])   # orientacao dos triangulos: fixada no baseline
        self.names = ["volume"]
        self.frac = np.array([float(min_frac)])

    def forward(self, X):
        p0, p1, p2 = (X[self.tri[:, i]] - self.c for i in range(3))
        V = self.sign * np.einsum("ij,ij->", p0, np.cross(p1, p2)) / 6
        dX = np.zeros_like(X)
        for i, g in enumerate((np.cross(p1, p2), np.cross(p2, p0), np.cross(p0, p1))):
            np.add.at(dX, self.tri[:, i], self.sign * g / 6)
        return np.array([V]), dX

    def reverse(self, dX, qbar):
        return qbar[0] * dX


# --------------------------------------------------------------------------------------------------------------
# conjunto: g >= 0 e Jacobiana
#   relativo (espessura, raio, volume):  g = q/q0 - frac          (1 forward + 1 reverso por linha)
#   absoluto (it.absolute, ex. clearance): g = (q - bound)/scale   (Jacobiana esparsa dq/dX direto: it.jac_X)
# --------------------------------------------------------------------------------------------------------------
class GeometricSet:
    def __init__(self, surf, items):
        self.surf, self.items = surf, items
        self.names = [n for it in items for n in it.names]
        self.q0 = self.quantities(np.zeros(surf.B.shape[1]))[0]
        i0 = 0
        for it in items:
            it._q0 = self.q0[i0:i0 + len(it.names)]
            i0 += len(it.names)

    def quantities(self, dv):
        X = self.surf.X(dv)
        out = [it.forward(X) for it in self.items]
        q = np.concatenate([o[0] for o in out]) if out else np.zeros(0)
        return q, [o[1] for o in out]

    def reverse(self, states, qbar):
        """qbar (k, m) -> dv_bar (k, n_dv), so itens relativos. qbar = I da a Jacobiana inteira."""
        res = np.empty((qbar.shape[0], self.surf.B.shape[1]))
        for r, qb in enumerate(qbar):
            Xb, i0 = np.zeros_like(self.surf.X0), 0
            for it, st in zip(self.items, states):
                m = len(it.names)
                if not getattr(it, "absolute", False):
                    Xb += it.reverse(st, qb[i0:i0 + m])
                i0 += m
            res[r] = self.surf.to_dv(Xb)
        return res

    def _jac_abs(self, it, st):
        """sum_c (dq/dX_c @ B) * D[:, c] / scale."""
        B, D = self.surf.B, self.surf.D
        J = sum(np.asarray(G @ B) * D[:, c] for c, G in enumerate(it.jac_X(st)))
        return J / it.scale[:, None]

    def constraints_and_jac(self, dv):
        q, st = self.quantities(dv)
        g, J, i0 = [], [], 0
        for it, s in zip(self.items, st):
            m = len(it.names)
            qi = q[i0:i0 + m]
            if getattr(it, "absolute", False):
                g.append((qi - it.bound) / it.scale)
                J.append(self._jac_abs(it, s))
            else:
                g.append(qi / it._q0 - it.frac)
                qbar = np.zeros((m, len(q)))
                qbar[:, i0:i0 + m] = np.diag(1.0 / it._q0)
                J.append(self.reverse(st, qbar))
            i0 += m
        n = self.surf.B.shape[1]
        return (np.concatenate(g) if g else np.zeros(0)), (np.vstack(J) if J else np.zeros((0, n)))
