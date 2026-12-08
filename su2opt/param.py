"""Parametrizacao da superficie: X = X0 + B (dv * D), linear nos DVs.

Dois modos (design.yaml/param):
  su2     FFD do proprio SU2 (FFD_SETTING / FFD_CONTROL_POINT). (u,v,w) de cada no vem do SU2_DEF (mesh_ffd.su2).
          Exige caixa paralelepipeda: com caixa torcida o SU2 deixa nos sem mapear (README, achado 42).
  python  FFD feita aqui. O SU2 so deforma a malha volumetrica a partir das posicoes dos nos (DV_KIND=SURFACE_FILE)
          e da dJ/dX por no (surface_sens.csv do SU2_DOT_AD); o gradiente e dJ/ddv = sum_n (dJ/dX_n) . B_n,d D_d.
          Permite: caixa hexaedrica qualquer (inversao trilinear por Newton), varias caixas e protecao de juncoes
          (mascara suave 0..1 por no). Nos fora de todas as caixas nao se movem.

Caixa (os dois modos): 8 vertices na ordem do SU2 (1-4 em k=0: (0,0) (1,0) (1,1) (0,1) em (i,j); 5-8 igual em k=1).
Pontos de controle na malha trilinear dos vertices -> com Bernstein a caixa nao deformada reproduz o mapa trilinear
exatamente (X(u,v,w) = sum B P = trilinear), o mesmo que o SU2 monta no FFD_SETTING.
"""
import numpy as np
from scipy.spatial import cKDTree

from . import ffd

# vertices do hexaedro em (u,v,w) na ordem do SU2
_UVW = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)


def _shape(uvw):
    """Funcoes trilineares (n,8) e derivadas (n,8,3) em uvw (n,3)."""
    u = uvw[:, None, :]
    c = _UVW[None, :, :]
    f = c * u + (1 - c) * (1 - u)          # (n,8,3): fator de cada direcao
    df = 2 * c - 1                          # derivada de cada fator
    N = f.prod(2)
    dN = np.stack([df[..., a] * f[..., (a + 1) % 3] * f[..., (a + 2) % 3] for a in range(3)], axis=2)
    return N, dN


def trilinear(C, uvw):
    return _shape(np.atleast_2d(uvw))[0] @ C


def jacobian_det(C, uvw):
    _, dN = _shape(np.atleast_2d(uvw))
    return np.linalg.det(np.einsum("nkd,kc->ncd", dN, C))


def invert(C, X, tol=1e-12, maxit=30):
    """(u,v,w) com trilinear(C, uvw) = X por Newton. Devolve uvw (n,3) e ok (convergiu). Chute: base afim do
    vertice 1 com as arestas 1-2, 1-4, 1-5."""
    X = np.atleast_2d(X)
    A = np.array([C[1] - C[0], C[3] - C[0], C[4] - C[0]]).T
    uvw = np.linalg.solve(A, (X - C[0]).T).T
    scale = np.linalg.norm(A, axis=0).max()
    ok = np.zeros(len(X), bool)
    for _ in range(maxit):
        N, dN = _shape(uvw)
        r = N @ C - X
        J = np.einsum("nkd,kc->ncd", dN, C)
        ok = np.linalg.norm(r, axis=1) < tol * scale
        if ok.all():
            break
        step = np.linalg.solve(J, -r[..., None])[..., 0]
        uvw = uvw + np.clip(step, -0.5, 0.5)     # passo limitado: pontos longe da caixa nao explodem
    return uvw, ok


class Box:
    """Caixa FFD hexaedrica de vertices C (8,3), grau (I,J,K), camadas fixas e direcoes dos DVs."""

    def __init__(self, tag, corners, degree, fix="auto", directions=((0, 0, 1),)):
        self.tag = tag
        self.C = np.asarray(corners, float).reshape(8, 3)
        self.degree = tuple(int(x) for x in degree)
        self.fix_spec = fix
        self.directions = [tuple(map(float, d)) for d in directions]
        lat = [np.linspace(0, 1, n + 1) for n in self.degree]
        U = np.stack(np.meshgrid(*lat, indexing="ij"), -1).reshape(-1, 3)
        self.cp = trilinear(self.C, U).reshape(*[n + 1 for n in self.degree], 3)

    def min_det_ratio(self):
        """min det(J)/det(J no centro) em vertices + centro: <= 0 -> caixa invertida/degenerada."""
        pts = np.vstack([_UVW, [[0.5, 0.5, 0.5]]])
        d = jacobian_det(self.C, pts)
        return d.min() / d[-1]

    def locate(self, X, tol=1e-9):
        """uvw de X (n,3) e mascara 'dentro'. Pontos fora de uma caixa 2x maior nem entram no Newton."""
        uvw = np.full((len(X), 3), np.nan)
        lo, hi = self.C.min(0), self.C.max(0)
        pad = 0.5 * (hi - lo)
        near = np.all((X >= lo - pad) & (X <= hi + pad), axis=1)
        inside = np.zeros(len(X), bool)
        if near.any():
            q, ok = invert(self.C, X[near])
            uvw[near] = np.where(ok[:, None], q, np.nan)
            inside[near] = ok & np.all((q > -tol) & (q < 1 + tol), axis=1)
        return uvw, inside


class Param:
    """X = X0 + B (dv * D) nos nos 'nodes' (indices globais da malha).
    labels[d] = (caixa, i, j, k, direcao); uvw = (u,v,w) na caixa quando ha uma so (cortes das restricoes de asa)."""

    def __init__(self, nodes, X0, B, D, labels, uvw=None, fix=None, weight=None):
        self.nodes, self.X0, self.B, self.D = np.asarray(nodes), X0, B, np.asarray(D, float)
        self.labels, self.uvw, self.fix, self.weight = labels, uvw, fix, weight

    @property
    def ndv(self):
        return self.B.shape[1]

    def displacement(self, dv):
        return self.B @ (np.asarray(dv)[:, None] * self.D)

    def project(self, dXbar):
        """Reverso: dJ/dX nos nos (n,3) -> dJ/ddv."""
        return np.einsum("nd,nc,dc->d", self.B, dXbar, self.D)

    def max_disp(self):
        """Por no: deslocamento maximo possivel com |dv_d| <= 1 (multiplicar por scale*bound)."""
        return np.abs(self.B) @ np.linalg.norm(self.D, axis=1)

    def label(self, d):
        b, i, j, k, dr = self.labels[d]
        return f"{b}({i},{j},{k}) dir {dr}"

    # ------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_su2(cls, mesh, dvs, tag="BOX"):
        """Modo su2: (u,v,w) do FFD_SURFACE_POINTS do SU2_DEF; dvs = [(i, j, k, dir)]."""
        return cls(mesh["ffd_nodes"], mesh["xyz"][mesh["ffd_nodes"]], ffd.b_matrix(mesh, dvs),
                   [d[3] for d in dvs], [(tag, *d) for d in dvs], uvw=mesh["ffd_uvw"])

    @classmethod
    def from_boxes(cls, mesh, boxes, deform, protect=None):
        """Modo python. deform = marcadores deformaveis; protect = {'markers': [...], 'blend': L}: nos da superficie
        deformavel que tambem pertencem a esses marcadores ficam parados, e o deslocamento cresce suave
        (3t^2 - 2t^3, t = distancia/L) ate L. Distancia euclidiana, nao geodesica."""
        nodes = np.unique(np.concatenate([ffd.flat(mesh["markers"][k]) for k in deform]))
        X0 = mesh["xyz"][nodes]
        cols, D, labels, fixes, uvw1 = [], [], [], {}, None
        edges = surface_edges(mesh, deform, nodes)
        for b in boxes:
            uvw, inside = b.locate(X0)
            fix = auto_fix(b, uvw, inside, edges) if b.fix_spec == "auto" else \
                {k: list(b.fix_spec.get(k, [])) for k in "ijk"}
            fixes[b.tag] = fix
            dvs = ffd.dv_list(b.degree, b.directions, fix)
            q = np.clip(np.nan_to_num(uvw[inside]), 0, 1)
            Bu, Bv, Bw = (ffd.bernstein(n, q[:, a]) for a, n in enumerate(b.degree))
            Bb = np.zeros((len(nodes), len(dvs)))
            for c, (i, j, k, dr) in enumerate(dvs):
                Bb[inside, c] = Bu[:, i] * Bv[:, j] * Bw[:, k]
            cols.append(Bb)
            D += [d[3] for d in dvs]
            labels += [(b.tag, *d) for d in dvs]
            if len(boxes) == 1:
                uvw1 = uvw
        B = np.hstack(cols) if cols else np.zeros((len(nodes), 0))
        w = protect_weight(mesh, nodes, deform, protect)
        P = cls(nodes, X0, B * w[:, None] if w is not None else B, D, labels, uvw=uvw1, fix=fixes, weight=w)
        P.md_box = np.abs(B) @ np.linalg.norm(P.D, axis=1) if len(D) else np.zeros(len(nodes))  # sem mascara
        return P


def surface_edges(mesh, markers, nodes):
    """Arestas dos elementos dos marcadores, em indices locais de 'nodes'."""
    loc = -np.ones(len(mesh["xyz"]), int)
    loc[nodes] = np.arange(len(nodes))
    e = []
    for k in markers:
        for el in mesh["markers"][k]:
            el = loc[np.asarray(el)]
            e += [(el[a], el[(a + 1) % len(el)]) for a in range(len(el))]
    return np.unique(np.sort(np.array(e), axis=1), axis=0) if e else np.zeros((0, 2), int)


def auto_fix(box, uvw, inside, edges, tol=1e-6):
    """Camadas fixas: face da caixa que a superficie toca (u,v,w = 0 ou 1) ou atravessa (aresta com um no dentro e
    outro fora daquele lado). Fixar a camada zera o deslocamento na face -> C0 com a parte que nao se move."""
    fix = {"i": [], "j": [], "k": []}
    q = uvw[inside]
    cross = edges[inside[edges[:, 0]] != inside[edges[:, 1]]]
    out = np.where(inside[cross[:, 0]][:, None], uvw[cross[:, 1]], uvw[cross[:, 0]]) if len(cross) else \
        np.zeros((0, 3))
    for a, key in enumerate("ijk"):
        o = out[:, a]
        unk = np.isnan(o)   # no de fora sem uvw (longe): nao sabemos o lado -> fixa as duas faces por seguranca
        if np.any(q[:, a] < tol) or np.any(o < 0) or np.any(unk):
            fix[key].append(0)
        if np.any(q[:, a] > 1 - tol) or np.any(o > 1) or np.any(unk):
            fix[key].append(box.degree[a])
    return fix


def protect_weight(mesh, nodes, deform, protect):
    if not protect:
        return None
    mk = protect.get("markers", [])
    if mk == "auto":
        mk = [k for k in mesh["markers"] if k not in deform]
    deform_set = set(nodes.tolist())
    P = sorted(deform_set & set(np.unique(np.concatenate([ffd.flat(mesh["markers"][k]) for k in mk])).tolist())) \
        if mk else []
    regions = protect.get("regions", [])
    w = np.ones(len(nodes))
    X = mesh["xyz"][nodes]
    for r in regions:   # caixas alinhadas aos eixos [xmin, ymin, zmin, xmax, ymax, zmax]: nos dentro ficam parados
        r = np.asarray(r, float)
        P += nodes[np.all((X >= r[:3]) & (X <= r[3:]), axis=1)].tolist()
    if not P:
        return w
    L = float(protect.get("blend", 0.0))
    dist = cKDTree(mesh["xyz"][np.unique(P)]).query(X)[0]
    if L > 0:
        t = np.clip(dist / L, 0, 1)
        w = t * t * (3 - 2 * t)
    else:
        w = (dist > 0).astype(float)
    return w
