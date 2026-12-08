"""Parametrizacao em python (param: python): inversao trilinear, equivalencia com o FFD do SU2, varias caixas,
camadas fixas automaticas nas faces atravessadas, protecao de juncoes e reverso (project) x diferencas finitas."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import ffd
from su2opt.param import Box, Param, invert, trilinear
from test_clearance import cube

UNIT = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
# caixa torcida do caso tdp_rans (vertices 7 e 8 nao fecham o paralelepipedo)
TDP = np.array([4.56518194416677, -0.840643349975144, -0.20639228364825973, 5.575588372318499, -0.7547555840769762,
                -0.16063937905361342, 5.55099845696902, -0.4571579789994677, -0.1762489869300963, 4.540592028817292,
                -0.5430457448976355, -0.2220018915247426, 4.548333895052939, -0.8241440992605429, 0.1347072264664879,
                5.558740323204666, -0.7382563333623751, 0.1804601310611342, 5.640268623745719, -0.5118171478891671,
                0.17353404641136478, 4.541835714418999, -0.7455003558178594, 0.13058220000076992]).reshape(8, 3)


def test_invert_twisted_box():
    q = np.random.default_rng(0).uniform(0, 1, (500, 3))
    X = trilinear(TDP, q)
    r, ok = invert(TDP, X)
    assert ok.all() and np.abs(r - q).max() < 1e-10


def test_bernstein_reproduces_twisted_box():
    """Caixa nao deformada: sum B(uvw) P_cp = X (pontos de controle na malha trilinear)."""
    b = Box("T", TDP, (5, 3, 3))
    q = np.random.default_rng(1).uniform(0, 1, (200, 3))
    Bu, Bv, Bw = (ffd.bernstein(n, q[:, a]) for a, n in enumerate(b.degree))
    X = np.einsum("ni,nj,nk,ijkc->nc", Bu, Bv, Bw, b.cp)
    assert np.abs(X - trilinear(TDP, q)).max() < 1e-12
    assert b.min_det_ratio() > 0.2


def test_same_as_su2_ffd_on_unit_box():
    """Uma caixa paralelepipeda: mesma B e mesma ordem de DVs que o modo su2 (uvw do SU2 = coordenadas no cubo)."""
    m = cube()
    fix = {"i": [], "j": [], "k": []}
    dirs = [(0, 1, 0), (0, 0, 1)]
    ref = Param.from_su2(m, ffd.dv_list(m["ffd_degree"], dirs, fix))
    p = Param.from_boxes(m, [Box("BOX", UNIT, m["ffd_degree"], fix, dirs)], ["BODY"])
    o = np.argsort(p.nodes)
    assert np.array_equal(p.nodes[o], ref.nodes) and np.abs(p.B[o] - ref.B).max() < 1e-12
    assert p.labels == ref.labels and np.allclose(p.D, ref.D)


def test_partial_box_auto_fix_is_continuous():
    """Caixa cobrindo so x < 0.5 do cubo: fix auto fixa a face i=I (atravessada) e a i=0 (tocada); nos fora nao andam
    e o deslocamento tende a zero na face da caixa (sem degrau)."""
    m = cube(n=12)                                          # nos em x = 0.2 + 0.05 k (um plano em x = 0.4)
    C = UNIT * [0.3, 1.2, 1.2] + [0.1, -0.1, -0.1]          # x em [0.1, 0.4]
    p = Param.from_boxes(m, [Box("A", C, (3, 2, 2), "auto", [(0, 0, 1)])], ["BODY"])
    assert p.fix["A"]["i"] == [3]                          # so a face atravessada (a i=0 nao toca a superficie)
    x = p.X0[:, 0]
    dv = np.random.default_rng(2).uniform(-1, 1, p.ndv)
    d = np.linalg.norm(p.displacement(dv), axis=1)
    assert np.all(d[x > 0.4 + 1e-9] == 0)
    face = np.isclose(x, 0.4)
    assert face.sum() > 0 and d[face].max() < 1e-12 * d.max()


def test_two_boxes_and_protect():
    m = cube(n=10)
    A = UNIT * [0.3, 1.2, 1.2] + [0.1, -0.1, -0.1]
    Bx = UNIT * [0.3, 1.2, 1.2] + [0.6, -0.1, -0.1]
    boxes = [Box("A", A, (2, 2, 2), "auto", [(0, 0, 1)]), Box("B", Bx, (2, 2, 2), "auto", [(0, 1, 0)])]
    p = Param.from_boxes(m, boxes, ["BODY"])
    assert p.ndv == sum(len(ffd.dv_list(b.degree, b.directions, p.fix[b.tag])) for b in boxes)
    mid = (p.X0[:, 0] > 0.4 + 1e-9) & (p.X0[:, 0] < 0.6 - 1e-9)
    assert np.all(p.B[mid] == 0)
    # protecao por regiao (x >= 0.7) com transicao de 0.1
    q = Param.from_boxes(m, boxes, ["BODY"], {"regions": [[0.7, -1, -1, 2, 2, 2]], "blend": 0.1})
    assert np.all(q.B[p.X0[:, 0] >= 0.7] == 0)
    w = q.weight
    assert np.all((w >= 0) & (w <= 1)) and np.any((w > 0) & (w < 1))
    assert np.allclose(q.B, p.B * w[:, None])


def test_protect_markers_junction():
    """Face x=0.2 do cubo como outro marcador: nos compartilhados (aresta) com peso 0."""
    m = cube(n=6)
    X = m["xyz"]
    body, side = [], []
    for q in m["markers"]["BODY"]:
        (side if np.all(np.isclose(X[q, 0], 0.2)) else body).append(q)
    m["markers"] = {"BODY": body, "SIDE": side}
    p = Param.from_boxes(m, [Box("U", UNIT, (2, 2, 2), {"i": [], "j": [], "k": []}, [(0, 0, 1)])], ["BODY"],
                         {"markers": "auto", "blend": 0.0})
    shared = np.isclose(p.X0[:, 0], 0.2)
    assert shared.sum() > 0 and np.all(p.B[shared] == 0) and np.all(p.weight[~shared] == 1)


def test_project_matches_finite_difference():
    m = cube(n=6)
    p = Param.from_boxes(m, [Box("T", UNIT * 1.2 - 0.1, (3, 2, 2), "auto", [(0, 1, 0), (0, 0, 1)])], ["BODY"],
                         {"regions": [[0.75, -1, -1, 2, 2, 2]], "blend": 0.1})
    rng = np.random.default_rng(3)
    S = rng.normal(size=p.X0.shape)               # dJ/dX qualquer: J = sum S . X(dv)
    J = lambda dv: np.sum(S * (p.X0 + p.displacement(dv)))
    g = p.project(S)
    for k in rng.choice(p.ndv, 5, replace=False):
        e = np.zeros(p.ndv)
        e[k] = 1e-3
        assert abs((J(e) - J(-e)) / 2e-3 - g[k]) < 1e-8 * max(1, abs(g[k]))
