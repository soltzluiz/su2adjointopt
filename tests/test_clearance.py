"""Restricao de ferragem (clearance): distancia, sinal, poda, orientacao e Jacobiana x diferencas finitas."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import ffd
from su2opt.constraints.clearance import Clearance, closest_bary, orient
from su2opt.constraints.geometric import GeometricSet, Surface


def cube(n=8, deg=(3, 3, 3)):
    """Superficie fechada de um cubo [0.2,0.8]^3 (quads, normais para fora) numa caixa FFD unitaria."""
    g = np.linspace(0.2, 0.8, n + 1)
    pts, quads, idx = [], [], {}

    def node(p):
        k = tuple(np.round(p, 12))
        if k not in idx:
            idx[k] = len(pts)
            pts.append(p)
        return idx[k]

    for ax in range(3):
        for side in (0.2, 0.8):
            a, b = [q for q in range(3) if q != ax]
            for i in range(n):
                for j in range(n):
                    corner = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[ax], p[a], p[b] = side, g[i + di], g[j + dj]
                        corner.append(node(p))
                    P = np.array([pts[c] for c in corner])
                    nrm = np.cross(P[1] - P[0], P[2] - P[0])
                    out = np.zeros(3)
                    out[ax] = 1 if side > 0.5 else -1
                    quads.append(corner if nrm @ out > 0 else corner[::-1])
    xyz = np.array(pts)
    return {"xyz": xyz, "markers": {"BODY": quads}, "ffd_degree": list(deg), "ffd_nodes": np.arange(len(xyz)),
            "ffd_uvw": xyz.copy(), "ffd_corners": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1],
                                                            [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)}


def surface(m, directions=((0, 1, 0), (0, 0, 1))):
    dvs = ffd.dv_list(m["ffd_degree"], directions, {"i": [], "j": [], "k": []})
    return Surface(m, dvs, ["BODY"], []), dvs


def test_closest_bary_regions():
    A, B, C = np.array([[0., 0, 0]]), np.array([[1., 0, 0]]), np.array([[0., 1, 0]])
    for P, lam in (([0.2, 0.2, 1], [0.6, 0.2, 0.2]), ([-1, -1, 0], [1, 0, 0]), ([0.5, -1, 0], [0.5, 0.5, 0]),
                   ([1, 1, 0], [0, 0.5, 0.5]), ([3, -1, 0], [0, 1, 0])):
        assert np.allclose(closest_bary(np.array([P], float), A, B, C)[0], lam)


def test_distance_sign_and_ks_bounds():
    s, _ = surface(cube())
    c = Clearance(s, [[0.5, 0.5, 0.5], [0.3, 0.5, 0.5]], clearance=0.0, rho=100, R=1.0)
    q = c.forward(s.X0)[0]
    exact = np.array([0.3, 0.1])
    assert np.all(q <= exact + 1e-12) and np.all(q >= exact - c.L * np.log(200) / c.rho)


def test_prune_by_reach():
    s, _ = surface(cube())
    c = Clearance(s, [[0.5, 0.5, 0.5], [0.25, 0.5, 0.5]], clearance=0.0, R=0.1)
    assert list(c.idx) == [1]          # o centro (0.3 da pele) esta fora do alcance R=0.1


def test_point_outside_rejected():
    s, _ = surface(cube())
    with pytest.raises(SystemExit, match="outro lado"):
        Clearance(s, [[0.5, 0.5, 0.5], [0.9, 0.5, 0.5]], R=1.0)


def test_orientation_repaired():
    m = cube()
    s, _ = surface(m)
    ref = Clearance(s, [[0.3, 0.45, 0.55]], R=1.0).forward(s.X0)[0]
    flipped = dict(m)
    flipped["markers"] = {"BODY": [[q[0], q[3], q[2], q[1]] if i % 3 == 0 else q for i, q in enumerate(m["markers"]["BODY"])]}
    s2, _ = surface(flipped)
    tri, comp, nonman = orient(s2.tri)
    assert comp.max() == 0 and nonman == 0
    assert np.allclose(Clearance(s2, [[0.3, 0.45, 0.55]], R=1.0).forward(s2.X0)[0], ref)


@pytest.mark.parametrize("P", [[0.3, 0.45, 0.55], [0.26, 0.27, 0.5], [0.24, 0.24, 0.24]])   # face, aresta, vertice
def test_jacobian_vs_fd(P):
    s, dvs = surface(cube())
    c = Clearance(s, [P], clearance=0.01, rho=50, R=0.2)
    gs = GeometricSet(s, [c])
    rng = np.random.default_rng(1)
    dv = 0.01 * rng.standard_normal(len(dvs))
    g, J = gs.constraints_and_jac(dv)
    h = 1e-7
    fd = np.array([(gs.constraints_and_jac(dv + h * e)[0] - gs.constraints_and_jac(dv - h * e)[0]) / (2 * h)
                   for e in np.eye(len(dvs))]).T
    assert np.abs(J - fd).max() < 1e-6 * max(1.0, np.abs(fd).max())
