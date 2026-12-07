"""Testes da parte Python (sem SU2): FFD, Menger 3D, RAD vs diferencas finitas, invariancia, M6."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import ffd
from su2opt.constraints import geometric as geom_rad
from su2opt.constraints.geometric import GeometricSet, LERadius, Surface, Thickness, Volume

M6 = os.path.join(os.path.dirname(__file__), "..", "cases", "oneram6_euler", "ref_mesh_ONERAM6_inv_FFD.su2")
UNIT = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)


def trilinear(C, uvw):
    u, v, w = (uvw[:, i:i + 1] for i in range(3))
    wts = [(1-u)*(1-v)*(1-w), u*(1-v)*(1-w), u*v*(1-w), (1-u)*v*(1-w), (1-u)*(1-v)*w, u*(1-v)*w, u*v*w, (1-u)*v*w]
    return sum(wt * C[i] for i, wt in enumerate(wts))


def synthetic(R=np.eye(3), shift=np.zeros(3), deg=(6, 4, 1), n=33, nv=13):
    """Asa sintetica (NACA 0012 em (u,w), afinando a zero na ponta), quads, caixa trapezoidal girada."""
    C = UNIT * [1.0, 2.0, 0.3] + [0, 0, -0.15]
    C[[2, 6], 0] += 0.4; C[[3, 7], 0] += 0.4               # enflechamento
    C = C @ R.T + shift
    s = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    th = 0.6 * (0.2969*np.sqrt(s) - 0.126*s - 0.3516*s**2 + 0.2843*s**3 - 0.1036*s**4)
    loop_s = np.r_[s[::-1], s[1:-1]]                        # TE -> extradorso -> LE -> intradorso
    loop_t = np.r_[th[::-1], -th[1:-1]]
    vs = np.linspace(0, 0.8, nv)
    uvw = np.array([[0.1 + 0.8 * a, v, 0.5 + 0.4 * b * np.sqrt(max(1 - (v / 0.8)**2, 0))]
                    for v in vs for a, b in zip(loop_s, loop_t)])
    L = len(loop_s)
    quads = [[r*L + q, r*L + (q+1) % L, (r+1)*L + (q+1) % L, (r+1)*L + q] for r in range(nv - 1) for q in range(L)]
    I, J, K = deg
    lat = np.array([[i / I, j / J, k / K] for i in range(I+1) for j in range(J+1) for k in range(K+1)])
    return {"xyz": trilinear(C, uvw), "markers": {"WING": quads, "SYM": [list(range(L))]},
            "ffd_degree": list(deg), "ffd_cp": trilinear(C, lat).reshape(I+1, J+1, K+1, 3),
            "ffd_nodes": np.arange(len(uvw)), "ffd_uvw": uvw, "ffd_corners": C}


def geom(m, dvs, markers, sym, stations, xc, k_le=2):
    s = Surface(m, dvs, markers, sym)
    return GeometricSet(s, [Thickness(s, stations, xc), LERadius(s, stations, k_le=k_le), Volume(s)])


def make_geom(m, directions=((0, 0, 1),)):
    dvs = ffd.dv_list(m["ffd_degree"], directions, ffd.auto_fixed_layers(m))
    return geom(m, dvs, ["WING"], ["SYM"], (0.1, 0.4, 0.7), (0.05, 0.5)), dvs


def rot(a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])


def test_ffd_reproduces_m6_surface():
    m = ffd.read_su2(M6)
    I, J, K = m["ffd_degree"]
    u, v, w = m["ffd_uvw"].T
    B = np.einsum("pi,pj,pk->pijk", ffd.bernstein(I, u), ffd.bernstein(J, v), ffd.bernstein(K, w))
    assert np.abs(B.reshape(len(u), -1) @ m["ffd_cp"].reshape(-1, 3) - m["xyz"][m["ffd_nodes"]]).max() < 1e-12


def test_synthetic_ffd_consistent():
    m = synthetic(rot(0.3, 0.2))
    I, J, K = m["ffd_degree"]
    u, v, w = m["ffd_uvw"].T
    B = np.einsum("pi,pj,pk->pijk", ffd.bernstein(I, u), ffd.bernstein(J, v), ffd.bernstein(K, w))
    assert np.abs(B.reshape(len(u), -1) @ m["ffd_cp"].reshape(-1, 3) - m["xyz"]).max() < 1e-12


def test_auto_fixed_layers():
    assert ffd.auto_fixed_layers(synthetic()) == {"i": [], "j": [0], "k": []}


def test_menger_circle_3d():
    R, rr = rot(0.7, 1.1), 0.37
    P = np.array([[rr * np.cos(a), rr * np.sin(a), 0] for a in (0.1, 1.3, 2.9)]) @ R.T + [1, 2, 3]
    assert np.isclose(geom_rad.menger(P)[0], rr)


def test_menger_naca0012():
    zt = lambda x: 0.6 * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    P = np.array([[1e-5, 0, zt(1e-5)], [0, 0, 0], [1e-5, 0, -zt(1e-5)]])
    assert abs(geom_rad.menger(P)[0] / (1.1019 * 0.12**2) - 1) < 0.02


def test_rigid_motion_invariance():
    g0, _ = make_geom(synthetic())
    g1, _ = make_geom(synthetic(rot(0.4, -0.3), np.array([3.0, -1.0, 2.0])))
    assert np.allclose(g0.q0, g1.q0, rtol=1e-10)


@pytest.mark.parametrize("directions", [((0, 0, 1),), ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
def test_rad_vs_fd(directions):
    g, dvs = make_geom(synthetic(rot(0.3, 0.2)), directions)
    rng = np.random.default_rng(1)
    dv = 2e-3 * rng.standard_normal(len(dvs))
    _, J = g.constraints_and_jac(dv)
    h = 1e-6
    for k in rng.choice(len(dvs), 8, replace=False):
        e = np.zeros_like(dv); e[k] = h
        fd = (g.constraints_and_jac(dv + e)[0] - g.constraints_and_jac(dv - e)[0]) / (2 * h)
        assert np.allclose(J[:, k], fd, rtol=1e-5, atol=1e-7)


def test_dot_product():
    g, dvs = make_geom(synthetic(rot(0.3, 0.2)), ((1, 0, 0), (0, 0, 1)))
    rng = np.random.default_rng(2)
    q, st = g.quantities(1e-3 * rng.standard_normal(len(dvs)))
    u, w = rng.standard_normal(len(dvs)), rng.standard_normal(len(q))
    J = g.reverse(st, np.eye(len(q)))
    assert np.isclose(w @ (J @ u), u @ g.reverse(st, w[None])[0], rtol=1e-12)


def test_m6_volume_regression():
    m = ffd.read_su2(M6)
    dvs = ffd.dv_list(m["ffd_degree"], [(0, 0, 1)], ffd.auto_fixed_layers(m))
    g = geom(m, dvs, ["UPPER_SIDE", "LOWER_SIDE", "TIP"], ["SYMMETRY_FACE"], (0.5,), (0.5,))
    assert np.isclose(g.q0[-1], 0.033300898380655974, rtol=1e-6)   # valor da versao anterior (area projetada)
