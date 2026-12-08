"""Leitura em fluxo da malha .su2 e cache da superficie (work/setup/mesh_ffd.su2.surf.npz)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from su2opt import ffd
from su2opt.param import Box, Param

M6 = os.path.join(os.path.dirname(__file__), "..", "cases", "oneram6_euler", "ref_mesh_ONERAM6_inv_FFD.su2")

MIXED = """NDIME= 3
NELEM= 1
10\t0\t1\t2\t4\t0
NPOIN= 6
0.0 0.0 0.0 0
1.0 0.0 0.0 1
1.0 1.0 0.0 2
0.0 1.0 0.0 3
0.5 0.5 1.0 4
0.5 0.5 -1.0 5
NMARK= 2
MARKER_TAG= BODY
MARKER_ELEMS= 3
9\t0\t1\t2\t3
5\t0\t1\t4
5\t1\t2\t4
MARKER_TAG= FAR
MARKER_ELEMS= 1
5\t0\t1\t5
"""


def test_mixed_tri_quad_marker(tmp_path):
    p = tmp_path / "m.su2"
    p.write_text(MIXED)
    m = ffd.read_su2(str(p))
    assert m["markers"]["BODY"] == [[0, 1, 2, 3], [0, 1, 4], [1, 2, 4]]
    assert ffd.flat(m["markers"]["BODY"]).tolist() == [0, 1, 2, 3, 0, 1, 4, 1, 2, 4]
    assert np.allclose(m["xyz"][4], [0.5, 0.5, 1.0])
    unit = [0, 0, -2, 2, 0, -2, 2, 2, -2, 0, 2, -2, 0, 0, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2]
    P = Param.from_boxes(m, [Box("A", np.array(unit, float) - 0.5, (1, 1, 1), "auto", [(0, 0, 1)])], ["BODY"])
    assert len(P.nodes) == 5


def test_cache_roundtrip_and_invalidation(tmp_path):
    p = tmp_path / "m.su2"
    p.write_text(MIXED)
    a = ffd.read_su2(str(p), cache=True)
    assert os.path.exists(str(p) + ".surf.npz")
    b = ffd.read_su2(str(p), cache=True)
    assert a["markers"] == b["markers"] and np.array_equal(a["xyz"], b["xyz"])
    time.sleep(0.01)
    p.write_text(MIXED.replace("0.5 0.5 1.0 4", "0.5 0.5 2.0 4"))   # malha regravada -> releitura
    c = ffd.read_su2(str(p), cache=True)
    assert np.allclose(c["xyz"][4], [0.5, 0.5, 2.0])


def test_cache_su2_ffd_block_same_as_parse(tmp_path):
    if not os.path.exists(M6):
        import pytest
        pytest.skip("malha M6 com FFD ausente")
    dst = tmp_path / "m6.su2"
    os.symlink(os.path.abspath(M6), dst)
    a = ffd.read_su2(str(dst))
    ffd.read_su2(str(dst), cache=True)
    b = ffd.read_su2(str(dst), cache=True)
    assert set(a) == set(b) and a["markers"] == b["markers"] and a["ffd_tag"] == b["ffd_tag"]
    for k in ("xyz", "ffd_nodes", "ffd_uvw", "ffd_corners", "ffd_cp", "ffd_degree"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
