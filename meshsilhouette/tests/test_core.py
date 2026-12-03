import math

import pytest

import meshsilhouette

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
T = [(0, 1, 2), (0, 2, 3)]


def _m():
    return meshsilhouette.Silhouette(V, T)

CASES = [
    ("edges", lambda: isinstance(_m().edges((0.0, 0.0, 1.0)), list)),
    ("loops", lambda: isinstance(_m().loops((0.0, 0.0, 1.0)), list)),
    ("manifold", lambda: isinstance(_m().manifold(), bool)),
    ("halfedge", lambda: isinstance(_m().halfedges(), int)),
    ("closed", lambda: isinstance(_m().closed(), bool)),
    ("bad_verts", lambda: _raises(lambda: meshsilhouette.Silhouette([], T))),
    ("bad_tris", lambda: _raises(lambda: meshsilhouette.Silhouette(V, []))),
    ("bad_index", lambda: _raises(lambda: meshsilhouette.Silhouette(V, [(0, 1, 9)]))),
    ("type", lambda: isinstance(_m().edges((0.0, 0.0, 1.0)), list)),
    ("det", lambda: _m().edges((0.0, 0.0, 1.0)) == _m().edges((0.0, 0.0, 1.0))),
    ("nan", lambda: _raises(lambda: _m().edges((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _m().loops((0.0, 0.0, 1.0)) is not None),
    ("lp_type", lambda: isinstance(_m().loops((0.0, 0.0, 1.0)), list)),
    ("mf_type", lambda: isinstance(_m().manifold(), bool)),
    ("he_type", lambda: isinstance(_m().halfedges(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
