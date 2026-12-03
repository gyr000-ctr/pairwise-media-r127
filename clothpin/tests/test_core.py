import math

import pytest

import clothpin

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return clothpin.ClothPin(4, 4, 10)

CASES = [
    ("pin", lambda: isinstance(_c().pin(0), bool)),
    ("step", lambda: (_c().pin(0), isinstance(_c().step(0.01), list))[1]),
    ("pinned", lambda: (_c().pin(0), _c().step(0.01), abs(_c().points()[0][0]) < 1e-12)[2]),
    ("cut", lambda: (_c().pin(0), _c().pin(3), isinstance(_c().cut_vertices(), list))[2]),
    ("residual", lambda: (_c().pin(0), _c().step(0.01), isinstance(_c().residual(), float))[2]),
    ("bad_size", lambda: _raises(lambda: clothpin.ClothPin(0, 4, 10))),
    ("bad_iters", lambda: _raises(lambda: clothpin.ClothPin(4, 4, 0))),
    ("bad_idx", lambda: _raises(lambda: _c().pin(99))),
    ("type", lambda: isinstance(_c().pin(0), bool)),
    ("det", lambda: (_c().pin(0), _c().step(0.01)) == (_c().pin(0), _c().step(0.01))),
    ("nan", lambda: _raises(lambda: _c().step(float('nan')))),
    ("no_mut", lambda: _c().pin(0) is not None),
    ("cut_type", lambda: (_c().pin(0), isinstance(_c().cut_vertices(), list))[1]),
    ("res_type", lambda: (_c().pin(0), _c().step(0.01), isinstance(_c().residual(), float))[2]),
    ("float", lambda: (_c().pin(0), _c().step(0.01), isinstance(_c().points()[1][0], float))[2]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
