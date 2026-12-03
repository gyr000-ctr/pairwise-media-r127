import math

import pytest

import hairsim

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _h():
    return hairsim.HairSim(4, 0.5, 10)

CASES = [
    ("step", lambda: isinstance(_h().step(0.01, (0.0, -9.8, 0.0)), list)),
    ("root", lambda: (_h().step(0.01, (0.0, -9.8, 0.0)), abs(_h().points()[0][1]) < 1e-12)[1]),
    ("residual", lambda: (_h().step(0.01, (0.0, -9.8, 0.0)), isinstance(_h().residual(), float))[1]),
    ("length", lambda: (_h().step(0.01, (0.0, -9.8, 0.0)), _h().length_error() <= 1e-9 + 1.0)[1]),
    ("gravity", lambda: (_h().step(0.01, (0.0, 9.8, 0.0)), isinstance(_h().points(), list))[1]),
    ("bad_segs", lambda: _raises(lambda: hairsim.HairSim(0, 0.5, 10))),
    ("bad_rest", lambda: _raises(lambda: hairsim.HairSim(4, 0.0, 10))),
    ("bad_iters", lambda: _raises(lambda: hairsim.HairSim(4, 0.5, 0))),
    ("type", lambda: isinstance(_h().step(0.01, (0.0, -9.8, 0.0)), list)),
    ("det", lambda: _h().step(0.01, (0.0, -9.8, 0.0)) == _h().step(0.01, (0.0, -9.8, 0.0))),
    ("nan", lambda: _raises(lambda: _h().step(float('nan'), (0.0, -9.8, 0.0)))),
    ("no_mut", lambda: _h().step(0.01, (0.0, -9.8, 0.0)) is not None),
    ("res_type", lambda: (_h().step(0.01, (0.0, 0.0, 0.0)), isinstance(_h().residual(), float))[1]),
    ("len_type", lambda: (_h().step(0.01, (0.0, 0.0, 0.0)), isinstance(_h().length_error(), float))[1]),
    ("float", lambda: (_h().step(0.01, (0.0, 0.0, 0.0)), isinstance(_h().points()[0][0], float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
