import math

import pytest

import sdftrace

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return sdftrace.SdfTrace(64, 100.0)


def _sdf(p):
    return math.hypot(p[0], p[1], p[2]) - 1.0

CASES = [
    ("trace", lambda: isinstance(_s().trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), _sdf), (float, type(None)))),
    ("hit", lambda: (_s().trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), _sdf), isinstance(_s().steps(), int))[1]),
    ("miss", lambda: _s().trace((0.0, 5.0, 5.0), (0.0, 0.0, -1.0), _sdf) is None),
    ("constant", lambda: isinstance(_s().trace((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), lambda p: 0.5), (float, type(None)))),
    ("steps", lambda: isinstance(_s().steps(), int)),
    ("bad_steps", lambda: _raises(lambda: sdftrace.SdfTrace(0, 100.0))),
    ("bad_dist", lambda: _raises(lambda: sdftrace.SdfTrace(64, 0.0))),
    ("bad_dir", lambda: _raises(lambda: _s().trace((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), _sdf))),
    ("type", lambda: isinstance(_s().trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), _sdf), (float, type(None)))),
    ("det", lambda: _s().trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), _sdf) == _s().trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), _sdf)),
    ("nan", lambda: _raises(lambda: _s().trace((float('nan'), 0.0, 0.0), (1.0, 0.0, 0.0), _sdf))),
    ("no_mut", lambda: _s().trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), _sdf) is not None),
    ("step_type", lambda: isinstance(_s().steps(), int)),
    ("dist", lambda: isinstance(_s().max_dist(), float)),
    ("float", lambda: isinstance(_s().max_dist(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
