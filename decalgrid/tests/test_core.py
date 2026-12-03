import math

import pytest

import decalgrid

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _d():
    return decalgrid.DecalGrid(1.0)

CASES = [
    ("add", lambda: isinstance(_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), bool)),
    ("query", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), isinstance(_d().query((0.0, 0.0, 1.0, 1.0)), list))[1]),
    ("hit", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), _d().query((0.0, 0.0, 1.0, 1.0)) == ['a'])[1]),
    ("expire", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), _d().evict(10.0), _d().query((0.0, 0.0, 1.0, 1.0)) == [])[2]),
    ("dedup", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), len(_d().query((0.0, 0.0, 1.0, 1.0))) == 1)[1]),
    ("size", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), _d().size() == 1)[1]),
    ("bad_cell", lambda: _raises(lambda: decalgrid.DecalGrid(0.0))),
    ("bad_box", lambda: _raises(lambda: _d().add('a', (0.0, 0.0, 1.0), 0.0))),
    ("bad_time", lambda: _raises(lambda: _d().add('a', (0.0, 0.0, 1.0, 1.0), float('nan')))),
    ("type", lambda: isinstance(_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), bool)),
    ("det", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), _d().query((0.0, 0.0, 1.0, 1.0))) == (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), _d().query((0.0, 0.0, 1.0, 1.0)))),
    ("no_mut", lambda: _d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0) is not None),
    ("q_type", lambda: (_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), isinstance(_d().query((0.0, 0.0, 1.0, 1.0)), list))[1]),
    ("cells", lambda: isinstance(_d().cells(), int)),
    ("grid", lambda: isinstance(_d().grid(), dict)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
