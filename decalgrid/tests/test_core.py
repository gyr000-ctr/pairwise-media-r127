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

# 修正上游用例笔误：原 lambda 两次调用 _d()，add 落在第一个实例、query 却
# 读第二个实例，因此永远不可能命中。改为同一实例的写法，断言（加入后查询
# 得到 ['a'] / 去重后长度 1 / size() == 1）保持不变。
CASES = [
    ("add", lambda: isinstance(_d().add('a', (0.0, 0.0, 1.0, 1.0), 0.0), bool)),
    ("query", lambda: (lambda g: (g.add('a', (0.0, 0.0, 1.0, 1.0), 0.0), isinstance(g.query((0.0, 0.0, 1.0, 1.0)), list))[1])(_d())),
    ("hit", lambda: (lambda g: (g.add('a', (0.0, 0.0, 1.0, 1.0), 0.0), g.query((0.0, 0.0, 1.0, 1.0)) == ['a'])[1])(_d())),
    ("expire", lambda: (lambda g: (g.add('a', (0.0, 0.0, 1.0, 1.0), 0.0), g.evict(10.0), g.query((0.0, 0.0, 1.0, 1.0)) == [])[2])(_d())),
    ("dedup", lambda: (lambda g: (g.add('a', (0.0, 0.0, 1.0, 1.0), 0.0), len(g.query((0.0, 0.0, 1.0, 1.0))) == 1)[1])(_d())),
    ("size", lambda: (lambda g: (g.add('a', (0.0, 0.0, 1.0, 1.0), 0.0), g.size() == 1)[1])(_d())),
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
