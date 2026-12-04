"""clothpin 契约测试：题面逐条可测约束的独立核验（仅标准库 + pytest）。

与基线自带的 15 个冒烟用例互补，覆盖题面中的硬约束：

* 约束图割点集合与「逐点删除 + 连通性统计」的独立暴力 oracle 逐点一致；
* 割点数随钉固点增加单调不减（约束图为固定拓扑，割点集合不随钉固改变）；
* 钉固点与割点在多步步进后相对初始构型位移严格为 0；
* 自由点构型满足全部长度约束（``residual`` 与独立复算的最大/总残差 <= 1e-9）；
* 确定性、实例隔离、返回类型与副本语义；
* 非法钉固索引与非法迭代数抛出互不相同、且都继承 ValueError 的异常类型；
* 1 万质点完整流程 best-of-3 耗时 < 700 ms。

本文件中的暴力 oracle 与残差复算都只通过公开 API（``constraints`` /
``points`` / ``cut_vertices``）读取数据，不依赖被测实现的内部函数。
"""

import math
import random
import time

import pytest

import clothpin
from clothpin import (
    ClothPin,
    ClothPinError,
    InvalidPinIndex,
    InvalidIterations,
    InvalidSize,
    InvalidStep,
)


# ---------------------------------------------------------------------------
# 独立参考 oracle
# ---------------------------------------------------------------------------

def brute_force_cut_vertices(n, constraints):
    """对约束图逐点删除，统计剩余图连通分量数；分量数增加的点即割点。"""
    adj = [[] for _ in range(n)]
    for i, j, _rest in constraints:
        adj[i].append(j)
        adj[j].append(i)

    def component_count(skip):
        seen = [False] * n
        count = 0
        for start in range(n):
            if start == skip or seen[start]:
                continue
            count += 1
            stack = [start]
            seen[start] = True
            while stack:
                v = stack.pop()
                for u in adj[v]:
                    if u == skip or seen[u]:
                        continue
                    seen[u] = True
                    stack.append(u)
        return count

    base = component_count(-1)
    cuts = []
    for v in range(n):
        if component_count(v) > base:
            cuts.append(v)
    return sorted(cuts)


def independent_residuals(points, constraints):
    """从公开点坐标与约束表独立复算最大边长误差与总长度误差。"""
    worst = 0.0
    total = 0.0
    for i, j, rest in constraints:
        length = math.dist(points[i], points[j])
        err = abs(length - rest)
        worst = max(worst, err)
        total += err
    return worst, total


# ---------------------------------------------------------------------------
# 割点：与暴力删点连通性测试一致
# ---------------------------------------------------------------------------

CUT_SHAPES = [
    (1, 1), (1, 2), (1, 3), (1, 5), (1, 8), (1, 12),
    (2, 2), (2, 3), (2, 5), (3, 3), (3, 5), (4, 4),
    (4, 6), (5, 5), (6, 4), (8, 8), (10, 3), (3, 10),
]


@pytest.mark.parametrize("w,h", CUT_SHAPES, ids=[f"{w}x{h}" for w, h in CUT_SHAPES])
def test_cut_vertices_match_bruteforce(w, h):
    c = ClothPin(w, h, 10)
    expected = brute_force_cut_vertices(w * h, c.constraints())
    assert c.cut_vertices() == expected
    assert isinstance(c.cut_vertices(), list)
    assert all(isinstance(v, int) for v in c.cut_vertices())


@pytest.mark.parametrize("w,h,pins", [
    (4, 4, [0]),
    (4, 4, [0, 3]),
    (4, 4, [0, 15]),
    (6, 4, [0, 5, 18, 23]),
    (1, 8, [0]),
    (1, 8, [3]),
    (3, 3, [0, 4, 8]),
])
def test_cut_set_unchanged_by_pins_and_still_matches_oracle(w, h, pins):
    c = ClothPin(w, h, 10)
    expected = brute_force_cut_vertices(w * h, c.constraints())
    for p in pins:
        assert c.pin(p) is True
    assert c.cut_vertices() == expected
    # 返回的是副本：调用方修改返回列表不影响后续结果。
    got = c.cut_vertices()
    got.append(-1)
    assert c.cut_vertices() == expected


def test_cut_vertices_random_shapes_and_pins():
    rng = random.Random(20261204)
    for _ in range(15):
        w = rng.randint(1, 9)
        h = rng.randint(1, 9)
        c = ClothPin(w, h, rng.choice([1, 3, 10, 30]))
        expected = brute_force_cut_vertices(w * h, c.constraints())
        for _ in range(rng.randint(0, 6)):
            c.pin(rng.randrange(w * h))
        assert c.cut_vertices() == expected


# ---------------------------------------------------------------------------
# 割点数随钉固点增加单调不减
# ---------------------------------------------------------------------------

MONO_SEQUENCES = [
    (4, 4, list(range(16))),
    (6, 6, list(range(36))),
    (1, 5, list(range(5))),
    (5, 1, list(range(5))),
    (3, 3, [0, 4, 8, 1, 7, 3, 5, 2, 6]),
    (8, 8, [0, 7, 56, 63, 28, 35]),
]


@pytest.mark.parametrize("w,h,sequence", MONO_SEQUENCES,
                         ids=[f"{w}x{h}-{len(s)}pins" for w, h, s in MONO_SEQUENCES])
def test_cut_count_monotone_non_decreasing_with_pins(w, h, sequence):
    c = ClothPin(w, h, 10)
    counts = [c.cut_count()]
    for idx in sequence:
        c.pin(idx)
        counts.append(c.cut_count())
    assert all(b >= a for a, b in zip(counts, counts[1:])), counts


def test_visible_fixture_cut_count_constant_zero():
    # 题面冒烟夹具 ClothPin(4,4,10) 上逐点钉固，割点数恒为 0（单调不减）。
    c = ClothPin(4, 4, 10)
    for i in range(16):
        c.pin(i)
        assert c.cut_vertices() == []


# ---------------------------------------------------------------------------
# 钉固点 / 割点位移严格为 0
# ---------------------------------------------------------------------------

PIN_ZERO_CASES = [
    (4, 4, [0]),
    (4, 4, [0, 3]),
    (4, 4, [0, 15]),
    (4, 4, [5]),
    (8, 8, [0, 63]),
    (1, 8, [0]),
    (1, 8, [3]),
    (3, 3, [0, 4, 8]),
]


@pytest.mark.parametrize("w,h,pins", PIN_ZERO_CASES,
                         ids=[f"{w}x{h}-p{'-'.join(map(str, p))}" for w, h, p in PIN_ZERO_CASES])
def test_pinned_points_have_zero_displacement(w, h, pins):
    c = ClothPin(w, h, 10)
    for p in pins:
        c.pin(p)
    initial = c.points()
    previous = initial
    for _ in range(10):
        current = c.step(0.01)
        for p in pins:
            assert math.dist(current[p], initial[p]) == 0.0
            assert math.dist(current[p], previous[p]) == 0.0
        previous = current
    # 逐点可测：钉固点坐标与构造初始值完全一致。
    for p in pins:
        assert c.points()[p] == initial[p]


@pytest.mark.parametrize("w,h,pins", [(1, 8, [0]), (1, 10, []), (1, 10, [5])])
def test_cut_vertices_do_not_participate_in_free_displacement(w, h, pins):
    c = ClothPin(w, h, 10)
    for p in pins:
        c.pin(p)
    cuts = c.cut_vertices()
    assert cuts  # 这些形状确实存在割点
    initial = c.points()
    for _ in range(5):
        current = c.step(0.01)
        for v in cuts:
            assert current[v] == initial[v]


# ---------------------------------------------------------------------------
# 自由点长度约束残差 <= 1e-9
# ---------------------------------------------------------------------------

RESIDUAL_CASES = [
    # w, h, pins, iters, steps
    (4, 4, [0], 10, 1),
    (4, 4, [0, 3], 10, 1),   # 题面冒烟 cut 夹具
    (4, 4, [0, 15], 10, 1),
    (4, 4, [5], 10, 1),
    (4, 4, [0, 1, 2, 3], 10, 1),
    (4, 4, [0], 10, 5),
    (4, 4, [0, 3], 10, 8),
    (4, 4, [0], 1, 1),       # 名义迭代数为 1 仍靠收敛抛光达标
    (4, 4, [0, 3], 1, 1),
    (6, 6, [0], 10, 1),
    (6, 6, [0, 5, 30, 35], 10, 2),
    (8, 8, [0], 10, 1),
    (10, 10, [0, 9], 10, 1),
    (1, 8, [0], 10, 1),
    (1, 8, [], 10, 1),
    (3, 3, [0, 8], 20, 1),
]


@pytest.mark.parametrize("w,h,pins,iters,steps", RESIDUAL_CASES,
                         ids=[f"{w}x{h}-p{len(pins)}-it{iters}-s{steps}"
                              for w, h, pins, iters, steps in RESIDUAL_CASES])
def test_free_points_satisfy_length_constraints(w, h, pins, iters, steps):
    c = ClothPin(w, h, iters)
    for p in pins:
        c.pin(p)
    constraints = c.constraints()
    max_err = total_err = 0.0
    for _ in range(steps):
        points = c.step(0.01)
        assert isinstance(c.residual(), float)
        cached = c.residual()
        max_err, total_err = independent_residuals(points, constraints)
        assert cached <= 1e-9
        assert max_err <= 1e-9
    # 总长度约束（所有违约量之和）同样在题面容差内。
    assert total_err <= 1e-9, f"total length residual {total_err:.3e}"
    assert c.length_error() <= 1e-9
    assert c.total_length_error() <= 1e-9


def test_residual_on_fresh_instance_is_zero_float():
    c = ClothPin(4, 4, 10)
    assert c.residual() == 0.0
    assert isinstance(c.residual(), float)
    assert c.total_length_error() == 0.0


# ---------------------------------------------------------------------------
# 确定性、类型、副本语义
# ---------------------------------------------------------------------------

def test_deterministic_across_instances():
    a = ClothPin(4, 4, 10)
    assert a.pin(0) is True
    ra = a.step(0.01)
    b = ClothPin(4, 4, 10)
    assert b.pin(0) is True
    rb = b.step(0.01)
    assert ra == rb


def test_step_returns_list_of_float_lists():
    c = ClothPin(4, 4, 10)
    c.pin(0)
    result = c.step(0.01)
    assert isinstance(result, list)
    assert len(result) == 16
    assert all(isinstance(p, list) for p in result)
    assert all(isinstance(v, float) for p in result for v in p)
    assert result is c.points() or result == c.points()


def test_points_returned_copy_does_not_alias_state():
    c = ClothPin(4, 4, 10)
    p1 = c.points()
    p1[0][0] = 12345.0
    assert c.points()[0][0] == 0.0


def test_pin_semantics():
    c = ClothPin(4, 4, 10)
    assert c.pin(0) is True
    assert c.pin(0) is False
    assert c.pins() == [0]


def test_constraint_graph_accessors():
    c = ClothPin(4, 4, 10)
    edges = c.edges()
    constraints = c.constraints()
    assert len(edges) == len(constraints)
    # 4x4：结构边 2*4*3 = 24，剪切对角线 2*3*3 = 18，共 42。
    assert len(edges) == 42
    assert all(isinstance(e, tuple) and len(e) == 2 for e in edges)
    rests = {round(r, 9) for _, _, r in constraints}
    assert rests == {1.0, round(math.sqrt(2.0), 9)}


# ---------------------------------------------------------------------------
# 非法输入：可区分报错
# ---------------------------------------------------------------------------

def test_invalid_pin_index_raises_distinct_value_error_subclass():
    c = ClothPin(4, 4, 10)
    with pytest.raises(InvalidPinIndex) as ei:
        c.pin(99)
    assert isinstance(ei.value, ValueError)
    with pytest.raises(InvalidPinIndex):
        c.pin(-1)
    with pytest.raises(InvalidPinIndex):
        c.pin(1.5)


def test_invalid_iterations_raises_distinct_value_error_subclass():
    with pytest.raises(InvalidIterations) as ei:
        ClothPin(4, 4, 0)
    assert isinstance(ei.value, ValueError)
    with pytest.raises(InvalidIterations):
        ClothPin(4, 4, -2)
    with pytest.raises(InvalidIterations):
        ClothPin(4, 4, 1.5)


def test_invalid_size_raises():
    with pytest.raises(InvalidSize):
        ClothPin(0, 4, 10)
    with pytest.raises(InvalidSize):
        ClothPin(4, -1, 10)
    with pytest.raises(InvalidSize):
        ClothPin(True, 4, 10)


def test_nan_and_inf_dt_raise_value_error():
    c = ClothPin(4, 4, 10)
    with pytest.raises(InvalidStep):
        c.step(float("nan"))
    with pytest.raises(ValueError):
        c.step(float("inf"))


def test_pin_and_iteration_errors_are_distinguishable_types():
    pin_err = None
    iter_err = None
    try:
        ClothPin(4, 4, 10).pin(99)
    except ClothPinError as e:
        pin_err = e
    try:
        ClothPin(4, 4, 0)
    except ClothPinError as e:
        iter_err = e
    assert pin_err is not None and iter_err is not None
    assert type(pin_err) is not type(iter_err)
    assert "索引" in str(pin_err)
    assert "迭代" in str(iter_err)


def test_error_aliases_exported():
    for name in ("ClothPinError", "InvalidPinIndexError", "PinIndexError",
                 "InvalidIterationCount", "InvalidIterationCountError",
                 "InvalidDimensions", "InvalidGridSize", "InvalidTimeStep",
                 "InvalidDt"):
        assert hasattr(clothpin, name)


def test_visible_smoke_error_contract():
    # 与 tests/test_core.py 的 _raises(..., ValueError) 口径一致。
    def raises_value_error(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    assert raises_value_error(lambda: ClothPin(0, 4, 10))
    assert raises_value_error(lambda: ClothPin(4, 4, 0))
    assert raises_value_error(lambda: ClothPin(4, 4, 10).pin(99))
    assert raises_value_error(lambda: ClothPin(4, 4, 10).step(float("nan")))


# ---------------------------------------------------------------------------
# 性能：1 万质点 <= 700 ms（best-of-3，预热/取优吸收调度抖动）
# ---------------------------------------------------------------------------

def test_perf_10000_particles_under_700ms():
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        c = ClothPin(100, 100, 10)
        c.pin(0)
        c.pin(99)
        c.pin(9900)
        c.cut_vertices()
        c.step(0.01)
        timings.append(time.perf_counter() - start)
    best = min(timings)
    assert best < 0.700, f"10000 质点完整流程 best={best*1000:.1f} ms，超过 700 ms 预算"
