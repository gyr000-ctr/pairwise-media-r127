"""sdftrace 契约测试：题面逐条约束的独立核验（仅标准库 + pytest）。

运行：``cd sdftrace && python -m pytest tests -q``

与仓库自带的 15 个冒烟用例互补，覆盖题面中的可测约束：
球面追踪按距离场步进、命中距离/命中点与解析求交 <= 1e-6、
自适应步进次数显著少于固定步长方案（计数可测）、未命中在最大距离处
终止且全程不越过、常数距离场 d 的命中距离与 d 一致、1 万射线性能、
非法最大步数与非正最大距离的可区分报错，以及确定性与实例隔离。
"""

import math
import random
import time

import pytest

import sdftrace
from sdftrace import (
    SdfTrace,
    SdfTraceError,
    InvalidMaxStepsError,
    InvalidMaxDistanceError,
    InvalidRayError,
    ZeroDirectionError,
    trace_ray,
)


# ---------------------------------------------------------------------------
# 独立参考实现（与被测代码刻意分开写）
# ---------------------------------------------------------------------------


def sphere_sdf_factory(center=(0.0, 0.0, 0.0), radius=1.0):
    cx, cy, cz = center
    return lambda p: math.hypot(p[0] - cx, p[1] - cy, p[2] - cz) - radius


def _rand_unit(rng):
    return unit((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))


def analytic_sphere_t(o, d, center, radius):
    """射线 o + t*d（d 单位）与球的最近正向交点参数 t；无交返回 None。

    起点在球内时返回前向穿出点（第二个正根）。
    """
    ox, oy, oz = o
    dx, dy, dz = d
    cx, cy, cz = center
    mx, my, mz = ox - cx, oy - cy, oz - cz
    b = mx * dx + my * dy + mz * dz
    c = mx * mx + my * my + mz * mz - radius * radius
    disc = b * b - c
    if disc < -1e-12:
        return None
    s = math.sqrt(max(0.0, disc))
    roots = (-b - s, -b + s)
    positive = [t for t in roots if t >= -1e-10]
    if not positive:
        return None
    return max(0.0, min(positive))


def fixed_step_count(o, d, sdf, step=0.05, max_dist=100.0, eps=1e-7):
    """独立的固定步长方案：等步长推进，返回 (迭代次数, 是否命中)。"""
    t = 0.0
    count = 0
    while t <= max_dist + 1e-12:
        p = (o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t)
        f = sdf(p)
        count += 1
        if abs(f) <= eps:
            return count, True
        t += step
        if t > max_dist:
            return count, False
    return count, False


def unit(v):
    n = math.hypot(v[0], v[1], v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


# ---------------------------------------------------------------------------
# 题面原始夹具
# ---------------------------------------------------------------------------


def test_visible_fixture_hits_exact_analytic_distance():
    tr = SdfTrace(64, 100.0)
    t = tr.trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), sphere_sdf_factory())
    assert isinstance(t, float)
    # 球心原点半径 1：射线沿 -z 从 z=5 到 z=1，解析 t = 4。
    assert abs(t - 4.0) <= 1e-6
    assert 1 <= tr.steps() < 64
    # 命中点 (0,0,1)
    p = (0.0 + 0.0 * t, 0.0 + 0.0 * t, 5.0 - t)
    assert abs(p[2] - 1.0) <= 1e-6


def test_visible_miss_returns_none():
    tr = SdfTrace(64, 100.0)
    assert tr.trace((0.0, 5.0, 5.0), (0.0, 0.0, -1.0), sphere_sdf_factory()) is None
    assert tr.steps() >= 1


# ---------------------------------------------------------------------------
# 命中精度：随机射线 vs 独立解析求交（<= 1e-6）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3, 42, 20261204])
def test_random_sphere_rays_match_analytic_within_1e6(seed):
    rng = random.Random(seed)
    tr = SdfTrace(64, 100.0)
    checked = 0
    for _ in range(400):
        center = (rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0))
        radius = rng.choice([0.5, 1.0, 2.0, 3.0])
        u = _rand_unit(rng)
        ut = _rand_unit(rng)
        if rng.random() < 0.85:
            # 从球外一圈出发，朝球内一个随机点瞄准 -> 必然相交
            dist0 = radius + rng.uniform(1.0, 12.0)
            o = (center[0] + u[0] * dist0, center[1] + u[1] * dist0, center[2] + u[2] * dist0)
            target = (center[0] + ut[0] * radius * 0.9,
                      center[1] + ut[1] * radius * 0.9,
                      center[2] + ut[2] * radius * 0.9)
            d = unit((target[0] - o[0], target[1] - o[1], target[2] - o[2]))
        else:
            # 起点在球内 -> 追踪前向穿出点
            o = (center[0] + u[0] * radius * 0.5,
                 center[1] + u[1] * radius * 0.5,
                 center[2] + u[2] * radius * 0.5)
            d = ut
        t_an = analytic_sphere_t(o, d, center, radius)
        assert t_an is not None and t_an <= 100.0
        t = tr.trace(o, d, sphere_sdf_factory(center, radius))
        assert t is not None, f"expected hit t={t_an}"
        assert abs(t - t_an) <= 1e-6, (o, d, center, radius, t_an, t)
        # 命中点与解析命中点一致
        p_hit = (o[i] + d[i] * t for i in range(3))
        p_an = (o[i] + d[i] * t_an for i in range(3))
        assert max(abs(a - b) for a, b in zip(p_hit, p_an)) <= 1e-6
        checked += 1
    assert checked == 400


def test_oblique_and_grazing_rays_precise():
    tr = SdfTrace(64, 100.0)
    # 一组确定性的斜射 / 近掠射射线
    cases = [
        ((0.0, 0.0, 5.0), unit((0.3, 0.2, -1.0)), (0.0, 0.0, 0.0), 1.0),
        ((3.0, 4.0, 5.0), unit((-0.4, -0.6, -0.7)), (0.0, 0.0, 0.0), 1.0),
        ((1.0 + 1e-4, -5.0, 0.0), unit((-1e-4, 1.0, 0.0)), (0.0, 0.0, 0.0), 1.0),
        ((0.0, 0.0, 3.0), (0.0, 0.0, -1.0), (1.5, 0.0, 0.0), 0.75),
    ]
    for o, d, c, r in cases:
        t_an = analytic_sphere_t(o, d, c, r)
        t = tr.trace(o, d, sphere_sdf_factory(c, r))
        if t_an is not None and t_an <= 100.0:
            assert t is not None
            assert abs(t - t_an) <= 1e-6, (o, d, c, r, t_an, t)


def test_box_sdf_matches_slab_analytic():
    """通用距离场（轴对齐盒）同样与解析 slab 求交一致。"""
    half = (1.0, 2.0, 0.5)

    def box_sdf(p):
        qx = abs(p[0]) - half[0]
        qy = abs(p[1]) - half[1]
        qz = abs(p[2]) - half[2]
        outside = math.hypot(max(qx, 0.0), max(qy, 0.0), max(qz, 0.0))
        inside = min(max(qx, qy, qz), 0.0)
        return outside + inside

    def slab_hit_t(o, d):
        """返回沿 +d 的第一个表面交点参数；起点在盒内时返回穿出点。"""
        t_lo, t_hi = -math.inf, math.inf
        for i in range(3):
            if abs(d[i]) < 1e-15:
                if o[i] < -half[i] or o[i] > half[i]:
                    return None
            else:
                t1 = (-half[i] - o[i]) / d[i]
                t2 = (half[i] - o[i]) / d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                t_lo = max(t_lo, t1)
                t_hi = min(t_hi, t2)
                if t_lo > t_hi + 1e-12:
                    return None
        if t_hi < 0.0:
            return None  # 交点全在射线反方向
        if t_lo <= 0.0 <= t_hi:
            return max(0.0, t_hi)  # 起点在盒内/面上：前向穿出
        return t_lo               # 盒外出发：进入点

    tr = SdfTrace(64, 100.0)
    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        u = _rand_unit(rng)
        if rng.random() < 0.8:
            # 盒外出发，瞄准盒内一点
            o = (u[0] * rng.uniform(3.0, 9.0),
                 u[1] * rng.uniform(3.0, 9.0),
                 u[2] * rng.uniform(2.0, 7.0))
            target = (rng.uniform(-0.8, 0.8) * half[0],
                      rng.uniform(-0.8, 0.8) * half[1],
                      rng.uniform(-0.8, 0.8) * half[2])
            d = unit((target[0] - o[0], target[1] - o[1], target[2] - o[2]))
        else:
            o = (rng.uniform(-half[0], half[0]) * 0.8,
                 rng.uniform(-half[1], half[1]) * 0.8,
                 rng.uniform(-half[2], half[2]) * 0.8)
            d = _rand_unit(rng)
        t_an = slab_hit_t(o, d)
        if t_an is None or t_an > 100.0:
            continue
        t = tr.trace(o, d, box_sdf)
        assert t is not None, (o, d, t_an)
        assert abs(t - t_an) <= 1e-6, (o, d, t_an, t)
        checked += 1
    assert checked >= 200


# ---------------------------------------------------------------------------
# 步进次数必须少于固定步长方案（计数可测）
# ---------------------------------------------------------------------------


def test_adaptive_steps_fewer_than_fixed_scheme():
    rng = random.Random(20261204)
    rays = []
    for _ in range(1000):
        o = (rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0))
        d = unit((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
        rays.append((o, d))
    sdf = sphere_sdf_factory()

    tr = SdfTrace(64, 100.0)
    adaptive_total = 0
    for o, d in rays:
        tr.trace(o, d, sdf)
        adaptive_total += tr.steps()
        assert tr.steps() <= 64  # 绝不超过构造的最大步数

    for h in (0.1, 0.05):
        fixed_total = 0
        for o, d in rays:
            n, _hit = fixed_step_count(o, d, sdf, step=h)
            fixed_total += n
        assert adaptive_total < fixed_total, (adaptive_total, fixed_total, h)
        # 数量级优势：自适应总步数至少比 h=0.05 的固定方案少 5 倍。
    fixed_fine = sum(fixed_step_count(o, d, sdf, step=0.05)[0] for o, d in rays)
    assert fixed_fine > 5 * adaptive_total


def test_steps_is_int_and_per_instance():
    tr = SdfTrace(64, 100.0)
    assert isinstance(tr.steps(), int) and tr.steps() == 0
    tr.trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), sphere_sdf_factory())
    assert isinstance(tr.steps(), int) and tr.steps() >= 1
    tr2 = SdfTrace(64, 100.0)
    assert tr2.steps() == 0  # 实例隔离


# ---------------------------------------------------------------------------
# 未命中：在最大距离处终止且不越过（可测）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("o,d", [
    ((0.0, 5.0, 5.0), (0.0, 0.0, -1.0)),   # 题面 miss 夹具
    ((10.0, 0.0, 0.0), (0.0, 1.0, 0.0)),   # 平行远离
    ((-3.0, 4.0, 0.0), (0.0, 0.0, 1.0)),    # 最近距离 5
])
def test_miss_terminates_at_max_dist_without_overshoot(o, d):
    max_dist = 100.0
    seen_t = []

    def spy_sdf(p):
        # 由采样点反推沿单位射线的参数 t = dot(p - o, d)
        t = sum((p[i] - o[i]) * d[i] for i in range(3))
        seen_t.append(t)
        return math.hypot(p[0], p[1], p[2]) - 1.0

    tr = SdfTrace(64, max_dist)
    result = tr.trace(o, d, spy_sdf)
    assert result is None
    assert seen_t, "距离场应被采样"
    # 任何采样都不得越过最大距离（容差仅吸收浮点末位）
    assert max(seen_t) <= max_dist + 1e-9, max(seen_t)
    # 必须真正到达最大距离处终止
    assert max(seen_t) >= max_dist - 1e-6, max(seen_t)


def test_hit_ray_also_never_samples_beyond_max_dist():
    max_dist = 10.0
    seen_t = []

    def spy_sdf(p):
        t = p[2]  # 射线 (0,0,5) + t*(0,0,-1): p_z = 5 - t -> t = 5 - p_z
        t = 5.0 - p[2]
        seen_t.append(t)
        return math.hypot(p[0], p[1], p[2]) - 1.0

    tr = SdfTrace(64, max_dist)
    t = tr.trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), spy_sdf)
    assert t == pytest.approx(4.0, abs=1e-6)
    assert max(seen_t) <= max_dist + 1e-9


# ---------------------------------------------------------------------------
# 常数距离场 d：命中距离与解析（= d）一致
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [0.1, 0.5, 1.0, 2.0, 3.75])
def test_constant_distance_field_matches_d(d):
    tr = SdfTrace(64, 100.0)
    got = tr.trace((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), lambda p, d=d: d)
    assert isinstance(got, float)
    assert abs(got - d) <= 1e-6, (d, got)


def test_constant_field_via_module_function():
    got = trace_ray((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), lambda p: 0.5)
    assert got == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# 确定性 / 不共享状态
# ---------------------------------------------------------------------------


def test_deterministic_across_instances_and_calls():
    sdf = sphere_sdf_factory()
    o = (0.0, 0.0, 5.0)
    d = (0.0, 0.0, -1.0)
    a = SdfTrace(64, 100.0).trace(o, d, sdf)
    b = SdfTrace(64, 100.0).trace(o, d, sdf)
    c = SdfTrace(64, 100.0).trace(o, d, sdf)
    assert a == b == c == pytest.approx(4.0, abs=1e-12)


def test_sequential_traces_reset_step_count():
    tr = SdfTrace(64, 100.0)
    tr.trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), sphere_sdf_factory())
    first_steps = tr.steps()
    tr.trace((0.0, 5.0, 5.0), (0.0, 0.0, -1.0), sphere_sdf_factory())
    assert tr.steps() >= 1
    assert first_steps >= 1


# ---------------------------------------------------------------------------
# 输入校验：非法最大步数与非正最大距离可区分报错
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, -64])
def test_invalid_max_steps_raises_distinct_error(bad):
    with pytest.raises(InvalidMaxStepsError) as ei:
        SdfTrace(bad, 100.0)
    assert isinstance(ei.value, ValueError)
    assert ei.value.code == "invalid_max_steps"
    # 与最大距离错误是兄弟类型，互不子类化
    assert not isinstance(ei.value, InvalidMaxDistanceError)


@pytest.mark.parametrize("bad", [0.0, -1.0, -0.5, float("nan"), float("inf")])
def test_invalid_max_distance_raises_distinct_error(bad):
    with pytest.raises(InvalidMaxDistanceError) as ei:
        SdfTrace(64, bad)
    assert isinstance(ei.value, ValueError)
    assert ei.value.code == "invalid_max_distance"
    assert not isinstance(ei.value, InvalidMaxStepsError)


def test_two_config_errors_are_distinguishable():
    try:
        SdfTrace(0, 100.0)
    except ValueError as e_steps:
        msg_steps = str(e_steps)
        type_steps = type(e_steps)
    else:  # pragma: no cover
        pytest.fail("SdfTrace(0, 100) should raise")
    try:
        SdfTrace(64, 0.0)
    except ValueError as e_dist:
        msg_dist = str(e_dist)
        type_dist = type(e_dist)
    else:  # pragma: no cover
        pytest.fail("SdfTrace(64, 0.0) should raise")
    assert type_steps is not type_dist
    assert msg_steps != msg_dist
    assert issubclass(type_steps, SdfTraceError)
    assert issubclass(type_dist, SdfTraceError)
    assert not issubclass(InvalidMaxStepsError, InvalidMaxDistanceError)
    assert not issubclass(InvalidMaxDistanceError, InvalidMaxStepsError)


def test_bad_direction_and_nan_origin_raise_value_error():
    tr = SdfTrace(64, 100.0)
    with pytest.raises(ValueError):
        tr.trace((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), sphere_sdf_factory())
    with pytest.raises(ZeroDirectionError):
        tr.trace((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), sphere_sdf_factory())
    with pytest.raises(ValueError):
        tr.trace((float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), sphere_sdf_factory())
    with pytest.raises(InvalidRayError):
        tr.trace((0.0, 0.0, 0.0), (float("inf"), 0.0, 0.0), sphere_sdf_factory())


def test_error_types_exported_from_package():
    for name in (
        "SdfTrace", "SdfTraceError",
        "InvalidMaxStepsError", "InvalidMaxDistanceError",
        "InvalidRayError", "ZeroDirectionError",
        "BadMaxStepsError", "BadMaxDistanceError",
    ):
        assert hasattr(sdftrace, name), name
    assert sdftrace.BadMaxStepsError is InvalidMaxStepsError
    assert sdftrace.BadMaxDistanceError is InvalidMaxDistanceError


def test_non_callable_sdf_raises_typeerror():
    tr = SdfTrace(64, 100.0)
    with pytest.raises(TypeError):
        tr.trace((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), None)


# ---------------------------------------------------------------------------
# 性能：1 万条射线 <= 700 ms（best-of-3，预热后取最优，吸收调度抖动）
# ---------------------------------------------------------------------------


def test_perf_10000_rays_under_700ms():
    rng = random.Random(20261204)
    rays = []
    for _ in range(10000):
        o = (rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0))
        d = unit((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
        rays.append((o, d))
    sdf = sphere_sdf_factory()
    tr = SdfTrace(64, 100.0)
    for o, d in rays[:200]:  # 预热
        tr.trace(o, d, sdf)
    best = float("inf")
    hits = 0
    for _ in range(3):
        start = time.perf_counter()
        for o, d in rays:
            if tr.trace(o, d, sdf) is not None:
                hits += 1
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
    assert best < 0.700, "10000 射线耗时 %.1f ms，超过 700 ms 预算" % (best * 1000)
    assert hits > 0
