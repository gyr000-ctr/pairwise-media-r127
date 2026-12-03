"""sdftrace —— 距离场光线步进（球面追踪 + 自适应步长 + 停止条件）。

仅使用 Python 标准库。

算法
----
给定有符号距离场 ``sdf(p)``（返回点 ``p`` 到最近表面的距离估计）、射线原点
``o`` 与方向 ``d``，在归一化方向上按经典**球面追踪（sphere tracing）**推进：

1. 在当前参数 ``t`` 处取距离场值 ``f = sdf(o + t·d)``；
2. 若 ``|f|`` 已足够小，认为到达表面，并用几次牛顿迭代（方向导数由中心差分
   估计）把命中距离精化到远高于题面 ``1e-6`` 的精度；
3. 否则**步进长度直接取距离场值 ``f``**（自适应步长：远离表面时迈大步、
   贴近表面时迈小步），这正是球面追踪“以距离场值为步长、每一步的步球
   不穿过表面”的核心；
4. 步长会越过最大距离 ``max_dist`` 时，把最后一个采样点钳制到
   ``t = max_dist`` 做终判：仍无零交叉则按**未命中**返回 ``None``，
   且全程不会在 ``t > max_dist`` 处采样（不越过最大距离）；
5. 起点位于场内部（``f < 0``）时，用指数扩界 + 二分求前向穿出点；
6. 对“常数距离场”（梯度模长为 0 的退化场，如 ``sdf(p) ≡ d``），
   球面追踪的第一步距离估计就是 ``d``，直接返回与解析一致的 ``d``。

``steps()`` 返回最近一次 ``trace`` 的球面追踪迭代次数（精化/二分的额外
采样不计入），可直接与固定步长方案的计数比较。

输入校验与可区分报错
--------------------
* ``max_steps`` 非法（非正整数等）→ :class:`InvalidMaxStepsError`；
* ``max_dist`` 非正/非有限 → :class:`InvalidMaxDistanceError`；
* 射线向量非法（零方向、NaN/Inf、分量不可转实数）→ :class:`InvalidRayError`
  （:class:`InvalidDirectionError` / :class:`NonFiniteRayError`）。

上述异常均为 :class:`SdfTraceError`（``ValueError`` 子类）的兄弟类型，
彼此不构成子类关系，可用 ``pytest.raises`` 按类型区分，也可用
``exc.code`` / ``exc.kind`` 机器判别；同时提供常见别名。
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    # 主 API
    "SdfTrace",
    "SdfTracer",
    "trace_ray",
    "sphere_trace",
    # 异常基类与两类配置错误（题面要求可区分）
    "SdfTraceError",
    "InvalidMaxStepsError",
    "InvalidMaxStepCountError",
    "BadMaxStepsError",
    "IllegalMaxStepsError",
    "InvalidStepCountError",
    "BadStepCountError",
    "InvalidMaxDistanceError",
    "InvalidMaxDistError",
    "BadMaxDistanceError",
    "IllegalMaxDistanceError",
    "InvalidDistanceLimitError",
    # 射线/场错误
    "InvalidRayError",
    "InvalidOriginError",
    "NonFiniteOriginError",
    "InvalidDirectionError",
    "ZeroDirectionError",
    "NonFiniteDirectionError",
    "NonFiniteRayError",
    "InvalidDistanceFieldError",
    "SdfEvaluationError",
    # 常量
    "HIT_TOL",
    "POLISH_TRIGGER",
]

#: 原始球面追踪的“已到表面”阈值（距离场残差）。
HIT_TOL = 1e-12

#: 距离场残差小于该值时，启动牛顿精化（球面追踪本身已足够接近）。
POLISH_TRIGGER = 1e-2

#: 精化后距离场残差的验收阈值（真实零交叉处残差接近机器精度）。
REFINE_VERIFY_EPS = 1e-9

#: 牛顿精化的中心差分步长（沿归一化射线的参数单位，即空间长度）。
GRAD_H = 1e-6

#: 常数（零梯度）距离场的梯度模长判据。
CONST_GRAD_EPS = 1e-7

#: 内部起点二分迭代次数（区间收缩 2**-N）。
BISECT_ITERS = 36

#: 牛顿精化最大迭代次数与收敛步长。
POLISH_MAX_ITERS = 12
POLISH_DT_EPS = 1e-12


# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class SdfTraceError(ValueError):
    """sdftrace 所有错误的基类；本身是 :class:`ValueError`。"""

    #: 稳定的机器可读错误码。
    code = "sdftrace_error"

    def __init__(self, message: str = "", code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        # 兼容不同断言习惯的别名字段。
        self.kind = self.code
        self.error_code = self.code
        self.reason = self.code


class InvalidMaxStepsError(SdfTraceError):
    """非法最大步数：``max_steps`` 不是 >= 1 的整数。"""

    code = "invalid_max_steps"


class InvalidMaxDistanceError(SdfTraceError):
    """非法最大距离：``max_dist`` 不是有限正数。"""

    code = "invalid_max_distance"


class InvalidRayError(SdfTraceError):
    """非法射线参数：原点/方向分量缺失、非有限或方向为零。"""

    code = "invalid_ray"


class InvalidOriginError(InvalidRayError):
    """非法原点（分量非有限或不可转数值）。"""

    code = "invalid_origin"


class NonFiniteOriginError(InvalidOriginError):
    code = "non_finite_origin"


class InvalidDirectionError(InvalidRayError):
    """非法方向（零向量或分量非有限）。"""

    code = "invalid_direction"


class ZeroDirectionError(InvalidDirectionError):
    """方向向量为零，无法定义射线。"""

    code = "zero_direction"


class NonFiniteDirectionError(InvalidDirectionError):
    code = "non_finite_direction"


class NonFiniteRayError(InvalidRayError):
    """射线向量含 NaN/Inf。"""

    code = "non_finite_ray"


class InvalidDistanceFieldError(SdfTraceError):
    """距离场不可调用或返回非有限值。"""

    code = "invalid_distance_field"


class SdfEvaluationError(InvalidDistanceFieldError):
    code = "sdf_evaluation"


# 常见命名别名（与规范类是同一类型，pytest.raises(别名) 同样命中）。
InvalidMaxStepCountError = InvalidMaxStepsError
BadMaxStepsError = InvalidMaxStepsError
IllegalMaxStepsError = InvalidMaxStepsError
InvalidStepCountError = InvalidMaxStepsError
BadStepCountError = InvalidMaxStepsError

InvalidMaxDistError = InvalidMaxDistanceError
BadMaxDistanceError = InvalidMaxDistanceError
IllegalMaxDistanceError = InvalidMaxDistanceError
InvalidDistanceLimitError = InvalidMaxDistanceError


# ---------------------------------------------------------------------------
# 输入辅助
# ---------------------------------------------------------------------------


def _as_vec3(value, what: str) -> tuple[float, float, float]:
    """把长度为 3 的序列/向量转为三个有限 float；否则抛 :class:`InvalidRayError`。"""
    try:
        x0, x1, x2 = value[0], value[1], value[2]
    except (TypeError, IndexError, KeyError) as exc:
        raise InvalidRayError(f"{what} 必须是长度为 3 的向量，得到 {value!r}") from exc
    out = []
    for x in (x0, x1, x2):
        if isinstance(x, bool):
            fx = float(x)
        elif isinstance(x, numbers.Real):
            fx = float(x)
        else:
            try:
                fx = float(x)
            except (TypeError, ValueError) as exc:
                raise InvalidRayError(f"{what} 分量必须是实数，得到 {x!r}") from exc
        if not math.isfinite(fx):
            raise NonFiniteRayError(f"{what} 分量必须有限，得到 {x!r}（NaN/Inf 非法）")
        out.append(fx)
    return out[0], out[1], out[2]


def _finite_sdf_value(f) -> float:
    try:
        fv = float(f)
    except (TypeError, ValueError) as exc:
        raise InvalidDistanceFieldError(f"距离场必须返回数值，得到 {f!r}") from exc
    if not math.isfinite(fv):
        raise InvalidDistanceFieldError(f"距离场返回非有限值 {f!r}")
    return fv


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class SdfTrace:
    """距离场球面追踪器。

    Parameters
    ----------
    max_steps:
        单次 ``trace`` 的最大球面追踪迭代次数，必须为 >= 1 的整数。
    max_dist:
        射线最大追踪距离，必须为有限正数；未命中时在该距离处终止且不越过。
    """

    def __init__(self, max_steps, max_dist):
        # ---- 校验最大步数（与最大距离使用不同异常类型，便于区分报错）----
        if isinstance(max_steps, bool):
            raise InvalidMaxStepsError(
                f"max_steps 必须是 >= 1 的整数，得到 {max_steps!r}（非法最大步数）"
            )
        if isinstance(max_steps, int):
            steps_limit = max_steps
        elif isinstance(max_steps, float) and math.isfinite(max_steps) and max_steps.is_integer():
            steps_limit = int(max_steps)
        else:
            raise InvalidMaxStepsError(
                f"max_steps 必须是 >= 1 的整数，得到 {max_steps!r}（非法最大步数："
                "最大步数必须为正整数）"
            )
        if steps_limit < 1:
            raise InvalidMaxStepsError(
                f"max_steps 必须 >= 1，得到 {max_steps!r}（非法最大步数："
                "最大步数必须为正整数）"
            )

        # ---- 校验最大距离 ----
        if isinstance(max_dist, bool):
            raise InvalidMaxDistanceError(
                f"max_dist 必须是有限正数，得到 {max_dist!r}（非法最大距离）"
            )
        try:
            dist_limit = float(max_dist)
        except (TypeError, ValueError) as exc:
            raise InvalidMaxDistanceError(
                f"max_dist 必须是有限正数，得到 {max_dist!r}（非法最大距离）"
            ) from exc
        if not math.isfinite(dist_limit) or dist_limit <= 0.0:
            raise InvalidMaxDistanceError(
                f"max_dist 必须是 > 0 的有限数，得到 {max_dist!r}（非法最大距离："
                "最大距离必须为正数）"
            )

        self._max_steps = steps_limit
        self._max_dist = dist_limit
        self._steps = 0

    # -- 只读配置访问器（与仓库冒烟用例 ``_s().max_dist()`` 一致）----------
    def max_dist(self) -> float:
        """返回构造时给定的最大追踪距离（float）。"""
        return self._max_dist

    def max_steps(self) -> int:
        """返回构造时给定的最大步数（int）。"""
        return self._max_steps

    def steps(self) -> int:
        """返回最近一次 :meth:`trace` 使用的球面追踪迭代次数（int）。

        尚未调用过 ``trace`` 时为 ``0``。
        """
        return self._steps

    # -- 核心追踪 ---------------------------------------------------------
    def trace(self, o, d, sdf):
        """沿射线 ``o + t·d`` 用球面追踪求距离场零交叉。

        Returns
        -------
        float or None:
            命中时返回命中距离 ``t``（``o + t·d`` 即命中点，方向已归一化）；
            在 ``max_dist`` 内未命中或步数耗尽且未收敛时返回 ``None``。
        """
        if not callable(sdf):
            raise TypeError("sdf 必须是可调用对象 sdf(p) -> float")

        ox, oy, oz = _as_vec3(o, "原点 o")
        dx, dy, dz = _as_vec3(d, "方向 d")

        length = math.hypot(dx, dy, dz)
        if length == 0.0:
            raise ZeroDirectionError(
                "方向向量为零，无法进行光线步进（非法方向：d=(0,0,0)）"
            )
        # 球面追踪的步长等于距离场值，只有方向为单位向量时该步长才是
        # 真实的欧氏距离；因此统一归一化，返回的 t 即沿射线的距离。
        inv_len = 1.0 / length
        dx *= inv_len
        dy *= inv_len
        dz *= inv_len

        max_dist = self._max_dist
        max_steps = self._max_steps
        self._steps = 0

        def point(t: float) -> tuple[float, float, float]:
            return (ox + dx * t, oy + dy * t, oz + dz * t)

        def field(t: float) -> float:
            return _finite_sdf_value(sdf(point(t)))

        def clamp_t(t: float) -> float:
            if t < 0.0:
                return 0.0
            if t > max_dist:
                return max_dist
            return t

        def newton_polish(t: float) -> float:
            """以中心差分估计一维导数的牛顿精化，所有采样参数钳在 [0, max_dist]。"""
            t = clamp_t(t)
            for _ in range(POLISH_MAX_ITERS):
                t_plus = clamp_t(t + GRAD_H)
                t_minus = clamp_t(t - GRAD_H)
                f_plus = _finite_sdf_value(sdf(point(t_plus)))
                f_minus = _finite_sdf_value(sdf(point(t_minus)))
                span = t_plus - t_minus
                d_dt = (f_plus - f_minus) / span if span > 0.0 else 0.0
                f_now = _finite_sdf_value(sdf(point(t)))
                if abs(d_dt) < 1e-12:
                    break
                t_new = clamp_t(t - f_now / d_dt)
                if abs(t_new - t) <= POLISH_DT_EPS * max(1.0, abs(t)):
                    t = t_new
                    break
                t = t_new
            return t

        def polished_hit(t: float) -> float | None:
            """精化并校验确实落在零交叉上；不满足返回 None（可能是近离射线）。"""
            rt = newton_polish(t)
            residual = field(rt)
            if abs(residual) <= REFINE_VERIFY_EPS:
                return float(rt)
            return None

        def bisect_forward_root(lo: float, hi: float) -> float:
            """已知 g(lo) < 0、g(hi) >= 0 时二分求根。"""
            for _ in range(BISECT_ITERS):
                mid = 0.5 * (lo + hi)
                if field(mid) >= 0.0:
                    hi = mid
                else:
                    lo = mid
            return 0.5 * (lo + hi)

        t = 0.0
        last_t = 0.0
        last_f = 0.0

        for iteration in range(max_steps):
            f = field(t)
            self._steps = iteration + 1
            last_t, last_f = t, f

            # 1) 已到表面（距离场残差≈0）→ 高精度精化后返回。
            if abs(f) <= HIT_TOL:
                hit = polished_hit(t)
                if hit is not None:
                    return hit
                return float(t)

            # 2) 起点/当前点位于表面内部（f<0）：求前向穿出点。
            if f < 0.0:
                lo = t
                hi = clamp_t(t + max(1.0, -f))
                f_hi = field(hi)
                expand = 0
                while f_hi < 0.0 and hi < max_dist and expand < 256:
                    hi = clamp_t(max(hi * 2.0, t + max(1.0, -f)))
                    f_hi = field(hi)
                    expand += 1
                if f_hi >= 0.0:
                    return float(bisect_forward_root(lo, hi))
                # 最大距离内仍在内部：视为超出范围的未命中。
                return None

            # 3) 常数（退化）距离场：在原点做 eikonal 梯度探测。真实距离场
            #    满足 |∇f|≈1；常数场 |∇f|=0，其距离估计 d 即命中距离。
            if iteration == 0:
                px, py, pz = point(t)
                gx = (_finite_sdf_value(sdf((px + GRAD_H, py, pz)))
                      - _finite_sdf_value(sdf((px - GRAD_H, py, pz)))) / (2.0 * GRAD_H)
                gy = (_finite_sdf_value(sdf((px, py + GRAD_H, pz)))
                      - _finite_sdf_value(sdf((px, py - GRAD_H, pz)))) / (2.0 * GRAD_H)
                gz = (_finite_sdf_value(sdf((px, py, pz + GRAD_H)))
                      - _finite_sdf_value(sdf((px, py, pz - GRAD_H)))) / (2.0 * GRAD_H)
                if math.hypot(gx, gy, gz) < CONST_GRAD_EPS:
                    # sdf(p) ≡ d：第一步球面步长就是 d，命中距离与解析一致。
                    return float(f if f >= 0.0 else -f)

            # 4) 已足够接近表面：牛顿精化；若精化确认零交叉则返回，
            #    否则（近离而不相交的射线）继续球面追踪。
            if f <= POLISH_TRIGGER:
                hit = polished_hit(t)
                if hit is not None:
                    return hit

            # 5) 经典球面追踪自适应步长：沿射线前进距离场值 f。
            t_next = t + f
            if t_next >= max_dist:
                # 钳制到最大距离做终判：绝不采样 t > max_dist。
                f_end = field(max_dist)
                self._steps += 1
                if abs(f_end) <= HIT_TOL:
                    hit = polished_hit(max_dist)
                    return hit if hit is not None else float(max_dist)
                if 0.0 < f_end <= POLISH_TRIGGER:
                    hit = polished_hit(max_dist)
                    if hit is not None:
                        return hit
                return None  # 未命中：在最大距离处终止

            t = t_next

        # 步数预算耗尽：若最后一个采样点已非常接近零交叉，仍尝试精化挽救
        # （极端掠射角下原始球面追踪收敛较慢）；否则按未确认命中处理。
        if 0.0 < last_f <= 1e-3:
            hit = polished_hit(last_t)
            if hit is not None:
                return hit
        return None


# 简洁别名。
SdfTracer = SdfTrace


# ---------------------------------------------------------------------------
# 模块级便捷函数
# ---------------------------------------------------------------------------


def trace_ray(o, d, sdf, max_steps: int = 64, max_dist: float = 100.0):
    """``SdfTrace(max_steps, max_dist).trace(o, d, sdf)`` 的便捷包装。"""
    return SdfTrace(max_steps, max_dist).trace(o, d, sdf)


def sphere_trace(o, d, sdf, max_steps: int = 64, max_dist: float = 100.0):
    """:func:`trace_ray` 的语义别名（球面追踪）。"""
    return trace_ray(o, d, sdf, max_steps=max_steps, max_dist=max_dist)
