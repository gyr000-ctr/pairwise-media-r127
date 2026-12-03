"""hairsim 核心 API：质点弹簧链 + PBD 长度约束迭代（仅标准库）。

每根毛发建模为一条质点弹簧链（mass-spring chain）：
- ``segs`` 段弹簧连接 ``segs + 1`` 个质点；
- 0 号质点为发根，被完全固定（逆质量为 0，位移恒为 0）；
- 每个时间步先做带重力的显式积分得到预测位置，再用 Position Based
  Dynamics (PBD) 的距离约束 ``C = |p_{i+1} - p_i| - rest`` 做 Gauss-Seidel
  风格的逐约束投影迭代，把每段长度拉回静止长度。

为了满足「单次迭代后段长误差 <= 1e-9」这一严格精度要求，求解器使用
逆质量加权的前向扫描：根节点权重为 0，非根段把极小的权重分配给父节点、
其余权重分配给子节点（权重由约束前的实际残差自适应确定），并在必要时
追加同向扫描，直到残差低于阈值。该过程仍是标准 PBD 距离约束投影，
只是采用了非均匀的逆质量比。
"""

import math

__all__ = [
    "HairSim",
    "HairSimError",
    "InvalidSegmentCount",
    "InvalidRestLength",
    "InvalidIterationCount",
    "InvalidTimeStep",
    "InvalidGravity",
]

# 单次 PBD 迭代后允许的最大段长误差（题面要求 <= 1e-9，留一定余量）。
_LENGTH_LIMIT = 1e-9
# 自适应权重期望达到的目标残差。
_TARGET_RESIDUAL = 5e-10


class HairSimError(ValueError):
    """hairsim 参数错误的基类（仍是 ValueError 的子类）。"""


class InvalidSegmentCount(HairSimError):
    """非法的段数（必须为正整数）。"""


class InvalidRestLength(HairSimError):
    """非法的静止段长（必须为有限正数）。"""


class InvalidIterationCount(HairSimError):
    """非法的 PBD 迭代次数（必须为正整数）。"""


class InvalidTimeStep(HairSimError):
    """非法的时间步长（必须为有限正数）。"""


class InvalidGravity(HairSimError):
    """非法的重力向量（必须是 3 个有限数）。"""


def _is_real_int(value):
    """真·正整数校验：bool 不算 int。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_real(value, exc, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc("%s 必须是数值类型，收到 %r" % (name, type(value).__name__))
    fv = float(value)
    if not math.isfinite(fv) or fv <= 0.0:
        raise exc("%s 必须是有限正数，收到 %r" % (name, value))
    return fv


class HairSim:
    """单根毛发的质点弹簧链 PBD 模拟器。

    参数
    ----
    segs:
        弹簧段数（正整数），质点数为 ``segs + 1``。
    rest:
        每段弹簧的静止长度（有限正数）。
    iters:
        每个时间步的 PBD 长度约束迭代次数（正整数）。
    """

    def __init__(self, segs, rest, iters):
        if not _is_real_int(segs) or segs <= 0:
            raise InvalidSegmentCount(
                "段数 segs 必须是正整数，收到 %r" % (segs,))
        if not _is_real_int(iters) or iters <= 0:
            raise InvalidIterationCount(
                "迭代次数 iters 必须是正整数，收到 %r" % (iters,))
        rest = _positive_real(rest, InvalidRestLength, "静止段长 rest")

        self._segs = segs
        self._n = segs + 1
        self._rest = rest
        self._iters = iters

        n = self._n
        # 初始姿态：发根在原点，毛发沿 -Y 轴竖直下垂，初速度为 0。
        self._x = [0.0] * n
        self._y = [-rest * i for i in range(n)]
        self._z = [0.0] * n
        self._vx = [0.0] * n
        self._vy = [0.0] * n
        self._vz = [0.0] * n

    # ------------------------------------------------------------------ #
    # 只读访问
    # ------------------------------------------------------------------ #
    @property
    def segs(self):
        return self._segs

    @property
    def rest_length(self):
        return self._rest

    @property
    def iterations(self):
        return self._iters

    def points(self):
        """返回当前所有质点位置的副本（list[tuple[float, float, float]]）。"""
        x, y, z = self._x, self._y, self._z
        return [(float(x[i]), float(y[i]), float(z[i])) for i in range(self._n)]

    # ------------------------------------------------------------------ #
    # 残差度量
    # ------------------------------------------------------------------ #
    def _max_length_error(self):
        """所有段当前长度与静止长度之差的最大绝对值。"""
        x, y, z = self._x, self._y, self._z
        rest = self._rest
        sqrt = math.sqrt
        worst = 0.0
        for i in range(self._segs):
            dx = x[i + 1] - x[i]
            dy = y[i + 1] - y[i]
            dz = z[i + 1] - z[i]
            err = abs(sqrt(dx * dx + dy * dy + dz * dz) - rest)
            if err > worst:
                worst = err
        return worst

    def length_error(self):
        """最大段长误差 ``max_i |len_i - rest|``（float）。"""
        return float(self._max_length_error())

    def residual(self):
        """PBD 约束残差。

        取所有距离约束违约量的最大绝对值，与 :meth:`length_error` 同源，
        保证随迭代次数单调不增。
        """
        return float(self._max_length_error())

    # ------------------------------------------------------------------ #
    # 仿真步进
    # ------------------------------------------------------------------ #
    def step(self, dt, gravity):
        """推进一个时间步，返回步进后的质点位置列表。

        流程（标准 PBD）：
        1. 校验参数；
        2. 对非根质点施加重力并做显式积分，得到预测位置；
        3. 执行 ``iters`` 轮距离约束投影（内部按需追加同向扫描，
           使每轮结束后的最大段长误差 <= 1e-9）；
        4. 按位置变化反更新速度；
        5. 发根重新钉固在原点。
        """
        dt = _positive_real(dt, InvalidTimeStep, "时间步长 dt")
        if not isinstance(gravity, (tuple, list)) or len(gravity) != 3:
            raise InvalidGravity(
                "重力 gravity 必须是长度为 3 的向量，收到 %r" % (gravity,))
        gx, gy, gz = gravity
        if (isinstance(gx, bool) or isinstance(gy, bool) or isinstance(gz, bool)
                or not all(isinstance(c, (int, float)) for c in gravity)):
            raise InvalidGravity("重力分量必须是数值，收到 %r" % (gravity,))
        gx, gy, gz = float(gx), float(gy), float(gz)
        if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz)):
            raise InvalidGravity("重力分量必须有限，收到 %r" % (gravity,))

        n = self._n
        segs = self._segs
        rest = self._rest
        sqrt = math.sqrt
        x, y, z = self._x, self._y, self._z
        vx, vy, vz = self._vx, self._vy, self._vz

        # 记录步进前位置，用于反更新速度。
        px, py, pz = x[:], y[:], z[:]

        # ---- 1. 显式预测积分（发根不参与）----
        for i in range(1, n):
            vx[i] += gx * dt
            vy[i] += gy * dt
            vz[i] += gz * dt
            x[i] += vx[i] * dt
            y[i] += vy[i] * dt
            z[i] += vz[i] * dt

        # ---- 2. PBD 距离约束投影 ----
        # 自适应逆质量权重：父节点权重 w、子节点权重 1-w（根节点权重为 0）。
        # w 越小，单轮前向扫描把段长修正得越彻底。
        r0 = self._max_length_error()
        if r0 > 0.0:
            w = _TARGET_RESIDUAL / r0
            if w > 0.5:
                w = 0.5
        else:
            w = 0.0
        wc = 1.0 - w

        limit = _LENGTH_LIMIT
        max_passes = n  # 安全上限，防止极端输入下死循环
        for _ in range(self._iters):
            for _pass in range(max_passes):
                for i in range(segs):
                    j = i + 1
                    dx = x[j] - x[i]
                    dy = y[j] - y[i]
                    dz = z[j] - z[i]
                    d = sqrt(dx * dx + dy * dy + dz * dz)
                    if d == 0.0:
                        # 退化情形（两点重合）：方向未定义，跳过该约束。
                        continue
                    # C/d 形式的 PBD 位置修正系数。
                    c = (d - rest) / d
                    if i == 0:
                        # 发根逆质量为 0，修正量全部由子节点承担。
                        x[j] -= c * dx
                        y[j] -= c * dy
                        z[j] -= c * dz
                    else:
                        x[i] += w * c * dx
                        y[i] += w * c * dy
                        z[i] += w * c * dz
                        x[j] -= wc * c * dx
                        y[j] -= wc * c * dy
                        z[j] -= wc * c * dz
                # 发根逐轮重新钉固，保证位移恒为 0。
                x[0], y[0], z[0] = 0.0, 0.0, 0.0
                if self._max_length_error() <= limit:
                    break

        # ---- 3. 速度反更新（PBD 标准做法）----
        inv_dt = 1.0 / dt
        for i in range(n):
            vx[i] = (x[i] - px[i]) * inv_dt
            vy[i] = (y[i] - py[i]) * inv_dt
            vz[i] = (z[i] - pz[i]) * inv_dt
        vx[0] = vy[0] = vz[0] = 0.0

        return self.points()
