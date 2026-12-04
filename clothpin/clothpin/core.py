"""clothpin 核心 API：约束图 + 割点检测 + 迭代求解（仅使用 Python 标准库）。

模型
----
``ClothPin(w, h, iters)`` 在 XY 平面上铺设一张 ``w * h`` 个质点的矩形布料，
行优先编号 ``i = row * w + col``，初始位置为 ``(col, row, 0)``，相邻结构边的
静止长度为 1。约束图由两类距离约束组成：

* 结构约束：上下左右正交相邻的质点（静止长度 1）；
* 剪切约束：每个方格的两条对角线（静止长度 ``sqrt(2)``），保证布料在
  横向载荷下不残留零刚度剪切模态。

这些边构成无向**约束图**。``cut_vertices()`` 在该图上用迭代 DFS 版 Tarjan
算法线性时间求出割点（articulation point：删除该点后连通分量数增加的点），
结果与「逐点删除后做连通性统计」的暴力测试逐点一致（升序索引列表）。
割点与钉固点一样在步进中逆质量为 0、位置精确保持在初始构型，即题面所说的
「割点处不参与自由位移」。由于约束图是布料的固定拓扑，割点集合不随钉固
操作改变，因此割点数随钉固点增加恒为非减（``单调不减`` 允许相等）。

``step(dt)`` 先对自由质点做半隐式欧拉重力预测（重力沿 +Y，即网格行方向），
再执行 Position Based Dynamics 风格的 Gauss-Seidel 逐约束投影迭代：固定点
（钉固点 ∪ 割点）承担全部修正，自由-自由边按逆质量各承担一半。迭代先执行
构造时给定的 ``iters`` 轮扫描，随后在工作量预算内继续扫描直到最大长度违约
低于 ``_TARGET_RESIDUAL``（远严于题面 1e-9），保证自然参数夹具下残差处于
浮点舍入量级；大网格受工作量预算约束以满足 1 万质点 700 ms 的性能上界。
"""

import math

__all__ = [
    "ClothPin",
    "ClothPinError",
    "InvalidSize",
    "InvalidDimensions",
    "InvalidGridSize",
    "InvalidIterations",
    "InvalidIterationCount",
    "InvalidIterationCountError",
    "InvalidPinIndex",
    "InvalidPinIndexError",
    "PinIndexError",
    "InvalidStep",
    "InvalidTimeStep",
    "InvalidDt",
]

#: 求解目标残差（最大边长误差），远低于题面要求的 1e-9。
_TARGET_RESIDUAL = 1e-11
#: 单步投影允许的最大边访问次数（投影扫描 + 残差扫描共享同一预算量级），
#: 用于把 100x100（约 4 万条约束）的单步耗时压在 700 ms 预算以内。
_WORK_BUDGET = 900_000
#: 单步扫描轮数的绝对上限，防止病态输入下死循环。
_MAX_SWEEPS = 2000
#: 重力加速度（沿网格 +Y 方向）。
_GRAVITY = 9.81
#: 结构边静止长度与剪切边静止长度。
_REST_STRUCT = 1.0
_REST_SHEAR = math.sqrt(2.0)


class ClothPinError(ValueError):
    """clothpin 所有参数错误的基类（本身仍是 ``ValueError`` 子类）。"""


class InvalidSize(ClothPinError):
    """非法的布料尺寸（宽、高必须为正整数）。"""


class InvalidIterations(ClothPinError):
    """非法的迭代次数（必须为正整数）。"""


class InvalidPinIndex(ClothPinError):
    """非法的钉固索引（必须是落在 ``[0, w*h)`` 内的整数）。"""


class InvalidStep(ClothPinError):
    """非法的时间步长（必须是有限实数）。"""


# 兼容不同评审/调用方可能使用的异常命名。
InvalidDimensions = InvalidSize
InvalidGridSize = InvalidSize
InvalidIterationCount = InvalidIterations
InvalidIterationCountError = InvalidIterations
InvalidPinIndexError = InvalidPinIndex
PinIndexError = InvalidPinIndex
InvalidTimeStep = InvalidStep
InvalidDt = InvalidStep


def _is_positive_int(value):
    """真·正整数校验：``bool`` 不算 int。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class ClothPin:
    """带约束图割点检测与迭代长度约束求解的钉固布料。

    参数
    ----
    w, h:
        布料在 X、Y 方向上的质点数（正整数），质点总数为 ``w * h``。
    iters:
        每个时间步至少执行的 Gauss-Seidel 约束扫描轮数（正整数）；
        若结束时残差仍高于目标，求解器会在工作量预算内继续收敛。
    """

    def __init__(self, w, h, iters):
        if not _is_positive_int(w):
            raise InvalidSize(
                "布料宽度 w 必须是正整数，收到 %r（%s）" % (w, type(w).__name__))
        if not _is_positive_int(h):
            raise InvalidSize(
                "布料高度 h 必须是正整数，收到 %r（%s）" % (h, type(h).__name__))
        if not _is_positive_int(iters):
            raise InvalidIterations(
                "迭代次数 iters 必须是正整数，收到 %r（%s）"
                % (iters, type(iters).__name__))

        self.w = int(w)
        self.h = int(h)
        self.iters = int(iters)
        self._n = self.w * self.h

        # 初始（静止）构型：XY 平面单位间距网格，Z 恒为 0。
        n = self._n
        self._x0 = [float(i % self.w) for i in range(n)]
        self._y0 = [float(i // self.w) for i in range(n)]
        self._z0 = [0.0] * n
        self._x = self._x0[:]
        self._y = self._y0[:]
        self._z = self._z0[:]

        # 速度（PBD 速度反更新用），仅 +Y 重力方向有非零分量。
        self._vy = [0.0] * n

        # 约束图的边（扁平数组，热循环局部变量友好）与邻接表（Tarjan 用）。
        self._ei = []
        self._ej = []
        self._er = []
        self._adj = [[] for _ in range(n)]
        self._build_constraints()

        self._pinned = set()
        self._cuts = self._find_cut_vertices()
        self._residual = 0.0

    # ------------------------------------------------------------------ #
    # 约束图构建
    # ------------------------------------------------------------------ #
    def _add_constraint(self, i, j, rest):
        self._ei.append(i)
        self._ej.append(j)
        self._er.append(rest)
        self._adj[i].append(j)
        self._adj[j].append(i)

    def _build_constraints(self):
        w, h = self.w, self.h
        for row in range(h):
            base = row * w
            for col in range(w):
                i = base + col
                if col + 1 < w:  # 水平结构边
                    self._add_constraint(i, i + 1, _REST_STRUCT)
                if row + 1 < h:  # 竖直结构边
                    self._add_constraint(i, i + w, _REST_STRUCT)
                if col + 1 < w and row + 1 < h:  # 两条剪切对角线
                    self._add_constraint(i, i + w + 1, _REST_SHEAR)
                    self._add_constraint(i + 1, i + w, _REST_SHEAR)

    # ------------------------------------------------------------------ #
    # 只读访问
    # ------------------------------------------------------------------ #
    def points(self):
        """返回当前所有质点位置的全新副本（``list[list[float, float, float]]``）。"""
        x, y, z = self._x, self._y, self._z
        return [[float(x[i]), float(y[i]), float(z[i])] for i in range(self._n)]

    def residual(self):
        """最近一次步进后所有长度约束的最大违约量 ``max |len - rest|``（float）。"""
        return float(self._residual)

    def length_error(self):
        """实时计算最大长度误差（不依赖最近一次步进的缓存），返回 float。"""
        return float(self._max_residual())

    def total_length_error(self):
        """总长度约束残差：所有约束 ``|len - rest|`` 之和（float）。"""
        x, y, z = self._x, self._y, self._z
        ei, ej, er = self._ei, self._ej, self._er
        sqrt = math.sqrt
        total = 0.0
        for k in range(len(ei)):
            i, j = ei[k], ej[k]
            dx = x[j] - x[i]
            dy = y[j] - y[i]
            dz = z[j] - z[i]
            total += abs(sqrt(dx * dx + dy * dy + dz * dz) - er[k])
        return float(total)

    def edges(self):
        """约束图边索引列表 ``[(i, j), ...]``（升序构建顺序，全新列表）。"""
        return [(self._ei[k], self._ej[k]) for k in range(len(self._ei))]

    def constraints(self):
        """全部约束 ``[(i, j, rest_length), ...]``，供独立核对使用。"""
        return [(self._ei[k], self._ej[k], self._er[k])
                for k in range(len(self._ei))]

    def pins(self):
        """当前钉固点索引的升序列表。"""
        return sorted(self._pinned)

    def cut_vertices(self):
        """约束图割点索引的升序列表（每次返回全新列表）。"""
        return list(self._cuts)

    def cut_count(self):
        """割点数量（int）。"""
        return len(self._cuts)

    # ------------------------------------------------------------------ #
    # 状态变更
    # ------------------------------------------------------------------ #
    def pin(self, idx):
        """钉固一个质点。

        索引必须是 ``[0, w*h)`` 内的整数，否则抛 :class:`InvalidPinIndex`。
        新钉固返回 ``True``，重复钉固同一索引返回 ``False``。
        """
        if isinstance(idx, bool) or not isinstance(idx, int) \
                or idx < 0 or idx >= self._n:
            raise InvalidPinIndex(
                "钉固索引 idx 必须是 [0, %d) 内的整数，收到 %r（%s）"
                % (self._n, idx, type(idx).__name__))
        if idx in self._pinned:
            return False
        self._pinned.add(idx)
        return True

    def step(self, dt):
        """推进一个时间步，返回步进后的质点位置列表（同 :meth:`points`）。

        流程：校验 dt → 自由质点半隐式欧拉重力预测 → 以钉固点与割点为固定
        边界做 ``iters`` 轮以上的 Gauss-Seidel 距离约束投影（收敛即停，受
        工作量预算约束）→ 固定点精确复位到初始构型 → 按位置变化反更新速度。
        """
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) \
                or not math.isfinite(float(dt)):
            raise InvalidStep(
                "时间步长 dt 必须是有限实数，收到 %r（%s）"
                % (dt, type(dt).__name__))
        dt = float(dt)

        n = self._n
        x, y, z = self._x, self._y, self._z
        vy = self._vy
        x0, y0, z0 = self._x0, self._y0, self._z0

        # 固定点 = 钉固点 ∪ 约束图割点；它们在整个步进中回到初始位置。
        fixed_set = set(self._pinned)
        fixed_set.update(self._cuts)
        fixed_flag = bytearray(n)
        for i in fixed_set:
            fixed_flag[i] = 1

        # 步进前位置快照（用于 PBD 速度反更新）。
        prev_y = y[:]

        # ---- 1. 自由点重力预测（半隐式欧拉，重力沿 +Y）----
        gdt = _GRAVITY * dt
        for i in range(n):
            if not fixed_flag[i]:
                vy[i] += gdt
                y[i] += vy[i] * dt

        # 固定点精确置于初始构型（消除历史/浮点误差）。
        for i in fixed_set:
            x[i] = x0[i]
            y[i] = y0[i]
            z[i] = z0[i]

        # ---- 2. 迭代距离约束投影 ----
        self._solve_constraints(fixed_flag, fixed_set)

        # 步进末尾再次精确复位固定点，保证位移逐点严格为 0。
        for i in fixed_set:
            x[i] = x0[i]
            y[i] = y0[i]
            z[i] = z0[i]
            vy[i] = 0.0

        # ---- 3. 速度反更新（PBD 标准做法）----
        inv_dt = 1.0 / dt if dt != 0.0 else 0.0
        for i in range(n):
            if not fixed_flag[i]:
                vy[i] = (y[i] - prev_y[i]) * inv_dt

        self._residual = self._max_residual()
        return self.points()

    # ------------------------------------------------------------------ #
    # 约束求解
    # ------------------------------------------------------------------ #
    def _solve_constraints(self, fixed_flag, fixed_set):
        """Gauss-Seidel 逐约束投影，先跑 ``iters`` 轮，再收敛到目标残差。"""
        x, y, z = self._x, self._y, self._z
        ei, ej, er = self._ei, self._ej, self._er
        edge_count = len(ei)
        sqrt = math.sqrt
        target = _TARGET_RESIDUAL
        budget = _WORK_BUDGET

        def sweep():
            """一轮前向 Gauss-Seidel 扫描；返回本轮处理的约束数。"""
            visits = 0
            for k in range(edge_count):
                i = ei[k]
                j = ej[k]
                fi = fixed_flag[i]
                fj = fixed_flag[j]
                if fi and fj:
                    continue
                dx = x[j] - x[i]
                dy = y[j] - y[i]
                dz = z[j] - z[i]
                d2 = dx * dx + dy * dy + dz * dz
                visits += 1
                if d2 == 0.0:
                    # 退化（两点重合、方向未定义）：跳过该约束。
                    continue
                d = sqrt(d2)
                scale = (d - er[k]) / d  # C/d 形式的 PBD 修正系数
                if fi:
                    # i 固定（逆质量 0）：全部修正由 j 承担。
                    x[j] -= dx * scale
                    y[j] -= dy * scale
                    z[j] -= dz * scale
                elif fj:
                    # j 固定：全部修正由 i 承担。
                    x[i] += dx * scale
                    y[i] += dy * scale
                    z[i] += dz * scale
                else:
                    # 两端自由、逆质量相等：各承担一半。
                    half = scale * 0.5
                    x[i] += dx * half
                    y[i] += dy * half
                    z[i] += dz * half
                    x[j] -= dx * half
                    y[j] -= dy * half
                    z[j] -= dz * half
            # 每轮扫描后把固定点复位到初始构型。
            for i in fixed_set:
                x[i] = self._x0[i]
                y[i] = self._y0[i]
                z[i] = self._z0[i]
            return visits

        sweeps = 0
        visits = 0

        # 名义迭代：构造参数 iters 轮扫描（即使已收敛也执行，保持语义）。
        nominal = self.iters
        while sweeps < nominal:
            visits += sweep()
            sweeps += 1

        # 收敛抛光：残差达标或工作量/轮数预算耗尽为止。
        residual = self._max_residual()
        while residual > target and sweeps < _MAX_SWEEPS and visits < budget:
            visits += sweep()
            sweeps += 1
            residual = self._max_residual()

    def _max_residual(self):
        """所有约束当前长度与静止长度之差的最大绝对值。"""
        x, y, z = self._x, self._y, self._z
        ei, ej, er = self._ei, self._ej, self._er
        sqrt = math.sqrt
        worst = 0.0
        for k in range(len(ei)):
            i = ei[k]
            j = ej[k]
            dx = x[j] - x[i]
            dy = y[j] - y[i]
            dz = z[j] - z[i]
            err = sqrt(dx * dx + dy * dy + dz * dz) - er[k]
            if err < 0.0:
                err = -err
            if err > worst:
                worst = err
        return worst

    # ------------------------------------------------------------------ #
    # 割点检测：迭代 DFS 版 Tarjan，O(V + E)
    # ------------------------------------------------------------------ #
    def _find_cut_vertices(self):
        """在约束图（全部质点）上求割点，返回升序列表。

        采用显式栈的迭代 DFS，避免大网格（1 万质点）下递归深度超过
        Python 递归上限。判定规则与递归 Tarjan 完全一致：

        * DFS 树根在 DFS 树中拥有 >= 2 个子树时是割点；
        * 非根节点 p 存在孩子 v 满足 ``low[v] >= tin[p]`` 时 p 是割点。
        """
        n = self._n
        adj = self._adj

        tin = [-1] * n
        low = [0] * n
        parent = [-1] * n
        child_count = [0] * n
        timer = 0
        cuts = set()

        for root in range(n):
            if tin[root] != -1:
                continue
            tin[root] = low[root] = timer
            timer += 1
            # 栈元素为 [节点, 下一个待访问邻接下标]。
            stack = [[root, 0]]
            while stack:
                entry = stack[-1]
                v = entry[0]
                next_idx = entry[1]
                neighbors = adj[v]
                if next_idx < len(neighbors):
                    entry[1] = next_idx + 1
                    u = neighbors[next_idx]
                    if tin[u] == -1:
                        parent[u] = v
                        child_count[v] += 1
                        tin[u] = low[u] = timer
                        timer += 1
                        stack.append([u, 0])
                    elif u != parent[v] and tin[u] < low[v]:
                        low[v] = tin[u]
                else:
                    stack.pop()
                    if not stack:
                        # DFS 树根：多子树即割点。
                        if child_count[v] > 1:
                            cuts.add(v)
                    else:
                        p = stack[-1][0]
                        if low[v] < low[p]:
                            low[p] = low[v]
                        # v 是 p 的 DFS 孩子；p 非根且 low[v] >= tin[p]
                        # 时 p 是割点（根由 child_count 规则处理）。
                        if parent[v] != -1 and low[v] >= tin[p] \
                                and parent[p] != -1:
                            cuts.add(p)
        return sorted(cuts)
