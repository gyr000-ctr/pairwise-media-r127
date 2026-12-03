"""meshsilhouette 核心 API（仅使用 Python 标准库）。

实现思路
========
1. 构造期建立半边（half-edge）结构：每个三角形产生 3 条半边，半边之间
   通过规范化的无向边键 ``(min, max)`` 配对孪生边，并用平行数组维护
   「起点 / 终点 / 所属面 / 孪生 / 面内下一条」邻接关系。
2. 同一条无向边若被超过两个面引用，则网格非流形（non-manifold），
   该边被记录下来；:meth:`Silhouette.manifold` 可测，提取轮廓时抛出
   :class:`NonManifoldError` 且错误信息指出具体边。
3. 视空间轮廓：对每个三角形按面法线与视线方向的点积判定正面 / 背面 /
   侧立（edge-on）。轮廓边保守地取所有「两侧朝向不同、任一侧侧立或为
   边界」的边——仅当两个邻接面严格同向时才剔除。
4. 闭合流形网格的轮廓边在每个顶点恰好出入各一条，因此构成若干首尾
   相接的闭合环；带边界的网格还可能出现开放链。
"""

from math import isfinite, hypot

__all__ = [
    "Silhouette",
    "MeshError",
    "InvalidMeshError",
    "InvalidIndexError",
    "InvalidViewError",
    "NonManifoldError",
]

# 逐边正反面测试的角度容差：归一化余弦 |n·v| / (|n||v|) <= 该值时
# 视为侧立（edge-on）。侧立面参与的边一律保守保留。
_EDGE_ON_EPS = 1e-12


class MeshError(ValueError):
    """网格相关错误的基类（同时是 :class:`ValueError`）。"""


class InvalidMeshError(MeshError):
    """网格数据本身不合法（空网格、退化三角形、非有限坐标等）。"""


class InvalidIndexError(InvalidMeshError):
    """三角形引用了不存在的顶点索引（可与其它非法输入区分）。"""


class InvalidViewError(MeshError):
    """视线向量不合法（非三维、含 NaN/Inf）。"""


class NonManifoldError(MeshError):
    """存在被超过两个面共享的边（非流形），错误信息指出该边。"""


def _is_int(x):
    """整数判定：接受 int 与索引语义的整数（拒绝 bool）。"""
    return isinstance(x, int) and not isinstance(x, bool)


class Silhouette:
    """三角形网格的视空间轮廓提取器。

    参数
    ----
    verts:
        顶点序列，每项为长度 3 的 ``(x, y, z)`` 数值三元组。
    tris:
        三角形序列，每项为三个顶点索引 ``(a, b, c)``，绕向决定面朝向。

    构造期完成全部校验与半边结构构建，:meth:`edges` / :meth:`loops`
    可对不同视线方向重复调用且互不影响（不修改内部状态）。
    """

    # ------------------------------------------------------------------
    # 构造与半边结构
    # ------------------------------------------------------------------
    def __init__(self, verts, tris):
        # ---- 基础形状校验 ------------------------------------------------
        try:
            nv = len(verts)
        except TypeError:
            raise InvalidMeshError("verts 必须是顶点序列")
        try:
            nt = len(tris)
        except TypeError:
            raise InvalidMeshError("tris 必须是三角形序列")
        if nv == 0:
            raise InvalidMeshError("顶点数必须大于 0")
        if nt == 0:
            raise InvalidMeshError("三角形数必须大于 0")

        # 复制顶点并校验坐标有限性
        vs = []
        for i, p in enumerate(verts):
            if not hasattr(p, "__len__") or len(p) != 3:
                raise InvalidMeshError("顶点 %d 必须是长度为 3 的坐标" % i)
            x, y, z = p
            if not (isfinite(float(x)) and isfinite(float(y)) and isfinite(float(z))):
                raise InvalidMeshError("顶点 %d 含有非有限坐标（NaN/Inf）" % i)
            vs.append((float(x), float(y), float(z)))

        # 复制三角形并校验索引（非法索引单独报 InvalidIndexError）
        ts = []
        for fi, tri in enumerate(tris):
            if not hasattr(tri, "__len__") or len(tri) != 3:
                raise InvalidMeshError("三角形 %d 必须包含恰好 3 个顶点索引" % fi)
            idx = []
            for a in tri:
                if not _is_int(a):
                    raise InvalidIndexError(
                        "三角形 %d 含非法（非整数）顶点索引 %r" % (fi, a)
                    )
                if a < 0 or a >= nv:
                    raise InvalidIndexError(
                        "三角形 %d 引用了越界顶点索引 %d（合法范围 0..%d）"
                        % (fi, a, nv - 1)
                    )
                idx.append(a)
            if idx[0] == idx[1] or idx[1] == idx[2] or idx[2] == idx[0]:
                raise InvalidMeshError("三角形 %d 是退化三角形（存在重复顶点）" % fi)
            ts.append((idx[0], idx[1], idx[2]))

        self._verts = vs
        self._tris = ts
        self._nv = nv
        self._nf = nt

        # ---- 半边结构（平行数组）----------------------------------------
        # 半边 h 属于面 h // 3，面 f 的三条半边为 3f, 3f+1, 3f+2，
        # 面内下一条为 3f + (k+1) % 3。
        n_he = 3 * nt
        he_origin = [0] * n_he
        he_end = [0] * n_he
        he_face = [0] * n_he
        he_twin = [-1] * n_he
        he_next = [0] * n_he

        # 无向边键 -> 引用该边的半边列表（流形情况下长度 1 或 2）
        edge_halves = {}

        for f, (a, b, c) in enumerate(ts):
            base = 3 * f
            he_origin[base] = a
            he_end[base] = b
            he_origin[base + 1] = b
            he_end[base + 1] = c
            he_origin[base + 2] = c
            he_end[base + 2] = a
            he_face[base] = he_face[base + 1] = he_face[base + 2] = f
            he_next[base] = base + 1
            he_next[base + 1] = base + 2
            he_next[base + 2] = base
            for k in range(3):
                h = base + k
                u, v = he_origin[h], he_end[h]
                edge_halves.setdefault((u, v) if u < v else (v, u), []).append(h)

        # 配对孪生边；被 >2 个面共享的边 => 非流形
        non_manifold = []
        for key, halves in edge_halves.items():
            if len(halves) > 2:
                non_manifold.append(key)
            elif len(halves) == 2:
                h0, h1 = halves
                he_twin[h0] = h1
                he_twin[h1] = h0
        non_manifold.sort()

        self._he_origin = he_origin
        self._he_end = he_end
        self._he_face = he_face
        self._he_twin = he_twin
        self._he_next = he_next
        self._edge_halves = edge_halves
        self._non_manifold_edges = tuple(non_manifold)
        self._is_manifold = not non_manifold

    # ------------------------------------------------------------------
    # 拓扑查询
    # ------------------------------------------------------------------
    def manifold(self):
        """返回网格是否为流形（每条无向边至多属于两个面）。"""
        return self._is_manifold

    def closed(self):
        """返回网格是否为闭合流形（流形且不存在边界边）。"""
        if not self._is_manifold:
            return False
        for halves in self._edge_halves.values():
            if len(halves) == 1:
                return False
        return True

    def halfedges(self):
        """返回半边总数（等于三角形数的 3 倍）。"""
        return len(self._he_origin)

    @property
    def non_manifold_edges(self):
        """非流形边的元组，每项为规范化端点对 ``(u, v)``（u < v）。"""
        return self._non_manifold_edges

    def _require_manifold(self):
        if not self._is_manifold:
            u, v = self._non_manifold_edges[0]
            raise NonManifoldError(
                "非流形网格：边 (%d, %d) 被超过两个面共享（共 %d 个面；"
                "全部非流形边 %d 条）"
                % (u, v, len(self._edge_halves[(u, v)]),
                   len(self._non_manifold_edges))
            )

    # ------------------------------------------------------------------
    # 视空间朝向与轮廓边
    # ------------------------------------------------------------------
    @staticmethod
    def _check_view(view):
        """校验视线方向，返回浮点三元组；NaN/Inf / 非三维 / 零向量均报错。"""
        if not hasattr(view, "__len__") or len(view) != 3:
            raise InvalidViewError("视线方向必须是长度为 3 的向量")
        out = []
        for c in view:
            fc = float(c)
            if not isfinite(fc):
                raise InvalidViewError("视线方向含有非有限分量（NaN/Inf）")
            out.append(fc)
        if out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0:
            raise InvalidViewError("视线方向不能是零向量")
        return out[0], out[1], out[2]

    def _face_signs(self, vx, vy, vz):
        """逐面朝向：+1 正面（朝向观察者），-1 背面，0 侧立（edge-on）。

        判定量为面法线与视线的点积 ``d = dot(cross(p1-p0, p2-p0), view)``，
        侧立容差按两向量长度缩放为 ``|n| |v| * 1e-12``——即归一化
        余弦的绝对误差不超过 :data:`_EDGE_ON_EPS`，与逐边正反面测试
        采用同一容差，保证轮廓集合的保守性。直接使用未归一化点积
        可避免对大坐标法线归一化时引入额外舍入误差。
        """
        vs = self._verts
        vlen = hypot(hypot(vx, vy), vz)
        signs = [0] * self._nf
        for f, (a, b, c) in enumerate(self._tris):
            p0 = vs[a]
            p1 = vs[b]
            p2 = vs[c]
            ux = p1[0] - p0[0]
            uy = p1[1] - p0[1]
            uz = p1[2] - p0[2]
            wx = p2[0] - p0[0]
            wy = p2[1] - p0[1]
            wz = p2[2] - p0[2]
            # cross(u, w) . view
            nx = uy * wz - uz * wy
            ny = uz * wx - ux * wz
            nz = ux * wy - uy * wx
            nlen = hypot(hypot(nx, ny), nz)
            # 退化法线（共线顶点）无法定义朝向：按侧立保守处理
            if nlen == 0.0:
                signs[f] = 0
                continue
            d = nx * vx + ny * vy + nz * vz
            tol = nlen * vlen * _EDGE_ON_EPS
            if d > tol:
                signs[f] = 1
            elif d < -tol:
                signs[f] = -1
            else:
                # |d| <= |n||v| * 1e-12：侧立，保守
                signs[f] = 0
        return signs

    def _silhouette_edges(self, view):
        """核心提取：返回规范化轮廓边列表（按端点对排序，确定且可复现）。

        保守规则——仅当一条边的两个邻接面都存在且严格同向
        （同正面或同背面）时才不是轮廓边；边界边、侧立邻接、
        正反面交界一律纳入轮廓集合。
        """
        vx, vy, vz = self._check_view(view)
        self._require_manifold()
        signs = self._face_signs(vx, vy, vz)

        result = []
        twin = self._he_twin
        face = self._he_face
        for key, halves in self._edge_halves.items():
            s0 = signs[face[halves[0]]]
            if len(halves) == 1:
                # 边界边：缺少邻接面，保守保留
                result.append(key)
                continue
            s1 = signs[face[halves[1]]]
            if s0 == 0 or s1 == 0 or s0 != s1:
                result.append(key)
            # s0 == s1 != 0：严格同向，剔除
        result.sort()
        return result

    def edges(self, view):
        """返回视空间轮廓边列表，每项为端点对 ``(u, v)``（u < v）。

        结果与逐边正反面测试一致：对每条边独立取其邻接面的
        点积符号并按同一保守规则判定，本方法即沿半边邻接逐边
        执行该测试（同一计算路径，无额外容差引入）。
        """
        return self._silhouette_edges(view)

    def loops(self, view):
        """将轮廓边组织为环 / 链。

        返回顶点索引列表的列表：

        * 闭合网格的轮廓边在每个顶点恰有两条，因此每个环首尾相接，
          末顶点等于首顶点；
        * 带边界网格的边界轮廓可能产生端点度数为 1 的开放链。

        遍历基于半边结构提供的边—面邻接，按顶点邻接边的规范化
        次序确定性地配对，结果与 :meth:`edges` 使用相同的轮廓集合。
        """
        edge_list = self._silhouette_edges(view)
        if not edge_list:
            return []

        # 顶点 -> 关联轮廓边 id（按边 id 排序，保证配对确定可复现）
        incident = {}
        for eid, (u, v) in enumerate(edge_list):
            incident.setdefault(u, []).append(eid)
            incident.setdefault(v, []).append(eid)

        used = [False] * len(edge_list)
        loops = []

        # 先处理开放链（存在度数为 1 的端点）
        for start_v, eids in incident.items():
            if len(eids) != 1:
                continue
            eid = eids[0]
            if used[eid]:
                continue
            u, v = edge_list[eid]
            prev_v = start_v
            cur_v = v if u == start_v else u
            chain = [start_v, cur_v]
            used[eid] = True
            while True:
                nxt = None
                for cand in incident[cur_v]:
                    if not used[cand]:
                        nxt = cand
                        break
                if nxt is None:
                    break
                a, b = edge_list[nxt]
                prev_v, cur_v = cur_v, (b if a == cur_v else a)
                chain.append(cur_v)
                used[nxt] = True
            loops.append(chain)

        # 剩余边全部位于闭合环中
        for eid in range(len(edge_list)):
            if used[eid]:
                continue
            u, v = edge_list[eid]
            used[eid] = True
            ring = [u, v]
            prev_v, cur_v = u, v
            while True:
                nxt = None
                for cand in incident[cur_v]:
                    if not used[cand]:
                        nxt = cand
                        break
                if nxt is None:
                    break
                a, b = edge_list[nxt]
                prev_v, cur_v = cur_v, (b if a == cur_v else a)
                ring.append(cur_v)
                used[nxt] = True
            # 闭合环首尾相接：闭合网格中 cur_v 必回到起点 u
            if cur_v != u:
                ring.append(u)
            loops.append(ring)

        loops.sort(key=lambda c: (len(c), c))
        return loops
