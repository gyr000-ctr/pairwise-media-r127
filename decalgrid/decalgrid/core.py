"""decalgrid 核心：网格哈希 + 邻域查询 + 过期淘汰。

实现要点
--------
* 贴花按其轴对齐包围盒 **覆盖的所有格** 插入网格哈希（闭区间语义：边界
  接触也算相交），因此查询只需扫描查询盒覆盖的格，再做精确相交过滤。
* 同一个贴花跨多个格时，查询用集合去重，最终按插入序号排序，顺序确定。
* 过大（跨越海量格）的贴花进入溢出集合，查询时一并扫描，结果仍与暴力
  相交测试完全一致，避免格尺寸极小时枚举爆炸。
* 过期淘汰按时间戳（小根堆）进行，移除贴花时同步从对应格中删除并在格
  为空时删除该格键，因此 ``cells()`` / ``grid()`` 可测地反映清理结果。
* 结果与暴力相交测试完全一致，且不依赖格尺寸（仅候选集不同）。
* 两个下限保护格尺寸的极端情形：单贴花 / 单查询跨越的格数超过上限时，
  该贴花进入溢出集合（查询时补充扫描），该查询退化为全网格扫描；格尺寸
  极小时网格成员关系总量超限，新贴花同样转入溢出集合。两条路径都用同一
  精确谓词过滤，因此结果集合不变。
* 仅使用 Python 标准库。
"""

import heapq
import math
import numbers

__all__ = [
    "DecalGrid",
    "DecalGridError",
    "InvalidCellError",
    "InvalidBoxError",
    "InvalidTimeError",
    "CellSizeError",
    "BoxError",
    "TimeError",
]


class DecalGridError(ValueError):
    """所有非法输入错误的基类（仍可被 ``except ValueError`` 捕获）。"""


class InvalidCellError(DecalGridError):
    """非法格尺寸（必须为有限正数）。"""


class InvalidBoxError(DecalGridError):
    """非法贴花 / 查询范围（必须为 4 个有限数且非倒置）。"""


class InvalidTimeError(DecalGridError):
    """非法时间戳（必须为有限数）。"""


# 便于按语义命名的别名（与上面的异常类型完全同一对象）。
CellSizeError = InvalidCellError
BoxError = InvalidBoxError
TimeError = InvalidTimeError


def _finite_real(value, error, message):
    """校验并转换为有限 float；``bool`` 不视为有效数值。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise error(message)
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise error(message)
    if not math.isfinite(result):
        raise error(message)
    return result


def _parse_box(box, what):
    """校验并返回 ``(x0, y0, x1, y1)`` 四元组（float）。"""
    if isinstance(box, (str, bytes, bytearray)) or not hasattr(box, "__len__"):
        raise InvalidBoxError(
            "invalid %s: expected a sequence of 4 finite numbers, got %r"
            % (what, (box,))
        )
    if len(box) != 4:
        raise InvalidBoxError(
            "invalid %s: expected 4 coordinates, got %d" % (what, len(box))
        )
    try:
        coords = [
            _finite_real(
                v,
                InvalidBoxError,
                "invalid %s: coordinate %r is not a finite number" % (what, (v,)),
            )
            for v in box
        ]
    except InvalidBoxError:
        raise
    except (TypeError, ValueError, OverflowError):
        raise InvalidBoxError("invalid %s: expected 4 finite numbers" % (what,))
    x0, y0, x1, y1 = coords
    if x1 < x0 or y1 < y0:
        raise InvalidBoxError(
            "invalid %s: box is inverted %r" % (what, (x0, y0, x1, y1))
        )
    return (x0, y0, x1, y1)


def _overlaps(a, b):
    """闭区间 AABB 相交测试（边界接触视为相交）。"""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


class DecalGrid:
    """2D 贴花网格哈希。``cell`` 为格边长，必须为有限正实数。"""

    #: 单个贴花最多覆盖的格数；超出则该贴花进入溢出集合（查询时补充扫描）。
    MAX_CELLS_PER_DECAL = 65536
    #: 网格成员关系总量上限（贴花×格）；超出后新贴花转入溢出集合。
    MAX_TOTAL_CELLS = 1000000

    def __init__(self, cell):
        """构造网格。非法格尺寸抛出 :class:`InvalidCellError`。"""
        self._cell = _finite_real(
            cell,
            InvalidCellError,
            "invalid cell size: expected a finite positive number, got %r"
            % (cell,),
        )
        if self._cell <= 0.0:
            raise InvalidCellError(
                "invalid cell size: expected a finite positive number, got %r"
                % (cell,)
            )

        # decal -> [box, timestamp, seq, gen, span, members]
        # span = (ix0, ix1, iy0, iy1)；members = 写入的格数；溢出贴花两者为 None / 0
        self._entries = {}
        # (ix, iy) -> set(decal)
        self._grid = {}
        # 网格成员关系总数（Σ 贴花覆盖格数），用于内存保护
        self._members = 0
        # 跨越过多格、不放入常规网格的贴花
        self._loose = set()
        # 小根堆 (timestamp, gen, decal)，用于 O(log n) 过期
        self._heap = []
        self._seq = 0
        self._gen = 0

    # ------------------------------------------------------------------ 内部
    def _span(self, box, limit=None):
        """返回 box 覆盖的闭区间格范围 ``(ix0, ix1, iy0, iy1)``。

        格数超过 *limit*（默认 :attr:`MAX_CELLS_PER_DECAL`）或数值溢出时
        返回 ``None``。
        """
        cell = self._cell
        try:
            ix0 = math.floor(box[0] / cell)
            ix1 = math.floor(box[2] / cell)
            iy0 = math.floor(box[1] / cell)
            iy1 = math.floor(box[3] / cell)
        except (OverflowError, ValueError):
            return None
        if limit is None:
            limit = self.MAX_CELLS_PER_DECAL
        count = (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
        if count > limit:
            return None
        return int(ix0), int(ix1), int(iy0), int(iy1)

    def _insert_into_grid(self, decal, span):
        """按闭区间语义把贴花写入 span 覆盖的所有格，返回成员格数。

        若单个贴花的格数或网格成员关系总量超过上限，则写入溢出集合并
        返回 ``0``（该贴花不进入常规网格，查询时由 :attr:`_loose` 补充
        扫描）。两条路径共用同一精确谓词，结果集合不变。
        """
        if span is None:
            self._loose.add(decal)
            return 0
        count = (span[1] - span[0] + 1) * (span[3] - span[2] + 1)
        if self._members + count > self.MAX_TOTAL_CELLS:
            # 避免格尺寸极小时内存爆炸。
            self._loose.add(decal)
            return 0
        grid = self._grid
        for key in self._iter_cells(span):
            bucket = grid.get(key)
            if bucket is None:
                grid[key] = {decal}
            else:
                bucket.add(decal)
        self._members += count
        return count

    @staticmethod
    def _iter_cells(span):
        ix0, ix1, iy0, iy1 = span
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                yield (ix, iy)

    def _detach(self, decal):
        """把贴花从所有格 / 溢出集合中移除（空格删除键）。"""
        entry = self._entries.pop(decal)
        span = entry[4]
        members = entry[5]
        if members:
            grid = self._grid
            for key in self._iter_cells(span):
                bucket = grid.get(key)
                if bucket is not None:
                    bucket.discard(decal)
                    if not bucket:
                        del grid[key]
            self._members -= members
        else:
            self._loose.discard(decal)
        return entry

    def _push(self, stamp, gen, decal):
        heapq.heappush(self._heap, (stamp, gen, decal))

    def _query_cell_limit(self):
        """查询允许枚举的格数上限（覆盖格数极多时退化为全网格扫描）。"""
        return max(4096, len(self._grid) * 2)

    # ------------------------------------------------------------------ API
    def add(self, decal, box, t=0.0):
        """加入贴花，返回布尔值（新增 / 更新为 ``True``，完全重复为 ``False``）。

        * 同一 ``decal`` 重复插入会去重：查询结果中始终只出现一次。
        * 同一贴花以相同范围重复插入仅刷新时间戳，返回 ``False``。
        * 同一贴花以不同范围重复插入视为更新（旧格清理、新格写入），
          返回 ``True``，并保留原有插入顺序。
        """
        bounds = _parse_box(box, "decal box")
        stamp = _finite_real(
            t, InvalidTimeError, "invalid timestamp: expected a finite number, got %r" % (t,)
        )
        try:
            hash(decal)
        except TypeError:
            raise TypeError("decal must be hashable, got %r" % (decal,))

        entry = self._entries.get(decal)
        if entry is not None and entry[0] == bounds:
            # 完全重复：去重，仅刷新时间戳（供过期淘汰使用）。
            if entry[1] != stamp:
                entry[1] = stamp
                self._gen += 1
                entry[3] = self._gen
                self._push(stamp, self._gen, decal)
            return False

        if entry is not None:
            seq = entry[2]  # 位置更新保留原插入顺序
            self._detach(decal)
        else:
            seq = self._seq
            self._seq += 1

        span = self._span(bounds)
        self._gen += 1
        gen = self._gen
        members = self._insert_into_grid(decal, span)
        self._entries[decal] = [bounds, stamp, seq, gen, span, members]
        self._push(stamp, gen, decal)
        return True

    def query(self, box):
        """查询与 ``box`` 相交的所有贴花，按插入顺序返回列表。

        只扫描 ``box`` 覆盖的格（跨格贴花在该格内是同一对象引用，用集合
        去重），再按闭区间 AABB 谓词精确过滤。结果与按插入顺序的暴力
        相交测试逐项一致，且与格尺寸无关。
        """
        bounds = _parse_box(box, "query box")
        span = self._span(bounds, limit=self._query_cell_limit())
        seen = set()
        if span is not None:
            grid = self._grid
            for key in self._iter_cells(span):
                bucket = grid.get(key)
                if bucket:
                    seen.update(bucket)
        else:
            # 查询盒覆盖的格数过多：退化为扫描全部格（结果不变）。
            for bucket in self._grid.values():
                seen.update(bucket)
        if self._loose:
            seen.update(self._loose)

        entries = self._entries
        hits = [
            (entries[decal][2], decal)
            for decal in seen
            if _overlaps(entries[decal][0], bounds)
        ]
        hits.sort(key=lambda item: item[0])
        return [decal for _, decal in hits]

    def evict(self, t):
        """淘汰时间戳 ``<= t`` 的贴花，返回被淘汰的数量。

        被淘汰贴花所占的格会被清空；变空的格键从网格中删除。
        """
        now = _finite_real(
            t, InvalidTimeError, "invalid timestamp: expected a finite number, got %r" % (t,)
        )
        heap = self._heap
        entries = self._entries
        removed = 0
        while heap and heap[0][0] <= now:
            stamp, gen, decal = heapq.heappop(heap)
            entry = entries.get(decal)
            if entry is None:
                continue  # 已被淘汰
            if entry[1] != stamp or entry[3] != gen:
                continue  # 陈旧堆项（同贴花已刷新 / 更新）
            self._detach(decal)
            removed += 1
        return removed

    def size(self):
        """当前活跃贴花数量（去重后）。"""
        return len(self._entries)

    def cells(self):
        """当前被占用的格数量。"""
        return len(self._grid)

    def grid(self):
        """返回网格哈希的浅拷贝：``{(ix, iy): [decal, ...]}``（格内按插入序）。"""
        entries = self._entries
        return {
            key: sorted(bucket, key=lambda d: entries[d][2])
            for key, bucket in self._grid.items()
        }
