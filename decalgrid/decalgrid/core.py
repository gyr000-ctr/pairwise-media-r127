"""decalgrid 核心 API（初始未实现，仅标准库）。"""


class DecalGrid:
    def __init__(self, cell):
        """构造"""
        raise NotImplementedError

    def add(self, decal, box, t):
        """加贴花"""
        raise NotImplementedError

    def query(self, box):
        """查询"""
        raise NotImplementedError
