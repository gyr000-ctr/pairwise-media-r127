"""meshsilhouette 核心 API（初始未实现，仅标准库）。"""


class Silhouette:
    def __init__(self, verts, tris):
        """构造"""
        raise NotImplementedError

    def edges(self, view):
        """轮廓边"""
        raise NotImplementedError

    def loops(self, view):
        """闭合环"""
        raise NotImplementedError
