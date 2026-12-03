"""clothpin 核心 API（初始未实现，仅标准库）。"""


class ClothPin:
    def __init__(self, w, h, iters):
        """构造"""
        raise NotImplementedError

    def pin(self, idx):
        """钉固"""
        raise NotImplementedError

    def step(self, dt):
        """步进"""
        raise NotImplementedError
