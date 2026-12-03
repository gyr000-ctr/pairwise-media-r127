"""hairsim 核心 API（初始未实现，仅标准库）。"""


class HairSim:
    def __init__(self, segs, rest, iters):
        """构造"""
        raise NotImplementedError

    def step(self, dt, gravity):
        """步进"""
        raise NotImplementedError

    def residual(self):
        """约束残差"""
        raise NotImplementedError
