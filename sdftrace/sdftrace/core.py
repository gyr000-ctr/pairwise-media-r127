"""sdftrace 核心 API（初始未实现，仅标准库）。"""


class SdfTrace:
    def __init__(self, max_steps, max_dist):
        """构造"""
        raise NotImplementedError

    def trace(self, o, d, sdf):
        """追踪"""
        raise NotImplementedError

    def steps(self):
        """步数"""
        raise NotImplementedError
