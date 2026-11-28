"""lightprobesolve 核心 API（初始未实现，仅标准库）。"""


class ProbeSolve:
    def __init__(self, basis, prior):
        """构造"""
        raise NotImplementedError

    def solve(self, samples):
        """求解"""
        raise NotImplementedError

    def residual(self):
        """残差"""
        raise NotImplementedError
