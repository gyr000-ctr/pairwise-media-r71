"""foggradient 核心 API（初始未实现，仅标准库）。"""


class FogGradient:
    def __init__(self, layers):
        """构造"""
        raise NotImplementedError

    def density(self, h):
        """密度"""
        raise NotImplementedError

    def transmittance(self, d, h0, h1):
        """透过率"""
        raise NotImplementedError
