"""decalblend 核心 API（初始未实现，仅标准库）。"""


class DecalBlend:
    def __init__(self, max_layers):
        """构造"""
        raise NotImplementedError

    def blend(self, base, decals):
        """混合"""
        raise NotImplementedError

    def normal(self, a, b):
        """法线混合"""
        raise NotImplementedError
