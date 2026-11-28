"""uvlayout 核心 API（初始未实现，仅标准库）。"""


class UvLayout:
    def __init__(self, padding):
        """构造"""
        raise NotImplementedError

    def pack(self, islands):
        """排布"""
        raise NotImplementedError

    def overlaps(self, rects):
        """重叠数"""
        raise NotImplementedError
