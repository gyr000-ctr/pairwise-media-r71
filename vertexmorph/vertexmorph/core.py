"""vertexmorph 核心 API（初始未实现，仅标准库）。"""


class VertexMorph:
    def __init__(self, base, targets):
        """构造"""
        raise NotImplementedError

    def blend(self, weights):
        """混合"""
        raise NotImplementedError

    def normals(self, verts, faces):
        """法线"""
        raise NotImplementedError
