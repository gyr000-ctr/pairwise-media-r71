"""vertexmorph 核心 API（仅使用 Python 标准库）。

顶点变形目标混合：目标以增量（delta = target - base）形式存储，混合时按
``base + sum(w_i * delta_i)`` 叠加。由于 ``base`` 隐含权重 ``1 - sum(w_i)``，
当权重和为 1 时结果就是各目标的线性混合；权重全为 0 时精确等于基础网格。

法线由三角形面法线按面积（叉积模长）加权累加到顶点后归一化得到。三角形
翻转检测以基础网格的绕序为参考：变形后三角面法线方向相反（点积 < 0）即
计为一次翻转，也就是法线朝内。
"""

import math
import operator
from collections.abc import Mapping

__all__ = [
    "VertexMorph",
    "VertexMorphError",
    "InvalidBaseMesh",
    "InvalidTargetSet",
    "InvalidTargetCount",
    "InvalidTargetVertexCount",
    "InvalidWeights",
    "InvalidMesh",
    "InvalidFace",
]


# ---------------------------------------------------------------------------
# 可区分的错误类型
#
# 全部继承 ValueError，既满足调用方按 ValueError 捕获的惯例，又可以通过
# 具体类型 / 消息区分不同的非法输入。
# ---------------------------------------------------------------------------


class VertexMorphError(ValueError):
    """vertexmorph 所有输入错误的基类。"""


class InvalidBaseMesh(VertexMorphError):
    """基础网格不合法（为空、顶点不是有限三元组等）。"""


class InvalidTargetSet(VertexMorphError):
    """目标集合不合法（为空、元素不是合法的目标/增量数组等）。"""


class InvalidTargetCount(VertexMorphError):
    """目标数量不合法（例如一个目标都没有）。"""


class InvalidTargetVertexCount(VertexMorphError):
    """某个目标/增量的顶点数与基础网格不一致。"""


class InvalidWeights(VertexMorphError):
    """权重不合法（数量、类型、取值范围或总和）。"""


class InvalidMesh(VertexMorphError):
    """法线 / 翻转检测的输入网格不合法。"""


class InvalidFace(VertexMorphError):
    """面索引不合法（不是三元组、越界等）。"""


# ---------------------------------------------------------------------------
# 数值与输入校验辅助
# ---------------------------------------------------------------------------

_SUM_TOL = 1e-12


def _finite_float(value, exc, message):
    """把实数转成有限 float；bool、字符串、复数、NaN/Inf 均拒绝。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc(message)
    result = float(value)
    if not math.isfinite(result):
        raise exc(message)
    return result


def _as_vertex(value, exc, message):
    if isinstance(value, (str, bytes)):
        raise exc(message)
    try:
        length = len(value)
    except TypeError:
        raise exc(message) from None
    if length != 3:
        raise exc(message)
    return (
        _finite_float(value[0], exc, message),
        _finite_float(value[1], exc, message),
        _finite_float(value[2], exc, message),
    )


def _as_vertex_seq(values, exc, message):
    if isinstance(values, (str, bytes)):
        raise exc(message)
    try:
        iterator = iter(values)
    except TypeError:
        raise exc(message) from None
    result = []
    for value in iterator:
        result.append(_as_vertex(value, exc, message))
    return tuple(result)


def _as_index(value, upper, message):
    if isinstance(value, bool):
        raise InvalidFace(message)
    try:
        index = operator.index(value)
    except TypeError:
        raise InvalidFace(message) from None
    if index < 0 or index >= upper:
        raise InvalidFace(message)
    return index


def _as_faces(faces, vertex_count):
    if isinstance(faces, (str, bytes)):
        raise InvalidMesh("faces must be a sequence of index triples")
    try:
        iterator = iter(faces)
    except TypeError:
        raise InvalidMesh("faces must be a sequence of index triples") from None
    result = []
    for face in iterator:
        if isinstance(face, (str, bytes)):
            raise InvalidFace("each face must be a triple of vertex indices")
        try:
            length = len(face)
        except TypeError:
            raise InvalidFace("each face must be a triple of vertex indices") from None
        if length != 3:
            raise InvalidFace("each face must be a triple of vertex indices")
        result.append(
            (
                _as_index(face[0], vertex_count, "face index out of range"),
                _as_index(face[1], vertex_count, "face index out of range"),
                _as_index(face[2], vertex_count, "face index out of range"),
            )
        )
    return tuple(result)


def _face_cross(verts, face):
    """返回三角面的未归一化法线（= 2 * 面积 * 单位法线）。"""
    a, b, c = face
    ax, ay, az = verts[a]
    bx, by, bz = verts[b]
    cx, cy, cz = verts[c]
    ux = bx - ax
    uy = by - ay
    uz = bz - az
    vx = cx - ax
    vy = cy - ay
    vz = cz - az
    return (
        uy * vz - uz * vy,
        uz * vx - ux * vz,
        ux * vy - uy * vx,
    )


# ---------------------------------------------------------------------------
# 核心实现
# ---------------------------------------------------------------------------


class VertexMorph:
    """顶点变形目标混合器。

    参数
    ----
    base:
        基础网格，非空的三元组序列。
    targets:
        目标网格序列。默认每个目标是完整顶点数组，形状与 ``base`` 相同；
        构造时会转换成增量（``target - base``）存储。传入 ``deltas=True``
        或使用 :meth:`from_deltas` 时，``targets`` 参数被当作增量数组。
        增量也可以是 ``{顶点索引: (dx, dy, dz)}`` 形式的稀疏字典。
    deltas:
        为 True 时把 ``targets`` 解释为增量而非完整目标。
    mode:
        兼容用的显式模式，``"targets"`` / ``"deltas"``。
    """

    def __init__(self, base, targets=None, *, deltas=False, mode=None):
        if mode is not None:
            if mode in ("deltas", "delta"):
                deltas = True
            elif mode not in ("targets", "target"):
                raise InvalidTargetSet("mode must be 'targets' or 'deltas'")

        # ---- 基础网格 -------------------------------------------------
        if base is None:
            raise InvalidBaseMesh("base mesh is required")
        base_verts = _as_vertex_seq(base, InvalidBaseMesh, "invalid base vertex")
        if not base_verts:
            raise InvalidBaseMesh("base mesh must contain at least one vertex")

        # ---- 目标 / 增量 ---------------------------------------------
        if targets is None:
            raise InvalidTargetSet("at least one morph target is required")
        if isinstance(targets, Mapping):
            # 单个稀疏增量目标。
            targets = [targets]
        elif isinstance(targets, (str, bytes)):
            raise InvalidTargetSet("targets must be a sequence of vertex arrays")
        else:
            try:
                targets = list(targets)
            except TypeError:
                raise InvalidTargetSet(
                    "targets must be a sequence of vertex arrays"
                ) from None
        if not targets:
            raise InvalidTargetSet("at least one morph target is required")

        delta_list = []
        for target_index, target in enumerate(targets):
            if isinstance(target, Mapping):
                delta_list.append(
                    self._sparse_delta(
                        target, base_verts, target_index, len(targets)
                    )
                )
                continue

            if deltas:
                delta = _as_vertex_seq(
                    target,
                    InvalidTargetSet,
                    "invalid delta vertex for target %d" % target_index,
                )
                if len(delta) != len(base_verts):
                    raise InvalidTargetVertexCount(
                        "target %d has %d vertices, base has %d"
                        % (target_index, len(delta), len(base_verts))
                    )
                delta_list.append(delta)
            else:
                target_verts = _as_vertex_seq(
                    target,
                    InvalidTargetSet,
                    "invalid target vertex for target %d" % target_index,
                )
                if len(target_verts) != len(base_verts):
                    raise InvalidTargetVertexCount(
                        "target %d has %d vertices, base has %d"
                        % (target_index, len(target_verts), len(base_verts))
                    )
                delta_list.append(
                    tuple(
                        (
                            tv[0] - bv[0],
                            tv[1] - bv[1],
                            tv[2] - bv[2],
                        )
                        for tv, bv in zip(target_verts, base_verts)
                    )
                )

        self._base = base_verts
        self._deltas = tuple(delta_list)
        self._targets = len(delta_list)

    # -- 构造辅助 ---------------------------------------------------------

    @staticmethod
    def _sparse_delta(mapping, base_verts, target_index, target_count):
        delta = [(0.0, 0.0, 0.0)] * len(base_verts)
        for key, value in mapping.items():
            try:
                index = operator.index(key)
            except TypeError:
                raise InvalidTargetSet(
                    "target %d has a non-integer sparse index" % target_index
                ) from None
            if isinstance(key, bool) or index < 0 or index >= len(base_verts):
                raise InvalidTargetVertexCount(
                    "target %d sparse index %r out of range for base of %d vertices"
                    % (target_index, key, len(base_verts))
                )
            delta[index] = _as_vertex(
                value,
                InvalidTargetSet,
                "invalid sparse delta for target %d at vertex %d"
                % (target_index, index),
            )
        return tuple(delta)

    @classmethod
    def from_deltas(cls, base, deltas):
        """直接用增量数组构造（与传入完整目标等价）。"""
        return cls(base, deltas, deltas=True)

    # 兼容常见命名。
    @classmethod
    def from_delta(cls, base, deltas):
        return cls.from_deltas(base, deltas)

    @classmethod
    def with_deltas(cls, base, deltas):
        return cls.from_deltas(base, deltas)

    # -- 只读属性 ---------------------------------------------------------

    @property
    def vertex_count(self):
        return len(self._base)

    @property
    def target_count(self):
        return self._targets

    @property
    def base(self):
        return self._base

    def deltas(self, sparse=False):
        """返回存储的增量。

        ``sparse=True`` 时，每个目标返回 ``{顶点索引: (dx,dy,dz)}`` 的形式，
        仅包含非零增量，便于压缩存储。
        """
        if not sparse:
            return [list(target) for target in self._deltas]
        sparse_targets = []
        for target in self._deltas:
            sparse_targets.append(
                {
                    index: value
                    for index, value in enumerate(target)
                    if value[0] != 0.0 or value[1] != 0.0 or value[2] != 0.0
                }
            )
        return sparse_targets

    def target(self, index):
        """由 ``base + delta`` 重建第 ``index`` 个目标的顶点。"""
        try:
            target_index = operator.index(index)
        except TypeError:
            raise InvalidTargetSet("target index must be an integer") from None
        if target_index < 0 or target_index >= self._targets:
            raise InvalidTargetCount(
                "target index %d out of range for %d targets"
                % (target_index, self._targets)
            )
        return [
            (
                base[0] + delta[0],
                base[1] + delta[1],
                base[2] + delta[2],
            )
            for base, delta in zip(self._base, self._deltas[target_index])
        ]

    def targets(self):
        """由增量重建全部目标（每项为 ``(index, vertices)`` 的列表）。"""
        return [self.target(index) for index in range(self._targets)]

    # -- 混合 -------------------------------------------------------------

    def _check_weights(self, weights):
        if isinstance(weights, (str, bytes)):
            raise InvalidWeights("weights must be a sequence of numbers")
        try:
            values = list(weights)
        except TypeError:
            raise InvalidWeights("weights must be a sequence of numbers") from None
        if len(values) != self._targets:
            raise InvalidWeights(
                "weight count %d does not match target count %d"
                % (len(values), self._targets)
            )
        result = []
        total = 0.0
        for weight in values:
            w = _finite_float(weight, InvalidWeights, "weight must be a finite number")
            if w < 0.0:
                raise InvalidWeights("weights must be non-negative")
            if w > 1.0:
                raise InvalidWeights("each weight must be <= 1")
            total += w
            result.append(w)
        # 基础网格的隐含权重为 1 - total，因此总权重不能超过 1。
        if total > 1.0 + _SUM_TOL:
            raise InvalidWeights(
                "weights sum to %.17g, must be <= 1" % total
            )
        # 总权重在 1 附近时，消除浮点累计带来的微小超额，保证
        # base + sum(w * delta) 与逐目标全量混合一致。
        if total > 1.0:
            scale = 1.0 / total
            result = [w * scale for w in result]
        return result

    def blend(self, weights):
        """按权重混合，返回新的顶点列表（不修改内部状态）。

        结果等价于 ``base * (1 - sum(w)) + sum(w_i * target_i)``，因此：

        * 全部权重为 0 时精确等于基础网格；
        * 权重和为 1 时是各目标的线性混合；
        * 单目标、权重为 1 时退化为该目标（误差在 1e-12 内）。
        """
        values = self._check_weights(weights)
        active = [
            (weight, delta)
            for weight, delta in zip(values, self._deltas)
            if weight != 0.0
        ]
        if not active:
            return list(self._base)

        result = self._base
        for weight, delta in active:
            result = [
                (
                    x + weight * dx,
                    y + weight * dy,
                    z + weight * dz,
                )
                for (x, y, z), (dx, dy, dz) in zip(result, delta)
            ]
        return list(result)

    # -- 法线 -------------------------------------------------------------

    @staticmethod
    def _mesh_and_faces(verts, faces):
        if verts is None:
            raise InvalidMesh("vertices are required")
        vertices = _as_vertex_seq(verts, InvalidMesh, "invalid vertex")
        if not vertices:
            raise InvalidMesh("mesh must contain at least one vertex")
        face_list = _as_faces(faces, len(vertices))
        return vertices, face_list

    @staticmethod
    def face_normals(verts, faces):
        """返回每个三角面的未归一化法线（模长 = 2 * 三角形面积）。"""
        vertices, face_list = VertexMorph._mesh_and_faces(verts, faces)
        return [_face_cross(vertices, face) for face in face_list]

    @staticmethod
    def normals(verts, faces):
        """按面积加权重算逐顶点法线，返回单位向量列表。

        对每个三角形取叉积 ``(b-a) x (c-a)``（其模长正比于面积），累加到
        三个顶点上，最后归一化。没有相邻面的顶点返回零向量。
        """
        vertices, face_list = VertexMorph._mesh_and_faces(verts, faces)
        count = len(vertices)
        nx = [0.0] * count
        ny = [0.0] * count
        nz = [0.0] * count

        for face in face_list:
            fx, fy, fz = _face_cross(vertices, face)
            a, b, c = face
            nx[a] += fx
            ny[a] += fy
            nz[a] += fz
            nx[b] += fx
            ny[b] += fy
            nz[b] += fz
            nx[c] += fx
            ny[c] += fy
            nz[c] += fz

        result = []
        for i in range(count):
            x = nx[i]
            y = ny[i]
            z = nz[i]
            length = math.sqrt(x * x + y * y + z * z)
            if length > 0.0:
                inv = 1.0 / length
                result.append((x * inv, y * inv, z * inv))
            else:
                result.append((0.0, 0.0, 0.0))
        return result

    # -- 翻转检测 ---------------------------------------------------------

    def count_flips(self, verts, faces):
        """统计相对基础网格绕序发生翻转（法线朝内）的三角形数量。

        以基础网格在同一组面索引下的几何法线为参考。变形后三角形法线与
        参考法线点积为负即计入翻转；退化（零面积）三角形不计入。
        """
        vertices, face_list = self._mesh_and_faces(verts, faces)
        flipped = 0
        for face in face_list:
            rx, ry, rz = _face_cross(self._base, face)
            dx, dy, dz = _face_cross(vertices, face)
            if rx * dx + ry * dy + rz * dz < 0.0:
                flipped += 1
        return flipped

    # 常见别名。`flipped` / `flipped_count` / `flips` / `flip_count`
    # 既接受权重（先混合再检测），也接受顶点数组（直接检测）。
    def flipped(self, weights_or_verts, faces):
        return self._flipped_dispatch(weights_or_verts, faces)

    def flipped_count(self, weights_or_verts, faces):
        return self._flipped_dispatch(weights_or_verts, faces)

    def flips(self, weights_or_verts, faces):
        return self._flipped_dispatch(weights_or_verts, faces)

    def flip_count(self, weights_or_verts, faces):
        return self._flipped_dispatch(weights_or_verts, faces)

    def _flipped_dispatch(self, weights_or_verts, faces):
        if self._looks_like_vertices(weights_or_verts):
            verts = weights_or_verts
        else:
            verts = self.blend(weights_or_verts)
        return self.count_flips(verts, faces)

    @staticmethod
    def _looks_like_vertices(value):
        if isinstance(value, (str, bytes)):
            return False
        try:
            first = next(iter(value))
        except (TypeError, StopIteration):
            return False
        if isinstance(first, (str, bytes)):
            return False
        try:
            return len(first) == 3
        except TypeError:
            return False

    def blend_normals(self, weights, faces):
        """混合顶点并重算法线，返回 ``(vertices, normals, flipped)``。"""
        verts = self.blend(weights)
        normals = self.normals(verts, faces)
        flipped = self.count_flips(verts, faces)
        return verts, normals, flipped
