"""decalblend —— 贴花颜色混合（alpha 累积）与法线 whiteout 混合。

仅使用 Python 标准库。

数据约定
--------
* 底图 / 贴花颜色：3 元组 ``(r, g, b)``，每个分量在 ``[0, 1]``。
* 单个贴花：``(color, alpha, depth)``，其中 ``alpha`` 在 ``[0, 1]``，
  ``depth`` 为有限实数；**depth 越小表示越靠近观察者（越靠前）**。
* :meth:`DecalBlend.blend` 返回 3 元组 ``tuple[float, float, float]``。

混合规则
--------
贴花按 depth 由近到远（前 → 后）排序，并以解析 over 算子累积::

    T = 1
    acc = 0
    for layer in layers_front_to_back:
        w = layer.alpha * T
        acc += w * layer.color
        T -= w
    out = acc + T * base

该式与逐层 ``over`` 嵌套展开在解析上完全等价，浮点误差远小于 1e-12。
所有贴花 alpha 为 0 时有 ``out == base``（精确）。

层数上限通过构造参数 ``max_layers`` 配置；超出时丢弃 depth 最大的层
（即最远的层），同 depth 时保持输入顺序（稳定排序）。

法线
----
whiteout 混合::

    n = normalize((a.x + b.x, a.y + b.y, a.z * b.z))

零向量退化为 ``(0, 0, 1)``。结果每个分量均为 float，模长误差 < 1e-9。
"""

import math

__all__ = ["DecalBlend", "LayerCountError"]

_INF = float("inf")

# 层系数缓存的最大条目数；超过即整体清空，避免无界增长。
_CACHE_LIMIT = 512


class LayerCountError(ValueError, TypeError):
    """非法的层数上限。

    同时继承 :class:`ValueError` 与 :class:`TypeError`，便于调用方把
    "层数配置错误" 与其他数据错误（普通 ``ValueError``）区分开。
    """


def _check_max_layers(max_layers):
    """校验并规整层数上限，返回 int。"""
    if isinstance(max_layers, bool):
        raise LayerCountError("层数上限必须是正整数，而不是布尔值: %r" % (max_layers,))
    if isinstance(max_layers, int):
        value = max_layers
    elif isinstance(max_layers, float):
        if not max_layers.is_integer():
            raise LayerCountError("层数上限必须是整数: %r" % (max_layers,))
        value = int(max_layers)
    else:
        raise LayerCountError("层数上限必须是整数: %r" % (max_layers,))
    if value < 1:
        raise LayerCountError("层数上限必须 >= 1，实际为 %r" % (max_layers,))
    return value


def _as_float(value):
    """把数值转 float；拒绝 bool 与非数值，返回 None 表示非法。"""
    if type(value) is float:
        return value
    if type(value) is bool:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _layer_key(layer):
    return (layer[0], layer[5])


class DecalBlend:
    """多层贴花混合器。

    :param max_layers: 参与的贴花层数上限（正整数）。
        超过时丢弃 depth 最大的层（最远的层）。
    """

    __slots__ = ("max_layers", "_cache")

    def __init__(self, max_layers):
        self.max_layers = _check_max_layers(max_layers)
        # 贴花栈 → 线性算子缓存，令固定贴花覆盖大量像素时接近纯算术开销。
        self._cache = {}

    # -- 内部 ---------------------------------------------------------
    @staticmethod
    def _items(decals):
        try:
            return tuple(decals)
        except TypeError:
            raise ValueError("decals 必须是可迭代的层序列") from None

    def _validated(self, items):
        """校验每一层，返回按 (depth, 输入序号) 升序的
        ``(depth, r, g, b, alpha, index)`` 列表（未截断）。"""
        layers = []
        append = layers.append
        try:
            for i, entry in enumerate(items):
                if len(entry) != 3:
                    raise ValueError(
                        "decals[%d] 必须是 (color, alpha, depth) 三元组" % i)
                color = entry[0]
                if len(color) != 3:
                    raise ValueError(
                        "decals[%d].color 必须是 (r, g, b) 三元组" % i)
                r = _as_float(color[0])
                g = _as_float(color[1])
                b = _as_float(color[2])
                if r is None or g is None or b is None:
                    raise ValueError("decals[%d].color 分量必须是数值" % i)
                if not (0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0):
                    raise ValueError("decals[%d].color 的分量必须在 [0, 1] 内" % i)
                a = _as_float(entry[1])
                if a is None:
                    raise ValueError("decals[%d].alpha 必须是数值" % i)
                if not (0.0 <= a <= 1.0):
                    raise ValueError("decals[%d].alpha 必须在 [0, 1] 内" % i)
                d = _as_float(entry[2])
                if d is None:
                    raise ValueError("decals[%d].depth 必须是数值" % i)
                if not (-_INF < d < _INF):
                    raise ValueError("decals[%d].depth 必须是有限数" % i)
                append((d, r, g, b, a, i))
        except (TypeError, IndexError, KeyError):
            raise ValueError("decals 中存在无法解析的层") from None
        layers.sort(key=_layer_key)
        return layers

    def _coeffs(self, items):
        """返回 ``(Wr, Wg, Wb, T)``：颜色累积量与剩余透过权重。

        与底图无关，故同一贴花栈覆盖多个像素时可直接复用。对可哈希的
        贴花栈按值缓存；数值相等即复用，结果逐位一致。
        """
        try:
            key = items
            hit = self._cache.get(key)
        except TypeError:
            key = None
            hit = None
        if hit is not None:
            return hit

        layers = self._validated(items)
        limit = self.max_layers
        if len(layers) > limit:
            del layers[limit:]
        acc_r = acc_g = acc_b = 0.0
        t = 1.0
        for _, r, g, b, a, _ in layers:
            w = a * t
            acc_r += w * r
            acc_g += w * g
            acc_b += w * b
            t -= w
        coeffs = (acc_r, acc_g, acc_b, t)
        if key is not None:
            cache = self._cache
            if len(cache) >= _CACHE_LIMIT:
                cache.clear()
            cache[key] = coeffs
        return coeffs

    @staticmethod
    def _parse_base(base):
        try:
            if len(base) != 3:
                raise ValueError
            r = _as_float(base[0])
            g = _as_float(base[1])
            b = _as_float(base[2])
        except (TypeError, IndexError, KeyError):
            raise ValueError("base 必须是长度为 3 的 (r, g, b) 序列") from None
        if r is None or g is None or b is None:
            raise ValueError("base 的分量必须是数值")
        if not (0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0):
            raise ValueError("base 的分量必须在 [0, 1] 内")
        return r, g, b

    # -- 公共 API ------------------------------------------------------
    def layers_used(self, decals):
        """返回实际参与混合的层，按由近到远排列（长度不超过 max_layers）。

        条目为原始输入对象；同 depth 时保持输入顺序。
        """
        items = self._items(decals)
        layers = self._validated(items)
        limit = self.max_layers
        if len(layers) > limit:
            del layers[limit:]
        return [items[layer[5]] for layer in layers]

    def blend(self, base, decals):
        """把贴花按 alpha 由近到远合成到底图上，返回新的 ``(r, g, b)``。

        贴花超过 ``max_layers`` 时丢弃最远的层。
        """
        br, bg, bb = self._parse_base(base)
        items = self._items(decals)
        acc_r, acc_g, acc_b, t = self._coeffs(items)
        out_r = acc_r + t * br
        out_g = acc_g + t * bg
        out_b = acc_b + t * bb
        # 合法输入下已在 [0, 1]；仅消除极小浮点越界。
        if out_r < 0.0:
            out_r = 0.0
        elif out_r > 1.0:
            out_r = 1.0
        if out_g < 0.0:
            out_g = 0.0
        elif out_g > 1.0:
            out_g = 1.0
        if out_b < 0.0:
            out_b = 0.0
        elif out_b > 1.0:
            out_b = 1.0
        return (out_r, out_g, out_b)

    def normal(self, a, b):
        """whiteout 法线混合：``normalize(a.xy + b.xy, a.z * b.z)``。"""
        try:
            if len(a) != 3 or len(b) != 3:
                raise ValueError
            ax = _as_float(a[0])
            ay = _as_float(a[1])
            az = _as_float(a[2])
            bx = _as_float(b[0])
            by = _as_float(b[1])
            bz = _as_float(b[2])
        except (TypeError, IndexError, KeyError):
            raise ValueError("法线必须是长度为 3 的数值序列") from None
        if (ax is None or ay is None or az is None
                or bx is None or by is None or bz is None):
            raise ValueError("法线分量必须是数值")
        for v in (ax, ay, az, bx, by, bz):
            if not (-_INF < v < _INF):
                raise ValueError("法线分量必须是有限数")
        x = ax + bx
        y = ay + by
        z = az * bz
        length = math.sqrt(x * x + y * y + z * z)
        if length == 0.0:
            return (0.0, 0.0, 1.0)
        inv = 1.0 / length
        return (x * inv, y * inv, z * inv)
