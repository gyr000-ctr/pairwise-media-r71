"""foggradient 核心实现（仅标准库）。

梯度雾：密度随高度分段线性，透过率由分段解析积分给出。

- 层（layer）为 (height, density) 节点序列：高度严格递增，密度非负且单调不增。
- 范围外密度按端点值常数外推。
- 透过率 T = exp(-d * ∫[h0,h1] ρ(h) dh)，积分逐段解析求值，
  与数值积分一致（线性段梯形公式即精确解），段边界处天然连续。
- 颜色在 sRGB 与线性空间之间往返转换，混合在线性空间进行。
- 非法输入抛出可区分的 ValueError 子类。
"""

import bisect
import math

__all__ = [
    "FogGradient",
    "FogGradientError",
    "EmptyLayersError",
    "HeightOrderError",
    "NegativeDensityError",
    "NonMonotoneDensityError",
]


class FogGradientError(ValueError):
    """所有非法层配置错误的基类（可区分于其它 ValueError）。"""


class EmptyLayersError(FogGradientError):
    """层序列为空。"""


class HeightOrderError(FogGradientError):
    """高度未严格递增。"""


class NegativeDensityError(FogGradientError):
    """密度为负。"""


class NonMonotoneDensityError(FogGradientError):
    """密度未随高度单调不增。"""


def _finite(value, name):
    """转为 float 并校验为有限数，否则抛出 ValueError。"""
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是实数，得到 {value!r}") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数，得到 {v!r}")
    return v


class FogGradient:
    """分段线性密度梯度雾。"""

    def __init__(self, layers):
        """layers: (height, density) 节点序列，高度严格递增、密度非负单调不增。"""
        try:
            items = list(layers)
        except TypeError as exc:
            raise EmptyLayersError("layers 必须是 (height, density) 序列") from exc
        if not items:
            raise EmptyLayersError("layers 不能为空")

        hs = []
        rhos = []
        prev_h = None
        prev_rho = None
        for idx, item in enumerate(items):
            try:
                h_raw, rho_raw = item
            except (TypeError, ValueError) as exc:
                raise FogGradientError(
                    f"第 {idx} 层不是 (height, density) 对: {item!r}"
                ) from exc
            h = _finite(h_raw, f"第 {idx} 层高度")
            rho = _finite(rho_raw, f"第 {idx} 层密度")
            if rho < 0.0:
                raise NegativeDensityError(f"第 {idx} 层密度为负: {rho!r}")
            if prev_h is not None and h <= prev_h:
                raise HeightOrderError(
                    f"第 {idx} 层高度 {h!r} 未严格大于前一层 {prev_h!r}"
                )
            if prev_rho is not None and rho > prev_rho:
                raise NonMonotoneDensityError(
                    f"第 {idx} 层密度 {rho!r} 大于前一层 {prev_rho!r}，"
                    "密度必须随高度单调不增"
                )
            hs.append(h)
            rhos.append(rho)
            prev_h = h
            prev_rho = rho

        self._hs = hs
        self._rhos = rhos

    # ---------------------------------------------------------------- 密度

    def density(self, h):
        """高度 h 处的密度（分段线性，范围外按端点常数外推）。"""
        h = _finite(h, "h")
        hs = self._hs
        rhos = self._rhos
        i = bisect.bisect_right(hs, h) - 1
        if i < 0:
            return rhos[0]
        if i >= len(hs) - 1:
            return rhos[-1]
        h0 = hs[i]
        r0 = rhos[i]
        return r0 + (rhos[i + 1] - r0) * (h - h0) / (hs[i + 1] - h0)

    # ------------------------------------------------------------ 透过率

    def _integral(self, a, b):
        """∫[a,b] ρ(h) dh（a <= b），逐段解析：线性段梯形公式精确。"""
        hs = self._hs
        rhos = self._rhos
        lo = hs[0]
        hi = hs[-1]
        # 完全在外推区
        if b <= lo:
            return rhos[0] * (b - a)
        if a >= hi:
            return rhos[-1] * (b - a)
        total = 0.0
        if a < lo:
            total += rhos[0] * (lo - a)
            a = lo
        if b > hi:
            total += rhos[-1] * (b - hi)
            b = hi
        # 与 [a, b] 相交的内部段，逐段梯形积分（对线性函数精确）
        i = bisect.bisect_right(hs, a) - 1
        if i < 0:
            i = 0
        n = len(hs) - 1
        while i < n:
            h0 = hs[i]
            h1 = hs[i + 1]
            if h0 >= b:
                break
            x0 = a if a > h0 else h0
            x1 = b if b < h1 else h1
            if x1 > x0:
                r0 = rhos[i]
                r1 = rhos[i + 1]
                inv = 1.0 / (h1 - h0)
                d0 = r0 + (r1 - r0) * (x0 - h0) * inv
                d1 = r0 + (r1 - r0) * (x1 - h0) * inv
                total += 0.5 * (d0 + d1) * (x1 - x0)
            i += 1
        return total

    def transmittance(self, d, h0, h1):
        """透过率 T = exp(-d * ∫[h0,h1] ρ(h) dh)。

        d 为光学深度系数（消光尺度），h0/h1 为高度区间（顺序无关）。
        积分逐段解析求值，段边界处连续。
        """
        d = _finite(d, "d")
        h0 = _finite(h0, "h0")
        h1 = _finite(h1, "h1")
        if h0 > h1:
            h0, h1 = h1, h0
        tau = d * self._integral(h0, h1)
        if tau <= 0.0:
            return 1.0
        return math.exp(-tau)

    # ------------------------------------------------------------ 颜色空间

    @staticmethod
    def to_linear(c):
        """sRGB 分量 → 线性空间。"""
        c = _finite(c, "c")
        if c <= 0.04045:
            return c / 12.92
        return ((c + 0.055) / 1.055) ** 2.4

    @staticmethod
    def from_linear(c):
        """线性空间 → sRGB 分量。"""
        c = _finite(c, "c")
        if c <= 0.0031308:
            return 12.92 * c
        return 1.055 * (c ** (1.0 / 2.4)) - 0.055

    def mix(self, c1, c2, t):
        """在线性空间混合两个 sRGB 颜色 (r, g, b)，再转回 sRGB。"""
        t = _finite(t, "t")
        out = []
        for a, b in zip(c1, c2):
            la = self.to_linear(a)
            lb = self.to_linear(b)
            out.append(self.from_linear(la + (lb - la) * t))
        return tuple(out)
