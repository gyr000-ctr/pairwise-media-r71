"""uvlayout 核心 API：仅使用 Python 标准库的 2D 矩形包围盒排布。

布局策略
========
1. 对输入岛按尺寸做确定性排序，保证排布结果与输入顺序无关；
2. 在无限大画布上用 skyline bottom-left（天际线左下）算法装箱，
   落点按"排布后包围盒面积"择优，并允许 90° 旋转；
3. 以 ``1 / max(bbox_w, bbox_h)`` 整体归一化，使所有 UV 落入 [0,1]^2；
4. padding 作为岛与岛之间的最小间隙参与装箱。
"""

from collections import deque
import math

__all__ = ["UvLayout"]

_EPS = 1e-12


def _is_real(value):
    """有限的 int/float（排除 bool、NaN、Inf）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class UvLayout:
    def __init__(self, padding):
        """构造。

        Args:
            padding: 岛与岛之间的最小间隙，必须为非负有限实数。
        """
        if not _is_real(padding) or padding < 0.0:
            raise ValueError("padding 必须为非负有限实数")
        self.padding = float(padding)

    # ------------------------------------------------------------------ #
    # 公开 API
    # ------------------------------------------------------------------ #
    def pack(self, islands):
        """将若干 UV 岛的包围盒排布进单位正方形。

        Args:
            islands: 非空序列，元素为 ``(width, height)``，宽高均为正的
                有限实数。

        Returns:
            list[tuple[float, float, float, float]]: 与输入同序的
            ``(x, y, width, height)`` 矩形列表，两两不重叠且整体位于
            [0,1]^2 内。
        """
        boxes = self._validate_islands(islands)
        gap = self.padding

        # 顺序无关：按尺寸确定性排序；同尺寸岛用原始下标兜底，
        # 不影响几何结果（同尺寸矩形互换后排布完全相同）。
        order = sorted(
            range(len(boxes)),
            key=lambda i: (
                -max(boxes[i][0], boxes[i][1]),
                -boxes[i][0],
                -boxes[i][1],
                i,
            ),
        )

        # 天际线段 [x, top, width]，彼此首尾相接、连续铺满 [0, max_x)。
        segs = []
        max_x = 0.0
        max_y = 0.0
        real_right = 0.0
        real_top = 0.0
        placed = [None] * len(boxes)

        for idx in order:
            w, h = boxes[idx]
            x0, y0, rw, rh = self._best_spot(segs, max_x, max_y, w, h, gap)

            segs = self._update_skyline(segs, x0, y0 + rh + gap, rw + gap)
            max_x = max(max_x, x0 + rw + gap)
            max_y = max(max_y, y0 + rh + gap)
            real_right = max(real_right, x0 + rw)
            real_top = max(real_top, y0 + rh)
            placed[idx] = (x0, y0, rw, rh)

        # 整体等比归一化到单位正方形（缩放不改变面积利用率）。
        scale = 1.0 / max(real_right, real_top)
        rects = []
        for x, y, w, h in placed:
            rx = x * scale
            ry = y * scale
            rw = w * scale
            rh = h * scale
            if rx < 0.0:
                rx = 0.0
            if ry < 0.0:
                ry = 0.0
            # 仅消除浮点舍入造成的越界（量级 ~1e-16，远小于 1e-12）。
            if rx + rw > 1.0:
                rw = 1.0 - rx
            if ry + rh > 1.0:
                rh = 1.0 - ry
            rects.append((rx, ry, rw, rh))
        return rects

    def overlaps(self, rects):
        """统计包围盒互相重叠（穿透量 > 1e-12）的矩形对数。"""
        rs = self._validate_rects(rects)
        count = 0
        for i in range(len(rs)):
            ax, ay, aw, ah = rs[i]
            for j in range(i + 1, len(rs)):
                bx, by, bw, bh = rs[j]
                if (
                    ax < bx + bw - _EPS
                    and ax + aw > bx + _EPS
                    and ay < by + bh - _EPS
                    and ay + ah > by + _EPS
                ):
                    count += 1
        return count

    def utilization(self, rects):
        """面积利用率 = 岛总面积 / 排布包围盒面积。

        面积下界决定了该值的理论最优为 1.0；越接近 1 排布越紧凑。
        """
        rs = self._validate_rects(rects)
        if not rs:
            return 0.0
        area = 0.0
        right = 0.0
        top = 0.0
        for x, y, w, h in rs:
            area += w * h
            if x + w > right:
                right = x + w
            if y + h > top:
                top = y + h
        if right <= _EPS or top <= _EPS:
            raise ValueError("rects 退化，无法计算利用率")
        return area / (right * top)

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    def _best_spot(self, segs, max_x, max_y, w, h, gap):
        """在天际线上为 (w,h) 选择最优落点，允许 90° 旋转。

        评分按（新包围盒面积, 新顶高, 落点 y, 落点 x）字典序，
        使排布尽可能紧凑。滑动窗口 + 单调队列，单次 O(len(segs))。
        """
        best = None  # (score, x, y, rw, rh)
        # 两种朝向：(占地宽, 占地高, 实际宽, 实际高)
        orientations = (
            (w + gap, h + gap, w, h),
            (h + gap, w + gap, h, w),
        )
        for bw, bh, rw, rh in orientations:
            k = len(segs)
            j = 0
            acc = 0.0
            dq = deque()  # (seg_index, top)，top 单调递减
            for i in range(k):
                while j < k and acc < bw:
                    sy = segs[j][1]
                    while dq and dq[-1][1] <= sy:
                        dq.pop()
                    dq.append((j, sy))
                    acc += segs[j][2]
                    j += 1

                x0 = segs[i][0]
                if acc >= bw:
                    y0 = dq[0][1]
                else:
                    # 窗口越过 max_x，外侧是 y=0 的地面，仍可放置。
                    y0 = dq[0][1] if dq else 0.0
                nx = max(max_x, x0 + bw)
                ny = max(max_y, y0 + bh)
                score = (nx * ny, ny, y0, x0)
                if best is None or score < best[0]:
                    best = (score, x0, y0, rw, rh)

                # 窗口左沿右移一格。
                acc -= segs[i][2]
                if dq and dq[0][0] == i:
                    dq.popleft()

            # 地面延伸候选：紧贴当前最大右沿、y=0。
            x0 = max_x
            nx = max_x + bw
            ny = max(max_y, bh)
            score = (nx * ny, ny, 0.0, x0)
            if best is None or score < best[0]:
                best = (score, x0, 0.0, rw, rh)

        return best[1], best[2], best[3], best[4]

    @staticmethod
    def _update_skyline(segs, left, new_top, width):
        """在 [left, left+width) 上压入高度 new_top，返回新天际线。"""
        right = left + width
        out = []
        for sx, sy, sw in segs:
            sright = sx + sw
            if sright <= left or sx >= right:
                out.append([sx, sy, sw])
                continue
            if sx < left:
                out.append([sx, sy, left - sx])
            if sright > right:
                out.append([right, sy, sright - right])
        out.append([left, new_top, width])
        out.sort(key=lambda s: s[0])

        merged = []
        for sx, sy, sw in out:
            if (
                merged
                and merged[-1][0] + merged[-1][2] == sx
                and merged[-1][1] == sy
            ):
                merged[-1][2] += sw
            else:
                merged.append([sx, sy, sw])
        return merged

    @staticmethod
    def _validate_islands(islands):
        if not isinstance(islands, (list, tuple)) or len(islands) == 0:
            raise ValueError("islands 必须为非空序列")
        boxes = []
        for island in islands:
            if not isinstance(island, (list, tuple)) or len(island) != 2:
                raise ValueError("每个 UV 岛必须是 (width, height) 二元组")
            w, h = island
            if not _is_real(w) or not _is_real(h) or w <= 0.0 or h <= 0.0:
                raise ValueError("UV 岛的宽高必须为正的有限实数")
            boxes.append((float(w), float(h)))
        return boxes

    @staticmethod
    def _validate_rects(rects):
        if not isinstance(rects, (list, tuple)):
            raise ValueError("rects 必须是矩形序列")
        out = []
        for rect in rects:
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                raise ValueError("每个矩形必须是 (x, y, width, height) 四元组")
            if not all(_is_real(v) for v in rect):
                raise ValueError("矩形坐标必须为有限实数")
            x, y, w, h = rect
            if w < 0.0 or h < 0.0:
                raise ValueError("矩形宽高不能为负")
            out.append((float(x), float(y), float(w), float(h)))
        return out
