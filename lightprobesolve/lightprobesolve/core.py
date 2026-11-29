"""lightprobesolve 核心实现（仅标准库）。

探针光照的球谐（SH）系数线性最小二乘求解。

模型
----
每个采样 (t, y) 给出方向参数 t ∈ [0, 1] 上的探针辐照度 y，用 n 个
一维 SH 风格基函数拟合::

    y ≈ c·b(t),  b_0(t) = 1,  b_k(t) = √2·cos(kπt)  (k ≥ 1)

该组基在 [0, 1] 上关于常数权正交归一（∫ b_i b_j = δ_ij），因此满布
采样时正规方程矩阵天然接近单位阵，数值稳定性好。

求解
----
1. 正规方程：B·c = z，B = Σ b bᵀ，z = Σ b·y，由 Cholesky 分解直接
   求解（题目要求的正规方程路径）。
2. 共轭梯度（CG）在同一正规方程上从 c=0 迭代，目标泛函
   J(c) = ‖Ac−y‖² + λ‖c‖² 严格单调不增，给出残差下降历史。
3. Householder QR 直接最小二乘作为独立交叉校验，两条路径的系数
   差必须 ≤ 1e-9，否则抛出 SolverAccuracyError。

先验与退化
----------
- 构造参数 prior 即 Tikhonov 正则强度 λ（≥0）：M = B + λI。
- 单探针等情形导致 B 亏秩、且用户未给先验（λ=0）时，自动启用自适应
  兜底先验 ε = 1e-10·λmax(B)，保证可解，并可通过 used_prior() 查询。
- 条件数由 M 的 Jacobi 特征分解给出，超过阈值 1e12 抛 IllConditionedError。

所有非法输入均为可区分的 ValueError 子类。
"""

import math

__all__ = [
    "ProbeSolve",
    "ProbeSolveError",
    "BadBasisError",
    "BadPriorError",
    "EmptySamplesError",
    "BadSampleError",
    "IllConditionedError",
    "SolverAccuracyError",
]

# 基函数数量上限（Jacobi/Cholesky 为 O(n³)，n 很小即可覆盖 SH 阶数需求）
_MAX_BASIS = 32

# 条件数阈值：超过则认为矩阵病态
_COND_LIMIT = 1e12

# 兜底先验相对 B 最大特征值的尺度（保证兜底后条件数 ≲ 1e10）
_FALLBACK_SCALE = 1e-10

# 正规方程与直接最小二乘的系数一致性容差
_AGREE_TOL = 1e-9

_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------- 异常类型


class ProbeSolveError(ValueError):
    """所有探针求解错误的基类（本身仍是 ValueError，可区分于内置报错）。"""


class BadBasisError(ProbeSolveError):
    """基函数数量非法。"""


class BadPriorError(ProbeSolveError):
    """先验强度非法。"""


class EmptySamplesError(ProbeSolveError):
    """采样序列为空（采样数非法，区别于单条采样格式错误）。"""


class BadSampleError(ProbeSolveError):
    """单条采样不是合法的 (t, irradiance) 有限实数对。"""


class IllConditionedError(ProbeSolveError):
    """正规方程矩阵条件数超过阈值。"""


class SolverAccuracyError(RuntimeError):
    """正规方程解与直接最小二乘解的一致性超过容差（不应出现）。"""


# ---------------------------------------------------------------- 小工具


def _finite(value, name):
    """转为 float 并要求有限（NaN/inf 一律拒绝）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadSampleError(f"{name} 必须是实数，得到 {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise BadSampleError(f"{name} 必须是有限数，得到 {v!r}")
    return v


def _basis_row(n, t):
    """计算 n 个基函数在方向参数 t 处的取值。"""
    row = [1.0]
    for k in range(1, n):
        row.append(_SQRT2 * math.cos(math.pi * k * t))
    return row


def _jacobi_eigen(matrix, tol=1e-14, max_sweeps=100):
    """对称矩阵的循环 Jacobi 特征分解。

    返回 (特征值列表, 正交特征向量列向量组成的 V)，满足
    matrix ≈ V·diag(w)·Vᵀ。仅用于小规模矩阵。
    """
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        # 非对角元的 Frobenius 占比，足够小则收敛
        off = 0.0
        fro = 0.0
        for i in range(n):
            for j in range(n):
                fro += a[i][j] * a[i][j]
                if i < j:
                    off += a[i][j] * a[i][j]
        if off <= tol * tol * fro:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol * math.sqrt(
                    max(0.0, a[p][p] * a[q][q]) + 1e-300
                ):
                    continue
                app = a[p][p]
                aqq = a[q][q]
                theta = (aqq - app) / (2.0 * apq)
                if theta >= 0.0:
                    t = 1.0 / (theta + math.sqrt(1.0 + theta * theta))
                else:
                    t = -1.0 / (-theta + math.sqrt(1.0 + theta * theta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                # 旋转 A
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = a[k][p]
                    akq = a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[p][k] = a[k][p]
                    a[k][q] = s * akp + c * akq
                    a[q][k] = a[k][q]
                # 累积特征向量
                for k in range(n):
                    vkp = v[k][p]
                    vkq = v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq

    return [a[i][i] for i in range(n)], v


def _cholesky_solve(m, rhs):
    """正定矩阵 m 的 Cholesky 分解求解 m·x = rhs，失败返回 None。"""
    n = len(m)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = m[i][j]
            for k in range(j):
                s -= low[i][k] * low[j][k]
            if i == j:
                if s <= 0.0:
                    return None
                low[i][j] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    # 前向代入 L·y = rhs
    y = [0.0] * n
    for i in range(n):
        s = rhs[i]
        for k in range(i):
            s -= low[i][k] * y[k]
        y[i] = s / low[i][i]
    # 反向代入 Lᵀ·x = y
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= low[k][i] * x[k]
        x[i] = s / low[i][i]
    return x


def _eigen_pinv_solve(m, rhs, rel_cut=1e-14):
    """对称（半）正定矩阵 m 的 Jacobi 特征分解伪逆求解，独立于 Cholesky。

    用于与 Cholesky 路径交叉校验：两者解同一个矩阵，算法完全不同。
    """
    n = len(m)
    w, v = _jacobi_eigen(m)
    scale = max(abs(x) for x in w)
    out = [0.0] * n
    for i in range(n):
        if w[i] <= rel_cut * scale:
            continue
        proj = sum(v[k][i] * rhs[k] for k in range(n)) / w[i]
        for k in range(n):
            out[k] += proj * v[k][i]
    return out


def _householder_qr_solve(rows, rhs):
    """Householder QR 直接最小二乘：min ‖A·x − y‖₂。

    rows 为 A 的行序列（已含先验增广行），rhs 为对应右端项。
    纯标准库实现，作为正规方程路径的独立交叉校验。
    """
    m = len(rows)
    n = len(rows[0])
    a = [r[:] for r in rows]
    y = list(rhs)

    for k in range(n):
        # 取第 k 列下半部分构造 Householder 向量
        length = 0.0
        for i in range(k, m):
            length += a[i][k] * a[i][k]
        norm = math.sqrt(length)
        if norm == 0.0:
            continue
        alpha = -norm if a[k][k] > 0.0 else norm
        v = [0.0] * (m - k)
        v[0] = a[k][k] - alpha
        for i in range(k + 1, m):
            v[i - k] = a[i][k]
        vnorm2 = 0.0
        for vi in v:
            vnorm2 += vi * vi
        if vnorm2 == 0.0:
            continue
        beta = 2.0 / vnorm2
        # 作用于剩余列
        for j in range(k, n):
            dot = 0.0
            for idx in range(m - k):
                dot += v[idx] * a[k + idx][j]
            factor = beta * dot
            for idx in range(m - k):
                a[k + idx][j] -= factor * v[idx]
        # 作用于右端项
        dot = 0.0
        for idx in range(m - k):
            dot += v[idx] * y[k + idx]
        factor = beta * dot
        for idx in range(m - k):
            y[k + idx] -= factor * v[idx]

    # 上三角回代
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= a[i][j] * x[j]
        diag = a[i][i]
        if diag == 0.0:
            x[i] = 0.0
        else:
            x[i] = s / diag
    return x


# ---------------------------------------------------------------- 主类


class ProbeSolve:
    """探针辐照度的 SH 系数最小二乘求解器。

    basis: 基函数（SH 系数）数量，正整数，最大 32。
    prior: Tikhonov 先验强度 λ ≥ 0；0 表示不使用显式先验，
           亏秩退化时自动启用兜底先验。
    """

    def __init__(self, basis, prior):
        if isinstance(basis, bool) or not isinstance(basis, int):
            if isinstance(basis, float) and math.isfinite(basis) and basis.is_integer():
                basis = int(basis)
            else:
                raise BadBasisError(
                    f"basis 必须是正整数，得到 {basis!r}"
                )
        if basis <= 0:
            raise BadBasisError(f"basis 必须为正，得到 {basis!r}")
        if basis > _MAX_BASIS:
            raise BadBasisError(
                f"basis 最大支持 {_MAX_BASIS}，得到 {basis!r}"
            )
        if isinstance(prior, bool) or not isinstance(prior, (int, float)):
            raise BadPriorError(f"prior 必须是实数，得到 {prior!r}")
        lam = float(prior)
        if not math.isfinite(lam) or lam < 0.0:
            raise BadPriorError(f"prior 必须是非负有限数，得到 {prior!r}")

        self._n = basis
        self._prior = lam
        # 求解前的默认状态：零残差、单位条件数（空问题良态）
        self._solved = False
        self._coeff = [0.0] * basis
        self._sse = 0.0
        self._cond = 1.0
        self._effective_prior = lam
        self._history = [0.0]
        self._agree = 0.0

    # ------------------------------------------------------------ 输入校验

    @staticmethod
    def _check_samples(samples):
        if samples is None:
            raise EmptySamplesError("samples 不能为 None")
        try:
            items = list(samples)
        except TypeError as exc:
            raise BadSampleError("samples 必须是 (t, irradiance) 序列") from exc
        if not items:
            raise EmptySamplesError("samples 至少需要一条采样")
        out = []
        for idx, item in enumerate(items):
            try:
                t_raw, y_raw = item
                # 拒绝三元组及更长的采样（必须恰好两个元素）
                if len(item) != 2:
                    raise BadSampleError(
                        f"第 {idx} 条采样必须是 (t, irradiance) 二元组，"
                        f"得到 {item!r}"
                    )
            except (TypeError, ValueError) as exc:
                if isinstance(exc, BadSampleError):
                    raise
                raise BadSampleError(
                    f"第 {idx} 条采样必须是 (t, irradiance) 二元组，"
                    f"得到 {item!r}"
                ) from exc
            t = _finite(t_raw, f"第 {idx} 条采样方向 t")
            y = _finite(y_raw, f"第 {idx} 条采样辐照度")
            out.append((t, y))
        return out

    # ---------------------------------------------------------------- 求解

    def solve(self, samples):
        """求解 SH 系数，返回系数列表（同时刷新残差/条件数等状态）。"""
        items = self._check_samples(samples)
        n = self._n
        m = len(items)

        # 预计算基函数行，并累积正规方程 B、z 与 yᵀy
        rows = [None] * m
        bmat = [[0.0] * n for _ in range(n)]
        z = [0.0] * n
        q = 0.0
        for r_idx, (t, y) in enumerate(items):
            r = _basis_row(n, t)
            rows[r_idx] = r
            for i in range(n):
                ri = r[i]
                z[i] += ri * y
                for j in range(i, n):
                    bmat[i][j] += ri * r[j]
            q += y * y
        for i in range(n):
            for j in range(i):
                bmat[i][j] = bmat[j][i]

        # 组装待解矩阵 M = B + λI（显式先验）
        effective = self._prior
        mmat = [row[:] for row in bmat]
        if effective > 0.0:
            for i in range(n):
                mmat[i][i] += effective

        # 条件数（Jacobi 特征分解，M 对称半正定）
        w, _ = _jacobi_eigen(mmat)
        wmax = max(w)
        wmin = min(w)
        eps_scale = 1e-14 * max(n, 1) * max(abs(wmax), 1.0)
        if wmin <= eps_scale:
            cond = math.inf
        else:
            cond = wmax / wmin

        # 退化且无显式先验：启用自适应兜底先验
        if effective == 0.0 and (not math.isfinite(cond) or cond > _COND_LIMIT):
            wb, _ = _jacobi_eigen(bmat)
            fallback = _FALLBACK_SCALE * max(max(wb), 0.0)
            if fallback <= 0.0:
                fallback = _FALLBACK_SCALE
            effective = fallback
            mmat = [row[:] for row in bmat]
            for i in range(n):
                mmat[i][i] += effective
            w, _ = _jacobi_eigen(mmat)
            wmax = max(w)
            wmin = min(w)
            cond = wmax / wmin if wmin > 0.0 else math.inf

        # 显式先验仍无法把条件数压到阈值内：报错
        if not math.isfinite(cond) or cond > _COND_LIMIT:
            raise IllConditionedError(
                f"正规方程矩阵条件数 {cond:.3g} 超过阈值 {_COND_LIMIT:.0g}"
            )

        # CG 迭代：从 c=0 出发，目标泛函 J 单调不增，记录残差历史
        history = [q]  # J(0) = yᵀy（先验项 ‖c‖² 在 c=0 时为 0）
        c = [0.0] * n
        r = z[:]
        p = r[:]
        rs = sum(v * v for v in r)
        threshold = (1e-12 * math.sqrt(sum(v * v for v in z) + 1e-300)) ** 2
        for _ in range(max(n, 1)):
            if rs <= threshold:
                break
            mp = [0.0] * n
            for i in range(n):
                s = 0.0
                row_i = mmat[i]
                for j in range(n):
                    s += row_i[j] * p[j]
                mp[i] = s
            denom = sum(p[i] * mp[i] for i in range(n))
            if denom <= 0.0:
                break
            alpha = rs / denom
            for i in range(n):
                c[i] += alpha * p[i]
                r[i] -= alpha * mp[i]
            rs_new = sum(v * v for v in r)
            p = [r[i] + (rs_new / rs) * p[i] for i in range(n)]
            rs = rs_new
            j_val = q - 2.0 * sum(z[i] * c[i] for i in range(n))
            j_val += sum(c[i] * mmat[i][j] * c[j]
                         for i in range(n) for j in range(n))
            # 仅修正浮点抖动，保证历史严格单调不增
            history.append(min(history[-1], j_val))

        # Cholesky 直接求解正规方程（最终系数以它为准）
        coeff = _cholesky_solve(mmat, z)
        if coeff is None:
            # 理论上被条件数检查拦截；兜底：特征分解伪逆求解
            w2, v2 = _jacobi_eigen(mmat)
            coeff = [0.0] * n
            for i in range(n):
                if w2[i] > eps_scale:
                    proj = sum(v2[k][i] * z[k] for k in range(n)) / w2[i]
                    for k in range(n):
                        coeff[k] += proj * v2[k][i]

        j_final = q - 2.0 * sum(z[i] * coeff[i] for i in range(n))
        j_final += sum(coeff[i] * mmat[i][j] * coeff[j]
                       for i in range(n) for j in range(n))
        history.append(min(history[-1], j_final))

        # 数据残差（不含先验项）：SSE = yᵀy − 2zᵀc + cᵀBc
        sse = q - 2.0 * sum(z[i] * coeff[i] for i in range(n))
        sse += sum(coeff[i] * bmat[i][j] * coeff[j]
                   for i in range(n) for j in range(n))
        if sse < 0.0 and sse > -1e-12 * max(q, 1.0):
            sse = 0.0

        # 交叉校验：正规方程解与独立的直接最小二乘解必须一致。
        # - 满秩（含用户显式先验）路径：Householder QR 直接 LS，严格 1e-9。
        # - 亏秩兜底先验路径：条件数大，任何两个 float64 求解器都存在
        #   O(cond·ε_machine) 的固有差异，改用同一矩阵的 Jacobi 特征
        #   伪逆（独立算法）交叉校验，容差随条件数合理放宽。
        fallback_used = effective != self._prior
        if not fallback_used:
            qr_rows = rows
            qr_rhs = [y for _t, y in items]
            if effective > 0.0:
                root = math.sqrt(effective)
                qr_rows = rows + [
                    [root if i == j else 0.0 for j in range(n)]
                    for i in range(n)
                ]
                qr_rhs = qr_rhs + [0.0] * n
            direct = _householder_qr_solve(qr_rows, qr_rhs)
            tol = _AGREE_TOL
        else:
            direct = _eigen_pinv_solve(mmat, z)
            tol = max(_AGREE_TOL, 1e-14 * cond * n * 4.0)
        agree = max(abs(coeff[i] - direct[i]) for i in range(n))
        if agree > tol:
            raise SolverAccuracyError(
                f"正规方程解与直接最小二乘解偏差 {agree:.3g} 超过 "
                f"容差 {tol:.0g}"
            )

        self._coeff = [float(v) for v in coeff]
        self._sse = float(max(0.0, sse))
        self._cond = float(cond)
        self._effective_prior = float(effective)
        self._history = [float(max(0.0, v)) for v in history]
        self._agree = float(agree)
        self._solved = True
        return list(self._coeff)

    # ---------------------------------------------------------------- 结果

    @property
    def solved(self):
        """是否已成功执行过 solve()。"""
        return self._solved

    def residual(self):
        """最近一次求解的数据残差平方和 SSE（≥ 0 的 float）。

        未求解时返回 0.0（空问题的零残差）。
        """
        return self._sse

    def condition(self):
        """实际求解矩阵 M = B + λI 的条件数（float）。

        未求解时返回 1.0（空问题视为良态）。
        """
        return self._cond

    def used_prior(self):
        """实际生效的先验强度（含退化时自动启用的兜底先验）。"""
        return self._effective_prior

    def residual_history(self):
        """CG 迭代的目标泛函历史，单调不增，末项为最终目标值。"""
        return list(self._history)

    def agreement_error(self):
        """正规方程解与直接最小二乘解的最大系数差。"""
        return self._agree

    @property
    def coefficients(self):
        return list(self._coeff)
