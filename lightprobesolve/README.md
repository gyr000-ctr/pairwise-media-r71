# lightprobesolve

## 题面（可直接粘贴）

探针光照求解（线性最小二乘）。约束：用正规方程求解 SH 系数，与直接最小二乘 ≤1e-9；残差单调下降且报告最终残差；单探针退化时用先验；矩阵条件数超阈值报错；1 万采样不超过 700 ms；非法采样数可区分报错。 工作目录为仓库内的 lightprobesolve/。 验收：cd lightprobesolve && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lightprobesolve && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
