# vertexmorph

## 题面（可直接粘贴）

顶点变形目标混合（增量压缩 + 法线重算）。约束：按权重线性混合且权重和为 1（≤1e-12）；必须支持多目标增量（delta）存储与叠加，与逐目标全量混合结果一致（≤1e-12）；混合后法线由面法线面积加权重算并与解析式 ≤1e-6；必须检测并报告变形后的三角形翻转数（法线朝内计数）；单目标时退化为该目标、权重 0 时等于基础网格（≤1e-12）；1 万顶点不超过 600 ms；非法目标数可区分报错。 工作目录为仓库内的 vertexmorph/。 验收：cd vertexmorph && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd vertexmorph && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
