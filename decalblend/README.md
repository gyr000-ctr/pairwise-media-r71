# decalblend

## 题面（可直接粘贴）

贴花混合（法线混合 + alpha 累积）。约束：多层贴花按 alpha 前后合成且与解析 over ≤1e-12；法线用 whiteout 混合后重归一（≤1e-9）；层数上限可配且超出丢弃最远层（可测）；alpha 全 0 时结果等于底图（≤1e-12）；100 万像素不超过 700 ms；非法层数可区分报错。 工作目录为仓库内的 decalblend/。 验收：cd decalblend && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd decalblend && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
