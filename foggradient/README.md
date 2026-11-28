# foggradient

## 题面（可直接粘贴）

梯度雾（分段密度 + 解析透过率）。约束：密度随高度分段线性，透过率用分段解析积分且与数值积分 ≤1e-6；密度非负且单调不增；逐段边界处透过率连续（≤1e-12）；颜色在线性空间混合后回转（往返 ≤1e-6）；10 万次求值不超过 300 ms；非法段可区分报错。 工作目录为仓库内的 foggradient/。 验收：cd foggradient && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd foggradient && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
