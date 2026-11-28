# uvlayout

## 题面（可直接粘贴）

UV 排布（包围盒互不重叠 + 面积利用）。约束：排布后所有 UV 岛包围盒两两不重叠（≤1e-12）；全部 UV 落在 [0,1]²（≤1e-12）；面积利用率与最优（面积下界）之差 ≤20%；岛顺序变化时面积利用率不变（顺序无关）；1000 岛不超过 600 ms；非法岛可区分报错。 工作目录为仓库内的 uvlayout/。 验收：cd uvlayout && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd uvlayout && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
