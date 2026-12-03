# meshsilhouette

## 题面（可直接粘贴）

网格轮廓线（视空间背面边提取 + 边链表）。约束：必须按相邻面朝向提取轮廓边并用半边结构维护邻接，轮廓边集合与逐边正反面测试一致（≤1e-12）且必须保守；每条边最多属于两个面（流形校验，可测）；闭合网格的轮廓边必须构成若干闭合环（首尾相接，可测）；非流形输入必须报错并指出边；1 万三角形不超过 600 ms；非法顶点索引可区分报错。 工作目录为仓库内的 meshsilhouette/。 验收：cd meshsilhouette && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd meshsilhouette && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
