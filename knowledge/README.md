# knowledge

实体 / 关系 + provenance 五元组。

## 职责

- 存储实体与关系。
- 每条知识必须携带 provenance 五元组。

## 输入

- 来自 quality 的过门数据。

## 输出

- 可查询的实体 / 关系。
- provenance 记录。

## 禁止事项

- 入库任何无 provenance 的数据。
- 绕过 quality 质量门直接写入。
- 阶段 1 引入数据库等第三方依赖。

## 阶段状态

阶段 1（项目骨架）：本包仅有 __init__.py 与 README.md，无任何实现代码。
后续实现按 Agent任务指令.md 的阶段顺序推进，不得越阶段。
