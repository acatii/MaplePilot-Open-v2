# webui

本地控制台（FastAPI + WebSocket）。

## 职责

- 展示运行状态、审计记录与 kill switch 控制。
- 本地 HTTP / WebSocket 服务。

## 输入

- core / loop / safety 的公开状态接口。

## 输出

- 本地 Web 控制台页面与实时状态推送。
- 控制指令（经 safety 下发）。

## 禁止事项

- 阶段 1 引入 FastAPI 等第三方运行时依赖（阶段 1 禁止事项）。
- 直接操作输入后端（必须经 safety / loop）。
- 对公网暴露控制台。

## 阶段状态

阶段 1（项目骨架）：本包仅有 __init__.py 与 README.md，无任何实现代码。
后续实现按 Agent任务指令.md 的阶段顺序推进，不得越阶段。
