# V4 架构定调与施工指令归档（2026-12-02）

> 来源：老板 + 产品顾问终审的《V4 阶段施工指令（防呆定稿版）》。
> 本文只归档决策与约束，具体实现见对应模块与测试。

## 一、核心架构分工

| 角色 | 方案 | 禁止事项 |
| --- | --- | --- |
| 大脑 | 优先级状态机 + 离散档位微调（`decision/scene_tuner.py`） | 严禁引入重度强化学习 |
| 眼睛 | OpenCV 只做静态 UI（小地图 / 血条 / 伤害数字） | 严禁再用 OpenCV 硬磕动态怪物 |
| 眼睛（动态） | `perception/yolo.py` 预留 YOLO 接口（空壳） | MVP 不实现真实推理 |
| 记忆 | 有解包数据走平台拓扑寻路；无数据走 3×2 虚拟网格 | — |

## 二、滚动地图补偿（`perception/scroll_compensator.py`）

1. 用 `cv2.matchTemplate` 做背景匹配，**不用** `phaseCorrelate`；
2. 匹配前用 Mask 遮掉**中心黄点区域**与**外围 4px 边框**；
3. 方向铁律：角色右走 → 背景左移（`dx_bg < 0`）。
   **角色真实位移 = Δ黄点位置 − Δ背景平移量**；
4. 匹配得分 `< 0.7`（黑屏 / 弹窗）直接丢弃当前帧，**不累加偏移、不污染基线**；
   单帧偏移 `< 0.5px` 视为静止噪声归零；
5. 撞墙判定：黄点不动 **且** 背景也不滚。

## 三、《边玩边录地图生成器》（`tools/map_recorder.py`）

- **F9** 开始 / 结束录制（避开 F12 急停），玩家手动跑图一圈即可；
- 录制中只存**原始全局像素坐标**，结束时统一减 `(min_x, min_y)`、
  除以 `(total_w, total_h)`，输出严格落在 `[0.0, 1.0]`；
- 只有「持续水平移动且纵轴波动 ≤ 2px」的轨迹才聚合成平台，
  跳跃轨迹不会变成"空中平台"；
- JSON / PNG 默认写入 `MAPLEPILOT_HOME/maps`，并**拒绝仓库内路径**（防泄密）；
- 坐标来源通过 `--provider module:function` 注入，工具不接管输入、不内置定位。

## 四、2A 接口规范

- 第一阶段已验收的 `MotionEngine` / `SceneTuner` 核心逻辑**只做增量扩展，不得改写**；
- `perception/yolo.py` 提供 `Target(x1, y1, x2, y2, cls_id, conf)` 与 `YoloDetector` 空壳，
  默认 `detect()` 返回空列表，主循环接上不报错、不乱框。

## 五、工程门禁（对应测试）

| 门禁 | 测试 |
| --- | --- |
| 背景平移方向与真实位移一致（防正负号反） | `tests/test_scroll_compensator.py::test_direction_and_displacement_match` |
| 低置信度黑屏帧不累加偏移（防脏数据） | `tests/test_scroll_compensator.py::test_low_confidence_frame_does_not_accumulate` |
| 导出 JSON 坐标全部落在 `[0,1]`（防越界） | `tests/test_map_recorder.py::test_exported_coordinates_stay_in_unit_interval` |
