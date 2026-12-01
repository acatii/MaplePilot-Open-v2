# 地图数据说明

本目录的解包数据不随公开仓库分发。`knowledge/maps/beidou_raw/` 与派生元数据均由 `.gitignore` 排除。

## 自行生成

1. 准备一个你拥有合法使用权的客户端及兼容的 WZ 读取库。
2. 通过环境变量指定本机位置：
   - `MAPLEPILOT_HOME`：私有数据根目录，默认 `~/.maplepilot`。
   - `MAPLEPILOT_GAME_DATA`：客户端 `Data/` 目录。
   - `MAPLEPILOT_WZPY_ROOT`：WZ 读取库目录。
   - `MAPLEPILOT_EXTRACTED_MAPS`：提取结果目录，默认 `knowledge/maps/beidou_raw/`。
3. 安装可选依赖并运行提取器：

```bash
pip install -e ".[wz]"
python -m tools.beidou_extract all
```

## 生成结果

- `index.json`：地图索引。
- `physics.json`：物理常量。
- `maps/`：地图骨架 JSON。
- `minimap/`：小地图 canvas 图像。

这些文件只能保存在本机，不得提交或重新分发。
