# Stage 0 参数与产物：标注几何和 Proto 留存

[产物与图集索引](README.md) · [Stage 0 架构](../architecture/stage0.md)

## 数据工作流：从原始标注到训练尺度风险

```text
原图 ＋ LabelMe Polygon（或 YOLO-Seg TXT）
  → 逐图读取尺寸、逐实例恢复原图坐标
  → 检查顶点并栅格化 Polygon
      ├─ 原图坐标支路：紧致 BBox、面积、形状、几何问题
      └─ 训练尺度支路：832 Letterbox Mask → 208 Proto → 还原到 832
                          → 比较形状留存、前景像素和连通性
  → 合并两路证据 → 逐实例风险分级 ＋ 按类别汇总高风险比例
```

**最终得到三类可用结果**：① 可定位的实例几何，Stage 1 用原图 BBox 中心取局部对照，Stage 2 用 Polygon 统计局部异常并构建探针池化权重；② 实例几何与 Proto 风险，供图集 1 排除高风险小目标，供图集 4 对照掩膜留存；③ 类别级高风险比例，辅助讨论切图或最小有效尺寸。这里输出的是风险和策略线索，**不生成新的训练标注，也不改变源图**。

## 各处理步骤

1. 读取原图和标注。优先读取 LabelMe JSON；未发现 JSON 时支持 YOLO-Seg TXT，TXT 顶点从归一化坐标还原到原图像素坐标。每个 Polygon 对应一个实例。
2. 在原图上检查顶点、越界、自交等问题，将 Polygon 栅格化为二值 Mask，计算紧致包围框、面积和形状指标。
3. 将 Mask 按训练 Letterbox 等比缩放并填充至 `832×832`。将二值 Mask 用 OpenCV `INTER_AREA` 下采样至 `208×208`，以 `>=0.5` 二值化，再用最近邻恢复到 `832×832`。比较的是**同一训练画布**上的原 Mask 和还原 Mask，不是拿原始照片与 Proto 直接比较。
4. 联合几何检查与 Proto 指标产出风险等级。[`configs/stage0.json`](../../configs/stage0.json) 仅供参考，CLI 不读取它。训练尺寸、步长由入口指定，规则默认值见 [`risk_rules.py`](../../src/geometry/risk_rules.py)。

## 运行参数与固定规则

```bash
python scripts/run_stage0.py --input-dir data --top-n 100
```

| 参数或规则 | 默认值 | 生效范围 |
|---|---|---|
| `--input-dir` | `data/` | 标注与图片来源；默认优先使用 LabelMe JSON。 |
| `--artifact-dir` / `--report-dir` | `outputs/artifacts/stage0/` / `outputs/reports/stage0/` | 分别指定机器产物和审查报告目录。 |
| `--top-n` | `100` | 限制图集中按风险降序展示的实例数，不改变全量 JSON 和类别统计。 |
| 训练尺寸 / Proto 步长 | `832×832` / `4` | CLI 固定，Proto 网格为 `208×208`。 |
| Proto 风险 | `IoU < 0.35`、前景格 `< 4`、单连通变多连通 | 分别触发风险原因；是否进入 `high/critical` 由综合分决定。 |
| 类别预警 | `(high + critical) / 类别实例总数 > 15%` | 只影响类别预警，不等于图集 4 的入选比例。 |

## 持久化产物

默认机器目录：`outputs/artifacts/stage0/`。

| 文件 | 内容和用途 |
|---|---|
| `instances.json` | 全量逐实例记录，按 `risk.score` 降序。用于核对原图与标注、连接 Stage 1/2 证据；也是新版 Guidance 的实例主表。|
| `flagged_instances.json` | 从全量记录中复制 `risk.level != pass` 的实例，字段相同。用于快速复核，不是图集 4 的输入契约；纯几何风险也可能在这里。|
| `stage0_summary.json` | `target_size`、`proto_size`、`proto_stride` 和数据规模；`annotation_files`、`images_with_instances`、`instances` 分别按文件、图片和实例计数。`class_summary` 按类别给出等级计数和 `high_risk_ratio`；`high_risk_instances` 只统计 `high + critical`。|

默认人工目录：`outputs/reports/stage0/`。`index.html`、`overview.svg` 用于看总体与分类统计，`proto_warning_gallery.html`、`proto_warning_contact_sheet_*.html` 及 `samples/` PNG 用于对照掩膜和审查实例。原图栅格 Mask、`832` Mask、`208` Mask 和恢复数组供运行时计算或出图，不作为全量机器数组导出。

## `instances.json` 字段

| 字段 | 怎么得到、代表什么 | 下游怎么用 |
|---|---|---|
| `instance_id`、`image_path`、`annotation_path`、`label` | 标注解析生成的实例标识、文件定位与原标签。 | 以 `instance_id` 联结 Stage 1/2，不按行号合并；图片与标签可用于交叉核对。 |
| `source_size`、`polygon_points` | 原图 `width/height` 与原图像素系的 `(x,y)` 多边形顶点。 | Stage 2 重建局部 Mask；图集 4 重绘掩膜。 |
| `letterbox` | `target_size`、`scale`、`resized_size` 和四边 `padding`。原图坐标乘等比缩放系数，再加左/上 padding，映射到训练画布。 | 区分原图定位与训练坐标，Stage 1 可据此给出 `roi_832`。 |
| `geometry.bbox_xyxy`、`mask_area_px`、`bbox_area_px` | 原图栅格坐标的紧致 `x1,y1,x2,y2`、前景像素数和包围框面积。 | BBox 中心决定 Stage 1 缺陷局部；面积用于解释小目标风险。 |
| `geometry.fill_ratio`、`aspect_ratio`、`convexity` | 分别为 Mask 面积 / BBox 面积，包围框长边 / 短边，轮廓面积 / 凸包面积。 | 提供几何背景。低填充率或高长宽比可能来自真实细线，不能单独判粗标。 |
| `geometry.vertex_count`、`is_self_intersecting`、`out_of_bounds_points` | 顶点计数、自交标志和越界点数。 | 定位标注几何问题，优先复核顶点。 |
| `proto.iou_proto` | 训练画布原 Mask 与恢复 Mask 的交集像素 / 并集像素；空并集实现返回 0。 | 越低说明模拟形状保真越差，不代表训练后的预测 IoU。 |
| `proto.proto_nonzero_pixels`、`vanished` | `208` 网格上通过二值化的前景像素数；`vanished` 表示少于 4 格，不等于完全为零。 | 判断有效表示是否过小。 |
| `proto.original_components`、`restored_components`、`fragmented` | 两张 `832` Mask 的 8 邻域前景连通域数；原来为 1 且恢复后大于 1 才记断裂。 | 辅助识别细线断开。恢复后为 0 时应看留存指标，不靠断裂标志判断。 |
| `risk.level`、`score`、`reasons`、`recommendations` | 根据几何异常及 `IoU < 0.35`、前景 `<4`、断裂等规则累积分；分数 `>=100` 为 `critical`、`>=55` 为 `high`、`>0` 为 `medium`，否则 `pass`。 | 等级用于筛选，原因用于区分风险来源，建议用于安排人工复核；分数不是错误概率。 |

## 对最终图集的作用

- **图集 1**：仅 `pass/medium` 进入联合筛选；`high/critical` 的小目标即使视觉信号弱，也不在这一路优先列为疑似虚标。
- **图集 3**：用实例主表定位原图、标签、Polygon；是否粗标或错位由 Stage 2 决定。
- **图集 4**：主证据是 `risk.reasons` 中的 `proto_iou_below_threshold`、`proto_insufficient_pixels`、`proto_fragmented`；按 `risk.score` 排序，重绘 `832` 原 Mask 和 Proto 恢复结果。类别策略提示看该类**所有** `high + critical` 实例占比是否超过 15%，不要与 Proto 候选比例混用。
- **图集 2** 的局部特征以 Polygon 为池化依据。

Stage 0 只评估该训练尺寸和模拟方式下的几何风险，不运行 DINOv2，也不能确认缺陷是否真实或断言模型一定学不会。
