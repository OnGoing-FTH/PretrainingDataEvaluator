# Stage 2 参数与产物：仅实例局部 Patch 审查

[产物与图集索引](README.md) · [Stage 2 架构](../architecture/Stage2.md)

## 数据工作流

```text
Stage 0 实例几何 ＋ Stage 1 簇、Bank/Audit 名单、实例中心 ＋ 原图
  → 每簇 Audit 的 3×3 固定采样点：裁 448 局部，与同簇同位置 Bank 对比
  → 汇总 Patch 距离，得到簇级预警与高阈值
  → 每个已标实例在自己的准确中心裁 448 局部，比较全部同簇 Bank
      ├─ Patch 异常图 → Polygon 内外统计 → 图集 1、3、4 的复核线索
      └─ Query 与同簇 Audit 局部按共享软 Mask 池化 → 图集 2 局部正负特征
```

Audit 固定网格只用于标定，不用于近似实例位置。所有参考逐 Patch L2 归一化后，`1 − dot(query, mean(refs))` 等价于平均余弦距离，参考均值不重新归一化。每个 Audit Tile 贡献 `32×32` 个 Patch 分数，汇总取 `P95` 与 `P99.5×1.2`。Stage 1 的 CLS 阈值不能替代 Patch 阈值。Patch 图插值到 `448×448` 不增加真实定位分辨率。

## 运行参数与默认值

```bash
python scripts/run_stage2.py --input-dir data --config configs/stage2.json
```

入口从原图和标注重算 Stage 0 实例几何，通过 `--stage1-artifact-dir`（默认 `outputs/artifacts/stage1/`）读取 Stage 1 的实例归属与 Bank/Audit 名单；实例 ID 集合不一致时停止。换用其他数据版本后应重建 Stage 1 产物。

| 配置键 | 默认值 | 作用 |
|---|---|---|
| `feature.model_name` / `feature.input_size` | `dinov2_vitb14_reg` / `448` | 提取局部 Patch 特征，默认网格为 `32×32`。 |
| `feature.batch_size` / `feature.device` | `32` / `auto` | 推理批大小；`auto` 优先使用 CUDA，不可用时使用 CPU。 |
| `tiles.size` / `patch_calibration_grid_size` | `448` / `3` | 原图局部裁剪边长与 Audit 采样网格边长。后者不改变实例裁剪中心。 |
| `patch_calibration.warning_percentile` / `high_percentile` / `high_multiplier` | `95` / `99.5` / `1.2` | 对各簇 Audit Patch 分数计算预警线和高阈值，不复用 Stage 1 的 CLS 阈值。 |
| `instance_rules.ring_width_px` | `5` | 在局部 Tile 像素坐标中构造 Mask 内外环，不是 Proto 网格像素。 |
| `instance_rules.weak_normal_ratio` / `coarse_normal_ratio` / `boundary_margin` | `0.70` / `0.40` / `0.01` | 分别用于弱异常、粗标和边界错位规则。 |
| `reports.top_n` | `100` | 限制 Stage 2 报告展示，可由 `--top-n` 覆盖；Guidance 另有自己的展示上限。 |

## 持久化产物

默认机器目录：`outputs/artifacts/stage2/`。

| 文件 | 生成、含义与用途 |
|---|---|
| `stage1_reference_metadata.json` | `bank_by_cluster`、`audit_by_cluster` 追溯参考名单；`local_calibration_centers` 记录 Audit 局部采样点。 |
| `stage2_summary.json` | 记录模型、实例范围、簇级阈值、各预警规则命中数和探针样本数。`sample_count` 是 Patch 数，不是独立图片数。多个实例规则可重叠。 |
| `instance_anomaly_metrics.json` | 每个 Polygon 一条记录，含簇、位置、有效裁剪框、带反射填充的虚拟原点、多参考数量、阈值、指标和规则。凭 `instance_id` 关联图集。 |
| `local_probe_samples.json` + `local_probe_vectors.npz` | 按行配对的来源与特征。实例 Patch 为正样本，轮流选同簇独立 Audit 图的同位置 Patch 为负样本；将 Polygon 投到两片局部图的共同有效范围，面积插值得软权重，池化后 L2 归一化。没有共同支持时跳过该对。`NPZ` 中的 `vectors[i]` 对应 JSON 第 `i` 条：`target=1` 代表已标缺陷局部，`target=0` 代表 Audit 局部；`instance_id` 标识配对来源，`image_path` 和 `query_tile` 标识各自的实际图像与裁剪位置。图集 2 使用两种来源；图集 5 只复用 `target=1` 向量做同类跨图近邻排序。两者都不使用整图 CLS。 |

人工报告在 `outputs/reports/stage2/`；`instance_panels.json` 以实例 ID 索引候选的 Query、热图和展示对照 PNG。热图按簇级阈值设色标，裁剪时扣除填充偏移。原始 Patch 张量、参考均值缓存和数值异常图不长期保存。

## 指标与默认规则

| 字段 | 含义 |
|---|---|
| `mask_mean_anomaly` | Polygon 内平均分；低值不等于错标。 |
| `mask_normal_pixel_ratio` | Polygon 内严格低于预警线的像素比例，不是真实背景概率。 |
| `bbox_background_mean_anomaly` | 局部紧致 BBox 内、Polygon 外均值；没有背景时为 0，不是正常证据。 |
| `inner_ring_anomaly`、`outer_ring_anomaly` | 腐蚀/膨胀形成的内外环均值，默认 5 px；空环回填 0。 |
| `high_components` | Polygon 内高于高线的连通域数，不等于真实缺陷数。 |

仅在局部 Mask 非空时判定候选。默认规则：Mask 均值低于预警且低分占比 ≥0.70 为弱异常；低分占比 ≥0.40 或高分连通域 ≥2 为粗标/多点候选；外环均值 ≥内环均值 +0.01 为错位候选；Mask 均值超过高阈值为强视觉证据。