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

## 持久化产物

默认机器目录：`outputs/artifacts/stage2/`。

| 文件 | 生成、含义与用途 |
|---|---|
| `stage1_reference_metadata.json` | `bank_by_cluster`、`audit_by_cluster` 追溯参考名单；`local_calibration_centers` 记录 Audit 局部采样点。 |
| `stage2_summary.json` | 记录模型、实例范围、簇级阈值、各预警规则命中数和探针样本数。`sample_count` 是 Patch 数，不是独立图片数。多个实例规则可重叠。 |
| `instance_anomaly_metrics.json` | 每个 Polygon 一条记录，含簇、位置、有效裁剪框、带反射填充的虚拟原点、多参考数量、阈值、指标和规则。凭 `instance_id` 关联图集。 |
| `local_probe_samples.json` + `local_probe_vectors.npz` | 按行配对的来源与特征。实例 Patch 为正样本，轮流选同簇独立 Audit 图的同位置 Patch 为负样本；将 Polygon 投到两片局部图的共同有效范围，面积插值得软权重，池化后 L2 归一化。没有共同支持时跳过该对。它们是图集 2 的实际输入，不是整图 CLS。 |

人工报告在 `outputs/reports/stage2/`；`instance_panels.json` 以实例 ID 索引候选的 Query、热图和展示对照 PNG。热图按簇级阈值设色标，裁剪时扣除填充偏移。原始 Patch 张量、参考均值缓存和数值异常图不长期保存。

## 指标与默认规则

| 字段 | 含义 |
|---|---|
| `mask_mean_anomaly` | Polygon 内平均分；低值不等于错标。 |
| `mask_normal_pixel_ratio` | Polygon 内严格低于预警线的像素比例，不是真实背景概率。 |
| `bbox_background_mean_anomaly` | 局部紧致 BBox 内、Polygon 外均值；没有背景时为 0，不是正常证据。 |
| `inner_ring_anomaly`、`outer_ring_anomaly` | 腐蚀/膨胀形成的内外环均值，默认 5 px；空环回填 0。 |
| `high_components` | Polygon 内高于高线的连通域数，不等于真实缺陷数。 |

规则：Mask 均值低于预警且低分占比 ≥0.70 为弱异常；低分占比 ≥0.40 或高分连通域 ≥2 为粗标/多点候选；外环均值 ≥内环均值 +0.01 为错位候选；Mask 均值超过高阈值为强视觉证据。配置见 [`configs/stage2.json`](../../configs/stage2.json)。所有结果供人工复核。
