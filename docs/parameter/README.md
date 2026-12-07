# 参数说明：Stage 0–2 产物与审查图集

本目录先说明**数据如何被处理、在哪一步分流、结果交给谁**，再提供文件和字段供追溯。每个 Stage 的详细工作流写在各自文档开头；下文路径均相对项目根目录。

| 阶段 | 字段与产物说明 | 默认机器产物目录 | 默认报告目录 |
|---|---|---|---|
| Stage 0：几何及 Proto 风险 | [stage0.md](stage0.md) | `outputs/artifacts/stage0/` | `outputs/reports/stage0/` |
| Stage 1：OK 参考与 CLS 距离 | [stage1.md](stage1.md) | `outputs/artifacts/stage1/` | `outputs/reports/stage1/` |
| Stage 2：实例 Patch 指标与探针特征 | [stage2.md](stage2.md) | `outputs/artifacts/stage2/` | `outputs/reports/stage2/` |

## 总工作流：原始数据如何走到人工复核

```text
原图 ＋ 原标注
  → Stage 0：得到实例几何和训练尺度留存风险
  → Stage 1：用整图 CLS 建立 OK 参考域，做簇内局部 CLS 标定与判断
  → Stage 2：结合 Stage 0 几何和 Stage 1 参考域，重算簇内 Patch 证据
      ├─ 实例流 → 弱异常／粗标／错位等复核线索 → 图集 1、3，辅助图集 4
      └─ 实例与同簇 Audit 局部池化 → 分组五折折外预测 → 图集 2
  → 人工查图与记录结论（当前流水线不改写标注）
```

图集 4 以 Stage 0 的几何证据为主，图集 2 使用局部正负样本特征。

## 运行顺序与配置生效范围

日常批量审查建议在项目根目录执行：

```bash
python scripts/run_batch.py "/path/to/数据集A" "/path/to/数据集B"
```

每个目录独立运行并保留结果。默认写入 `outputs/runs/<批次>/<序号-目录名>/`；批次总览是 `outputs/runs/<批次>/index.html`。`--output-root` 可指定批次根目录；`--top-n`（默认 100）只限制展示。某个数据集失败不阻断后续数据集。批次总览启动即生成，显示最后记录的阶段；数据集子目录中的 `run.log` 保存标准输出、错误及周期性内存采样。Linux/WSL 默认在可用内存低于 3072 MiB 时停止当前阶段；可用 `--min-available-mib` 调整（`0` 关闭）。直接运行单阶段脚本没有批次监控。Stage 1/2 默认使用项目根目录的 `best_merged.pt`；批量入口的 `--weights` 会同时覆盖两个阶段。程序只载入 `model.backbone.*`，忽略分割头；将两个阶段的 `feature.weights_path` 设为 `null` 可恢复官方模型。若更换权重，必须重新生成 Stage 1/2 和 Guidance 产物。

如需单独调试各阶段，在已激活项目 Python 环境后运行：

```bash
python scripts/run_stage0.py --input-dir data
python scripts/run_stage1.py --input-dir data
python scripts/run_stage2.py --input-dir data
python scripts/run_guidance.py
```

这是生成全套报告的顺序，不表示每个脚本都读取上一阶段的文件。只调整 Guidance 的展示数量时，可以复用已有阶段产物，仅重跑最后一条。

| 入口 | 运行时参数与数据来源 |
|---|---|
| `scripts/run_stage0.py` | CLI 固定 `832×832`、步长 `4`；`--top-n` 默认 100。`configs/stage0.json` 仅作参数参考，入口没有 `--config`。 |
| `scripts/run_stage1.py` | `--config` 默认 `configs/stage1.json`；从 `--input-dir` 重算 Stage 0 几何，不读取 Stage 0 JSON。 |
| `scripts/run_stage2.py` | `--config` 默认 `configs/stage2.json`；从 `--input-dir` 重算 Stage 0 几何，从 `--stage1-artifact-dir` 读取 Stage 1 产物。 |
| `scripts/run_guidance.py` | 读取 `--artifact-root` 下的三个阶段产物，并从 `--stage2-report-dir` 复用已发布的热图。`--top-n` 默认 100，允许 1–300。 |

Stage 1/2 的 `--top-n` 覆盖配置中的 `reports.top_n`；`reports.formats` 不是格式开关，由各报告写出器决定实际产物。各阶段请使用同一份原图与标注，避免同一 `instance_id` 对应不同内容。

## 图集的输入与输出

[五个图集的入口和复核建议](../architecture/guidance.md)。

下表的 Stage 文件名位于对应 `outputs/artifacts/stage*/` 内。Guidance 输出文件名位于 `outputs/artifacts/guidance/` 或 `outputs/reports/guidance/`。

| 图集 | 输入产物与用途 | 输出 |
|---|---|---|
| **1：疑似过标／虚标** | Stage 0 `instances.json` 以 `risk.level` 排除 `high/critical`；Stage 1 `instance_queries.json` 选 `normal/warning` 且簇归属明确的实例，提供中位数 OK 对照；Stage 2 `instance_anomaly_metrics.json` 要求 `suspected_weak_annotation`，按 `mask_normal_pixel_ratio − mask_mean_anomaly` 降序。 | **已接入**。`guidance_overlabel.json` 和 `01_overlabel.html`；低异常不能证明虚标。 |
| **2：灰区对齐** | Stage 2 `local_probe_samples.json` 与 `local_probe_vectors.npz` 提供共享权重池化后的局部正负样本。按原图文件字节 SHA-256 分组做五折逻辑回归；每个样本使用未见过该组的模型生成折外分数。复核区 `[0.40,0.60]` 按分数升序；缺陷对照按类别选取分数 `>0.60` 的前 3 张，不足 3 张则按实际数量展示；OK 对照从复核区以外固定种子随机抽取同等数量，优先选不同原图。 | **已接入**。`guidance_gray_zone.json` 和 `02_gray_zone.html`；分数未经概率校准，不自动改标。 |
| **3：粗标／多点／边界错位** | 用 Stage 0 实例原图和 Polygon、Stage 1 对照元数据；从 Stage 2 `instance_anomaly_metrics.json` 取粗标/多点或边界错位的并集。按 `max(低异常比例, 外环均值−内环均值, min(高异常连通域数/3, 1))` 降序。 | **已接入**。`guidance_mask_quality.json` 和 `03_mask_quality.html`；同一实例多条规则只计一次。 |
| **4：Proto 风险 × 视觉证据** | 以 Stage 0 `instances.json` 的 Proto 风险原因筛选、`risk.score` 排序；按 `source_size` 和 `polygon_points` 重绘原 Mask 与恢复 Mask；Stage 1 等级、Stage 2 视觉强/弱仅作补充，缺少视觉证据仍保留 Proto 候选。 | **已接入**。`guidance_proto_visual_joint.json` 和 `04_proto.html`；不以视觉信号强弱改变 Proto 判定。 |
| **5：同类缺陷一致性复核** | 关联 Stage 0 `instances.json` 的类别与 Stage 2 局部探针 `target=1` 向量。同类至少 25 个可用文件哈希组；排除自身组，每组取最相似的一个实例，取前 5 组的平均余弦相似度。各类按低分优先抽查约 10%，不做错标标定。 | `guidance_same_class.json` 和 `05_same_class.html`；每张卡最多展示 3 个同类近邻。 |

## 如何追溯一张审查卡

1. **实例卡（图集 1、3、4、5）**：用 `instance_id` 查 `outputs/artifacts/guidance/evidence_index.json`。该索引把三阶段记录组成 `stage0`、`stage1`、`stage2` 三段；缺失段为 `null`。新版生成时校验重复 ID 及跨阶段的图片/类别、Polygon 和簇参考一致性。
2. **灰区样本（图集 2）**：按 `image_path` 定位原图，按 `query_tile` 定位局部，`instance_id` 指向生成这一正负样本对的实例；两条样本以各自原图文件哈希归组。页面只展示局部图、缺陷分数、来源类型和文件名；配对信息留在 JSON 中。
3. **看证据来源**：图集 1/3 的热图从 Stage 2 已发布面板复用，未发布或无法对齐时不补算；右侧中位数 OK Tile 是实图对照，不是全部参考中的唯一计分对象。图集 4 的 PNG 是几何模拟渲染，不是模型预测。
4. **追溯同类排名（图集 5）**：`guidance_same_class.json` 保存每类覆盖规模、全部可评分实例的 `score`、`rank`、`reference_groups`、`neighbors` 和 `selected`。`selected` 表示进入类内复核预算，不一定在 `--top-n` 范围内展示；仅在本类内解释分数。参考不足的类没有排名。
5. **区分数量和范围**：Guidance 的 `summary.json` 给出全量候选数；`--top-n` 只限制显示。图集间可出现同一实例，不能把跨页计数相加成错误总数。机器产物为 JSON/NPZ，人工产物为 HTML/SVG/PNG；没有 CSV，也不写回标注。

报告入口：[Guidance 总览](../../outputs/reports/guidance/index.html)（运行生成后可打开）。各图集的筛选和人工复核方法见[图集复核指南](../architecture/guidance.md)。
