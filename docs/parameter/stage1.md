# Stage 1 参数与产物：OK 分簇、同位置对照和 CLS 阈值

[产物与图集索引](README.md) · [Stage 1 架构](../architecture/stage1.md)

## 数据工作流：先划分参考域，再做簇内标定和实例判断

```text
原图与标注 ─┬─ OK 候选 → 精确去重 → 整图 Letterbox 到 448×448 → 整图 CLS
             │                       → 自动选 K、拟合 OK 簇 → 簇中心
             │                       → 每簇按哈希组切分 Bank / Audit
             └─ 含标注实例图 → 同样的整图 Letterbox 和 CLS → 指派到最近 OK 簇

每簇 Audit 图 → 3×3 位置采样 → 与同簇 Bank 的同位置 448 Tile 对比
                              → Audit Tile 距离分布 → 本簇预警 / 高阈值
每个已标实例 → 原图 BBox 中心 → 原图 448 局部 Tile
             → 与所属簇 Bank 的全部同位置 Tile 比较 → 多参考 CLS 距离均值
             → 套用本簇阈值 → normal / warning / high ＋ 中位数 OK 展示对照
```

**两次用到 448，但数据不同**：整图 Letterbox 保留整张图的场景上下文，用来分簇和指派；局部 Tile 从原图直接裁剪，用来标定和判断。Bank 与 Audit 不是分别聚类，而是继承各自 OK 样本所在的簇后再切分；含标注图只指派，不拟合簇中心，也不参与阈值标定。

**最终得到三类可用结果**：① 可追溯的 OK 参考域，包括各簇 Bank/Audit 名单和含标注图的簇归属；② 每个簇的 CLS 距离标定和实例级偏离判断；③ 每个实例的对齐位置与一张可供人看的中位数对照。Stage 2 接收参考域和位置，重新算 Patch 分数与阈值；图集 1、3、4 则按各自目的使用这一阶段的等级或对照证据。

## 各处理步骤

1. **发现 OK 候选**：读取图片的同名 LabelMe JSON；没有至少三个顶点的 Polygon 才纳入。缺少或读不出 JSON 的图片跳过。此规则是数据筛选条件，并不表示图片已经人工确认正常；Stage 0 的 TXT 兼容不等于 Stage 1 也从 TXT 判断 OK。
2. **去重和分簇**：按原文件字节的 SHA-256 分组，每组选一张代表做整图 Letterbox-448，提取 DINOv2 `dinov2_vitb14_reg` 的 CLS 特征。使用 KMeans 对 OK 代表分簇，以余弦 silhouette 分数选 K，受最小簇大小和最大 K 参数约束。含标注实例的图只分配到最近 OK 簇，不参与 OK 聚类。簇 ID 是本次运行的视觉域编号，不是机台真值或缺陷类别。
3. **隔离 Bank / Audit**：每簇按哈希组以约 20% 切给 Audit；两边各保留组的代表图，避免精确重复图跨 Bank/Audit。Audit 做阈值标定，不作为实例评分参考。相同内容重新编码后的图片不一定有相同哈希。
4. **按位置比较**：实例取原图紧致 BBox 中心 `(cx,cy)`，归一化为 `(u,v)=(cx/W,cy/H)`。每张同簇 OK Bank 图在 `(u×W_ok,v×H_ok)` 裁 `448×448`，边缘用反射填充，不在周围搜索其他框。每对 Tile 的距离为 `1 − cosine(CLS_query, CLS_OK)`，实例主分数取所有同簇参考距离的均值。
5. **按簇标定**：Audit 图在固定 `3×3` 归一化位置网格上取 Tile，以相同规则与 Bank 比较。每个 Audit 位置贡献一个参考距离均值。默认 `low = P95`，`high = P99.5 × 1.2`；实例距离 `> high` 为 `high`，否则 `> low` 为 `warning`，其余为 `normal`。详见 [`configs/stage1.json`](../../configs/stage1.json)。

## 运行参数与默认值

以下键来自 [`configs/stage1.json`](../../configs/stage1.json)，可通过 `--config` 指定其他文件。

| 配置键 | 默认值 | 作用 |
|---|---|---|
| `feature.model_name` / `input_size` | `dinov2_vitb14_reg` / `448` | 模型及其输入边长；整图 CLS 用于归簇，局部 CLS 用于同位置比较。 |
| `feature.batch_size` / `device` | `32` / `auto` | 推理批大小；`auto` 优先用 CUDA，不可用时用 CPU。 |
| `ok_split.audit_fraction` / `seed` | `0.2` / `20261125` | 簇内 Audit 切分比例与复现种子；每簇切分使用种子加簇 ID。 |
| `clustering.min_cluster_size` / `max_k` | `8` / `10` | 约束自适应分簇搜索，不代表固定分为 10 簇。 |
| `tiles.size` / `calibration.grid_size` | `448` / `3` | 原图局部裁剪边长与 Audit 网格边长；默认每张 Audit 图采 9 个位置。 |
| `thresholds.warning_percentile` / `high_percentile` / `high_multiplier` | `95` / `99.5` / `1.2` | 作用于各簇的 Audit Tile **CLS 多参考距离均值**；不是最近邻距离，也不是 Patch 阈值。 |
| `reports.top_n` | `100` | 仅用于报告展示，可由 `--top-n` 覆盖。 |

## 持久化产物与使用方式

默认机器目录：`outputs/artifacts/stage1/`。

| 文件 | 怎么得到、代表什么 | 用于什么 |
|---|---|---|
| `stage1_summary.json` | 汇总 OK 文件/唯一哈希组、分簇 K、silhouette、中心向量、分簇切分、Audit 阈值、实例分级计数和特征配置。`cluster_thresholds.<簇>.sample_count` 是 Audit **位置**数，不是原图或两两对照数。 | 检查样本量、分簇和阈值依据；Stage 2 引用其中 `clustering` 作为来源摘要，不把 CLS 阈值当 Patch 阈值。 |
| `ok_bank_metadata.json` | 两种记录：`kind=bank_image` 给 `cluster_id`、代表图 `image_path`；`kind=audit_score` 给 `cluster_id`、`audit_image_path`、`normalized_center`、距离统计和中位数对照等。 | Stage 2 从 Bank 记录重建参考名单、按 Audit 路径去重重建标定名单。记录总数不等于正常图片数。 |
| `instance_queries.json` | 每个实例一条 CLS 同簇同位置比较，按 `distance_mean` 降序；字段见下。 | Stage 2 继承参考域和裁剪位置；Guidance 通过 `instance_id` 联结证据。 |

默认人工目录：`outputs/reports/stage1/`，包含 `index.html`、`overview.svg`、`nearest_neighbor_gallery.html` 和 `samples/` PNG。图集文件名虽叫 `nearest_neighbor_gallery`，**右图展示的是中位排序参考而非最近参考**。本阶段不持久化每个位置的完整 Tile 特征矩阵，也不保存每条参考距离列表。

## `instance_queries.json` 字段

| 字段 | 含义与判读 |
|---|---|
| `instance_id`、`image_path`、`label`、`stage0_risk`、`stage0_proto_iou` | Stage 0 实例标识和风险副本，用于联结和追溯，不重算 Proto。 |
| `roi_832` | BBox 映射至 `832×832` 训练画布后的近似整数 `x,y,width,height`，与 `448` DINO 裁剪不是一套坐标。 |
| `assigned_ok_cluster_id`、`distance_to_cluster_centroid`、`second_cluster_distance` | 整图最近簇及最近/第二近簇中心距离，刻画参考域匹配；没有第二个簇时不应读取有意义的第二距离。 |
| `cluster_assignment_ambiguous` | 存在第二近簇且两中心距离差 `<0.02` 时为真。它是场景归属不明确提示，不是 NG 灰区概率。 |
| `query_tile`、`normalized_center` | `query_tile` 的 `x,y,width,height` 是**原图有效裁剪区域**，边缘时宽高可小于 448；`normalized_center` 才用于跨图定位。它仅对齐相对位置，不是关键点或像素配准。 |
| `score_metric`、`distance_mean` | 副本标记 `same_cluster_same_position_mean_cosine_distance`；均值越大，Tile 整体越偏离同簇参考。 |
| `distance_median/std/min/max`、`bank_support` | 单条 Query 对多个参考的中位数、离散程度、最小/最大及参考数。`distance_std` 反映参考之间的分数波动，不等于预测置信区间。 |
| `median_ok_tile` | 对参考按距离升序后取下标 `K//2` 对应的真实裁剪（偶数时取较靠后的中间项）。含参考图路径、裁剪框、归一化中心。偶数时可能不等于数值 `distance_median`，后者取两个中间距离的均值。只用于展示，不单独决定 Stage 1 或 2 分数。 |
| `low_threshold`、`high_threshold`、`stage1_risk` | 所属簇 CLS 阈值及距离等级。`normal` 只表示整个上下文较接近 OK，不能排除局部缺陷；`high` 可能是背景或场景偏差，不证实缺陷。 |

## 运行方式与图集关系

```bash
python scripts/run_stage1.py --input-dir data --config configs/stage1.json
```

入口从原图和标注重算 Stage 0 几何，不读取 Stage 0 的落盘 JSON。可用 `--top-n` 覆盖 `reports.top_n`，用 `--artifact-dir` 和 `--report-dir` 分别指定产物目录与报告目录。

当前落盘示例：227 个 OK 文件 → 114 个哈希组；簇 0 有 29 Bank / 7 Audit，簇 1 有 62 Bank / 16 Audit。簇 0 的 CLS 阈值约 `0.2405 / 0.3204`，簇 1 约 `0.2727 / 0.4624`。这是该次数据分布的结果，不是固定参数。

- **图集 1** 使用 `stage1_risk` 和归属模糊标志作为筛选条件，也显示中位数对照。**图集 3** 使用簇、参考和裁剪元数据解释 Stage 2 指标；**图集 4** 仅用 Stage 1 等级补充视觉背景。
- **图集 2** 使用 Stage 2 同口径的局部正负特征；Stage 1 只间接提供簇和 Audit 名单。整图 CLS 仅供分簇与归簇，不再导出独立向量文件。
