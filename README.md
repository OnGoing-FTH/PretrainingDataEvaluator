# YOLO-Seg 训前 DINOv2 数据审查框架

面向 YOLO-Seg 训练前数据质量审查的工程框架。项目遵循“单次前向推理、特征多路复用”的原则：先通过纯几何规则筛除物理不可学样本，再使用 `dinov2_vitb14_reg` 提取特征，并将特征复用于多类量化审查引擎，最终导出可供标注复核的可视化图集与修改 SOP。

整体方案详见：[YOLO-Seg 训前 DINOv2 数据审查框架.md](./YOLO-Seg%20训前%20DINOv2%20数据审查框架.md)。

## 审查流程

1. **Stage 0 - 几何解析与物理极限预检**：解析 YOLO-Seg 多边形，计算紧致 BBox、面积、长宽比、填充率，并模拟 Proto 1/4 下采样后的掩膜留存情况。
2. **Stage 1 - OK 记忆库与动态阈值标定**：将同名 LabelMe JSON 中没有有效 Polygon 的图片视为 OK，固定切分为互不泄露的 `OK_Bank` 与 `OK_Audit`，通过 Audit 对 Bank 的近邻距离分布标定正常和显著异常阈值。
3. **Stage 2 - DINOv2 双流特征提取**：
   - 实例级流：围绕标注实例裁剪，生成局部异常图、实例向量和几何向量。
   - 整图级流：滑窗扫描整图，生成全图异常热力图和正常区域特征池。
4. **量化审查与报告导出**：复用异常图、实例特征、几何特征和全图热力图，执行多项审查并输出图集。

## 五类输出图集

| 图集 | 目标问题 | 主要判定依据 |
| --- | --- | --- |
| 图集 1：疑似过标 / 虚标 | 标注内容与正常背景无明显差异 | Mask 内异常弱、特征空间邻近 OK |
| 图集 2：灰区对齐 | OK／NG 判定边界模糊 | 五折逻辑回归折外分数，核心灰区 0.40–0.60 |
| 图集 3：粗框 / 一框包多点 / 错位 | Polygon 包含过多背景或边界错位 | 内部背景污染率、内外环带异常落差 |
| 图集 4：疑似漏标扫雷 | 标注区域外存在显著异常区域 | 屏蔽已标注区域后的异常连通域检测 |
| 图集 5：Proto 1/4 消失 / 断裂预警 | 小目标在分割原型尺寸下不可学习 | 下采样 IoU、非零像素数、连通域断裂 |

## 目录结构

```text
.
├── configs/              # 模型、阈值与运行配置
├── data/
│   ├── raw/              # 原始 YOLO-Seg 数据集
│   ├── interim/          # 中间切片、临时掩膜和缓存
│   ├── processed/        # 清洗或标准化后的数据
│   └── ok_bank/          # OK 记忆库与 Faiss 索引产物
├── docs/
│   ├── architecture/     # 架构设计和技术说明
│   └── sop/              # 标注复核和数据清洗 SOP
├── outputs/
│   ├── artifacts/        # 特征、索引、聚类和统计产物
│   ├── logs/             # 运行日志
│   └── reports/          # PNG、HTML 和汇总审查报告
├── scripts/              # 命令行和 CI 执行入口
├── src/
│   ├── calibration/      # OK_Bank、Faiss 与动态阈值标定
│   ├── engines/          # Mask 纯度、漏标扫描和线性探针引擎
│   ├── features/         # DINOv2 模型加载、切片和双流特征提取
│   ├── geometry/         # 多边形、BBox 与 Proto 1/4 几何预检
│   ├── pipeline/         # 端到端流程编排
│   ├── reports/          # 五类图集及 HTML/PNG 渲染
│   └── utils/            # 配置、日志、IO 和可视化公共能力
└── tests/
    ├── integration/      # 端到端流程集成测试
    └── unit/             # 模块级单元测试
```

## Stage 0：832 / 208 几何与 Proto 预检

Stage 0 固定使用 YOLOv11-Seg 训练尺寸 `832 x 832`，并按 `1/4` 分割原型步长模拟 `208 x 208` Proto 网格。实现遵循等比例 Letterbox 映射：先将原图与 Polygon Mask 对齐到 `832 x 832`，再下采样、二值化并还原，以计算 `IoU_proto`、Proto 非零像素数和连通域断裂。

人工审查结果以 HTML 图集为主：文字、指标与图表采用浏览器原生文字和 SVG 矢量图，原图与 Mask 面板保留 PNG；机器可读中间结果为 JSON，项目不生成 CSV 结果文件。

```bash
source /home/fth/miniconda3/bin/activate
conda activate py11
python scripts/run_stage0.py --input-dir data
```

默认输入优先支持当前数据目录的 LabelMe `PNG + JSON` 标注，也兼容标准 YOLO-Seg `TXT + 图片` 标注。报告默认写入 `outputs/reports/stage0/`，指标与实例记录写入 `outputs/artifacts/stage0/`。

## Stage 1：OK 记忆库与动态阈值标定

Stage 1 使用官方 `dinov2_vitb14_reg` 在 `448 x 448` 固定物理视野上提取 L2 标准化特征。无有效 Polygon 的图片划入 OK 候选集，并按固定随机种子切为 `80% OK_Bank / 20% OK_Audit`。Audit 从不进入 Bank，阈值由 Audit 对 Bank 的 1-NN 余弦距离分布自动标定：`P95` 为预警线，`P99.5 x 1.2` 为显著异常线。缺陷实例查询使用以实例中心为锚点的固定 `448 x 448` 上下文 Tile，确保 Query、Bank 与 Audit 的物理视野一致。

```bash
source /home/fth/miniconda3/bin/activate
conda activate py11
python scripts/run_stage1.py --input-dir data --top-n 100
```

报告写入 `outputs/reports/stage1/`，包含缺陷 Query 与最近 OK Tile 的可读对照；产物写入 `outputs/artifacts/stage1/`，包括阈值、查询记录、OK Tile 元数据及压缩特征矩阵（NPZ）。

## Stage 2：DINOv2 Patch 双流异常审查

Stage 2 复用 `dinov2_vitb14_reg` 的 `32 x 32` Patch Token，并直接继承新版 Stage 1 的 OK 图簇、簇内 OK_Bank/Audit、归一化对齐位置与中位数展示参考。每个实例/滑窗只与**同簇、同归一化位置**的全部 OK 参考逐位置比较，Patch 分数是多参考余弦距离均值；Stage 1 选出的中位数距离 OK Tile 仅用于可视化对照。Patch 阈值按簇由独立 OK_Audit 标定。实例流评估 Polygon 内外的异常分布，用于发现疑似虚标、粗标和边界错位；整图流通过重叠滑窗的最小异常距离融合，屏蔽现有标注后提取疑似漏标，同时审查 Audit OK 图是否存在污染。

```bash
source /home/fth/miniconda3/bin/activate
conda activate py11
python scripts/run_stage2.py --input-dir data --top-n 100
```

报告写入 `outputs/reports/stage2/`，包括疑似虚标、粗标/错位、疑似漏标和 OK 污染四类 HTML 图集；机器可读的阈值、实例指标、候选清单和 Patch 原型写入 `outputs/artifacts/stage2/`。不保存无必要的全量高分辨率异常图，避免审查产物膨胀。

## 新版指导图集（1、3、5）

完成 Stage 0–2 后执行：

```bash
python scripts/run_guidance.py --top-n 100
```

入口为 `outputs/reports/guidance/index.html`。新版覆盖图集 1（疑似虚标）、图集 3（粗标/多点/边界错位）、图集 5（Proto 风险 × 视觉证据）；图集 2 [仅保留灰区线性探针方案](docs/architecture/Stage2.md)，尚未接入新版生成流程；图集 4 待独立迁移。旧页不从新版首页链接。

Guidance 按 `instance_id` 联结 Stage 0–2 的 JSON，不运行 DINOv2、不重建 Bank，也不修改标注。实例页只复用 Stage 2 当前图集实际发布且对齐可信的热图，缺失或无法对齐时明确标记；中位数 OK Tile 仅供对照。自定义 Stage 2 报告路径可使用 `--stage2-report-dir`。`--top-n` 只限制 HTML 展示，完整候选、`evidence_index.json` 和 `summary_135.json` 写入 `outputs/artifacts/guidance/`，无 CSV。

## 数据约定

- 输入数据为原图与 YOLO-Seg `.txt` 标注；每行标注包含类别与归一化多边形顶点。
- `data/raw/` 保持源数据只读；所有中间结果写入 `data/interim/` 或 `outputs/artifacts/`。
- 经人工复核确认的正常样本用于构建 `data/ok_bank/` 中的 OK 记忆库。
- 争议标注不得仅删除 `.txt` 中的多边形行后保留原图；应移除整图，或对争议区域进行合规的背景修复后再参与训练。

## 推荐实现顺序

1. 完成 YOLO-Seg 标注读取、多边形栅格化、紧致 BBox 和 Proto 1/4 模拟。
2. 完成 DINOv2 推理封装、切片策略、Patch 特征与异常距离计算。
3. 构建 OK 记忆库、Faiss 检索和动态阈值标定流程。
4. 实现四个审查引擎及严重度排序。
5. 实现五类 PNG/HTML 图集、汇总统计和标注修改 SOP 导出。
6. 将完整流程封装为 `scripts/` 下可供 CI 调用的命令行入口。

## 设计原则

- 单次 DINOv2 前向推理，最大化复用实例级与整图级特征。
- 阈值由 OK 审计集的实际距离分布标定，避免静态经验参数。
- 输出面向标注复核：每一条告警均应带有原图、热力图、对照样本或明确的几何证据。
- 保留中间产物的可追溯性，支持训练前数据门禁和问题回放。
