# YOLO-Seg 训前 DINOv2 数据审查

审查结果用于人工复核。流程不修改原图或标签，不生成 CSV。

## 数据流

1. **Stage 0：几何与 Proto 预检。** 解析实例 Polygon，计算几何并模拟 `832×832 → 208×208 → 832×832` 掩膜留存。
2. **Stage 1：正常参考域。** OK 图按内容去重，整图 Letterbox-448 的 CLS 用于 OK 分簇和含标注图的簇指派。簇内 Bank/Audit 隔离；在原图裁局部 Tile，用同簇同位置的全部 Bank 参考标定和判断。整图 CLS 不单独导出；中位数 OK Tile 仅供查看。
3. **Stage 2：实例 Patch 审查。** 在独立 Audit 的固定局部位置标定簇级 Patch 阈值；对已有实例做局部 Patch 比较与 Polygon 内外统计，并导出灰区探针所需的局部正负样本特征。只运行实例流程。
4. **Guidance：标注审查图集。** 疑似虚标、折外灰区、粗标／多点／错位、Proto 留存风险、同类缺陷一致性。

## 运行

```bash
source /home/fth/miniconda3/bin/activate
conda activate py11
python -m pip install -r configs/guidance-requirements.txt
python scripts/run_batch.py "/path/to/数据集A" "/path/to/数据集B" --top-n 100
```

传一个目录也可以。脚本逐个运行 Stage 0–2 和 Guidance，每次在 `outputs/runs/` 下新建批次目录（可用 `--output-root` 改位置）；每个数据集的 `artifacts/` 和 `reports/` 独立保存，无需清空旧输出。批次结束时终端打印总览 `index.html`，旁边的 `summary.json` 记录结果。某个数据集失败时跳过它的后续阶段、继续处理其他目录；只要有失败，最终退出码为 `1`。

### 看进度与排查中断

启动后立即打印批次 `index.html` 路径。刷新页面可看最后记录的阶段，也可打开每个数据集的 `run.log`（包含阶段输出、耗时、进程内存和 Linux/WSL 可用内存及 swap）。WSL 重启后仍可打开已有文件；若页面显示「未记录结束」，说明没有收到退出结果，不能据此断定具体原因。日志不是断点续跑记录。

批量入口默认在 Linux/WSL `MemAvailable` 低于 3072 MiB 时停止当前阶段并记录原因。可用 `--min-available-mib 4096` 提高保护线，`0` 关闭。它是定期采样的软保护，不是内存硬限制，也不监控显存。Stage 1/2 的裁剪按批处理，每阶段解码原图缓存上限为 256 MiB，仍使用全部同簇 Bank 参考。

### DINOv2 权重

Stage 1/2 默认使用项目根目录的 `best_merged.pt`（本地 LoRA 合并检查点，已用 `transformers==4.57.6` 验证）。程序只把 `model.backbone.*` 装载到模型，不构建或执行 `decode_head`。批量入口的 `--weights /path/to/checkpoint.pt` 会同时覆盖两个阶段的权重；单阶段入口也支持 `--weights`。若要恢复官方 Torch Hub 模型，将两个配置的 `feature.weights_path` 设为 `null`。本地权重路径和 SHA-256 记录在阶段摘要 JSON 中。

更换权重后请重新运行 Stage 1、Stage 2 和 Guidance，不要混用旧特征产物。

### 手动运行各阶段

需要单独调试阶段时，也可使用原有入口：

```bash
python scripts/run_stage0.py --input-dir data
python scripts/run_stage1.py --input-dir data
python scripts/run_stage2.py --input-dir data
python scripts/run_guidance.py --top-n 100
```

统一入口：[outputs/reports/guidance/index.html](outputs/reports/guidance/index.html)。机器结果位于 `outputs/artifacts/`，人工报告位于 `outputs/reports/`。`--top-n` 限制展示条数，不截断机器候选。若复跑并更换方案，请使用空产物和报告目录，避免残留旧文件。

- [总体框架](YOLO-Seg%20训前%20DINOv2%20数据审查框架.md)
- [工作流及参数索引](docs/parameter/README.md)
- [Stage 0](docs/architecture/stage0.md) · [Stage 1](docs/architecture/stage1.md) · [Stage 2](docs/architecture/Stage2.md)
