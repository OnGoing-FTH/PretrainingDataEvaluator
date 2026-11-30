# YOLO-Seg 训前 DINOv2 数据审查

审查结果用于人工复核。流程不修改原图或标签，不生成 CSV。

## 数据流

1. **Stage 0：几何与 Proto 预检。** 解析实例 Polygon，计算几何并模拟 `832×832 → 208×208 → 832×832` 掩膜留存。
2. **Stage 1：正常参考域。** OK 图按内容去重，整图 Letterbox-448 的 CLS 用于 OK 分簇和含标注图的簇指派。簇内 Bank/Audit 隔离；在原图裁局部 Tile，用同簇同位置的全部 Bank 参考标定和判断。整图 CLS 不单独导出；中位数 OK Tile 仅供查看。
3. **Stage 2：实例 Patch 审查。** 在独立 Audit 的固定局部位置标定簇级 Patch 阈值；对已有实例做局部 Patch 比较与 Polygon 内外统计，并导出灰区探针所需的局部正负样本特征。只运行实例流程。
4. **Guidance：标注审查图集。** 疑似虚标、折外灰区、粗标／多点／错位、Proto 留存风险。

## 运行

```bash
source /home/fth/miniconda3/bin/activate
conda activate py11
python -m pip install -r configs/guidance-requirements.txt
python scripts/run_stage0.py --input-dir data
python scripts/run_stage1.py --input-dir data
python scripts/run_stage2.py --input-dir data
python scripts/run_guidance.py --top-n 100
```

统一入口：[outputs/reports/guidance/index.html](outputs/reports/guidance/index.html)。机器结果位于 `outputs/artifacts/`，人工报告位于 `outputs/reports/`。`--top-n` 限制展示条数，不截断机器候选。若复跑并更换方案，请使用空产物和报告目录，避免残留旧文件。

- [总体框架](YOLO-Seg%20训前%20DINOv2%20数据审查框架.md)
- [工作流及参数索引](docs/parameter/README.md)
- [Stage 0](docs/architecture/stage0.md) · [Stage 1](docs/architecture/stage1.md) · [Stage 2](docs/architecture/Stage2.md)
