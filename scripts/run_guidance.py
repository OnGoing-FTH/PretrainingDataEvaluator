#!/usr/bin/env python3
"""生成标注审查图集。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.features.guidance_analysis import grouped_probe, image_groups, same_class_consistency
from src.reports.guidance_report import write_guidance_135


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root', type=Path, default=ROOT / 'outputs/artifacts')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'outputs/reports/guidance')
    parser.add_argument('--stage2-report-dir', type=Path, default=ROOT / 'outputs/reports/stage2')
    parser.add_argument('--top-n', type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.top_n <= 300:
        parser.error('--top-n must be between 1 and 300')

    def load(relative):
        return json.loads((args.artifact_root / relative).read_text(encoding='utf-8'))

    try:
        samples = load('stage2/local_probe_samples.json')
        with np.load(args.artifact_root / 'stage2/local_probe_vectors.npz', allow_pickle=False) as payload:
            vectors = payload['vectors']
        targets = np.asarray([r['target'] for r in samples])
        if vectors.ndim != 2 or len(vectors) != len(samples) or not np.isfinite(vectors).all():
            raise ValueError('局部探针向量与样本记录不一致。')
        groups = image_groups([ROOT / r['image_path'] for r in samples])
        probabilities, folds, evidence = grouped_probe(vectors, targets, groups)
        for row, score, fold, group in zip(samples, probabilities, folds, groups, strict=True):
            row.update(probability=float(score), fold=int(fold), image_group=str(group), core_gray=bool(.4 <= score <= .6))
        probe = dict(samples=samples, core_count=sum(r['core_gray'] for r in samples), folds=evidence,
                     core_interval=[.4, .6], defect_comparison_score_above=.6,
                     defect_comparison_limit_per_class=3, ok_comparison_seed=20261125, calibrated=False)
        records = load('stage0/instances.json')
        consistency = same_class_consistency(records, samples, vectors, groups)
        summary = write_guidance_135(
            records, load('stage1/instance_queries.json'),
            load('stage2/instance_anomaly_metrics.json'), args.report_dir,
            args.artifact_root / 'guidance', args.top_n,
            image_root=ROOT, stage2_report_dir=args.stage2_report_dir, probe=probe, consistency=consistency,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Guidance: {exc}\n')
    print(json.dumps(summary, ensure_ascii=False))
    print(args.report_dir / 'index.html')


if __name__ == '__main__':
    main()
