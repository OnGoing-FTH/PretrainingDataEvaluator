"""按重复图分组的折外线性探针。"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def image_groups(paths):
    cache = {}
    for path in paths:
        if path not in cache:
            cache[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return np.asarray([cache[path] for path in paths])


def grouped_probe(vectors, targets, groups, folds=5):
    """每张原图及其精确重复文件只进入一个验证折。"""
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=20261125)
    probabilities = np.full(len(targets), np.nan)
    assignments = np.full(len(targets), -1, dtype=int)
    evidence = []
    for fold, (train, valid) in enumerate(splitter.split(vectors, targets, groups)):
        if set(groups[train]) & set(groups[valid]):
            raise ValueError("Image group leakage in probe")
        if len(np.unique(targets[train])) != 2:
            raise ValueError("Probe training fold requires both OK and NG groups")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000, random_state=42))
        model.fit(vectors[train], targets[train])
        probabilities[valid] = model.predict_proba(vectors[valid])[:, 1]
        assignments[valid] = fold
        evidence.append({'fold': fold, 'train_groups': sorted(set(groups[train])), 'validation_groups': sorted(set(groups[valid]))})
    if not np.isfinite(probabilities).all():
        raise ValueError('Incomplete out-of-fold predictions')
    return probabilities, assignments, evidence


def same_class_consistency(records, samples, vectors, groups):
    """按同类跨图近邻排序；只使用已有的正样本实例向量。"""
    by_id = {record['instance_id']: record for record in records}
    classes = {record['label']: [] for record in records}
    seen = set()
    for row, vector, group in zip(samples, vectors, groups, strict=True):
        if row['target'] != 1:
            continue
        identifier = row['instance_id']
        record = by_id[identifier]
        if identifier in seen or Path(row['image_path']) != Path(record['image_path']):
            raise ValueError(f'{identifier}: 同类复核样本与 Stage 0 实例不一致')
        seen.add(identifier)
        vector = np.asarray(vector, dtype=np.float64)
        norm = np.linalg.norm(vector)
        if np.isfinite(norm) and norm > 0:
            classes[record['label']].append((identifier, str(group), row['query_tile'], vector / norm))

    total = {label: 0 for label in classes}
    for record in records:
        total[record['label']] += 1
    k, min_groups, fraction = 5, 25, 0.10
    result = []
    for label, rows in sorted(classes.items()):
        group_count = len({row[1] for row in rows})
        ranked = []
        if group_count >= min_groups:
            matrix = np.asarray([row[3] for row in rows], dtype=np.float64)
            scores = np.clip(matrix @ matrix.T, -1, 1)
            for i, (identifier, group, tile, _) in enumerate(rows):
                best = {}
                for j, (ref_id, ref_group, ref_tile, _) in enumerate(rows):
                    if ref_group == group:
                        continue
                    similarity = float(scores[i, j])
                    previous = best.get(ref_group)
                    if previous is None or (-similarity, ref_id) < (-previous['similarity'], previous['instance_id']):
                        best[ref_group] = dict(instance_id=ref_id, image_group=ref_group,
                                               similarity=similarity, query_tile=ref_tile)
                neighbors = sorted(best.values(), key=lambda ref: (-ref['similarity'], ref['instance_id']))[:k]
                ranked.append(dict(instance_id=identifier, image_group=group, query_tile=tile,
                                   score=sum(ref['similarity'] for ref in neighbors) / k,
                                   reference_groups=len(best), neighbors=neighbors))
        ranked.sort(key=lambda row: (row['score'], row['instance_id']))
        budget = math.ceil(len(ranked) * fraction)
        for rank, row in enumerate(ranked, 1):
            row.update(rank=rank, selected=rank <= budget)
        result.append(dict(label=label, instances=total[label], usable_vectors=len(rows),
                           image_groups=group_count, review_count=budget, ranked=ranked))
    return dict(k=k, min_image_groups=min_groups, review_fraction=fraction, calibrated=False,
                review_count=sum(item['review_count'] for item in result), classes=result)
