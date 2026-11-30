"""混合 KNN 与按重复图分组的折外线性探针。"""
from __future__ import annotations

import hashlib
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


def mixed_ok_ratio(queries, pool, targets, query_groups, pool_groups, k=15):
    ratios = []
    for vector, group in zip(queries, query_groups):
        scores = pool @ vector
        scores[pool_groups == group] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        nearest = eligible[np.argsort(scores[eligible])[-k:]]
        ratios.append(float((targets[nearest] == 0).mean()))
    return np.asarray(ratios)
