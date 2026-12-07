"""Stage 2：同簇同位置多参考的实例审查与局部探针特征。"""
from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.geometry.polygons import rasterize_polygon
from .dinov2_extractor import DinoV2Extractor, DinoV2Settings, read_bgr
from .image_cache import ImageCache
from .instance_anomaly import _measure_mask
from .ok_bank import crop_centered_tile
from .paired_patch import build_mean_reference_patch, score_query_against_mean_reference
from .threshold_calibration import calibrate_thresholds


METRIC = 'same_cluster_same_position_mean_patch_cosine_distance'


def run_stage2(stage0_records: list[dict[str, Any]], config: dict[str, Any], stage1_artifact_dir: Path):
    def load(name):
        return json.loads((stage1_artifact_dir / name).read_text(encoding='utf-8'))

    queries = {r['instance_id']: r for r in load('instance_queries.json')}
    if set(queries) != {r['instance_id'] for r in stage0_records}:
        raise ValueError('Stage 0/1 instance IDs differ; rerun both from the same dataset.')
    bank, audit = defaultdict(set), defaultdict(set)
    for item in load('ok_bank_metadata.json'):
        if item['kind'] == 'bank_image':
            bank[item['cluster_id']].add(item['image_path'])
        elif item['kind'] == 'audit_score':
            audit[item['cluster_id']].add(item['audit_image_path'])
    if not bank or set(bank) != set(audit):
        raise ValueError('Stage 2 needs Bank and Audit images for every OK cluster.')
    bank = {key: sorted(paths) for key, paths in bank.items()}
    audit = {key: sorted(paths) for key, paths in audit.items()}
    print('Stage 2: loading DINOv2', flush=True)
    extractor = DinoV2Extractor(DinoV2Settings(**config['feature']))
    stage1_feature = load('stage1_summary.json')['feature_extractor']
    stage2_feature = extractor.describe()
    if any(stage1_feature.get(key) != stage2_feature.get(key)
           for key in ('extractor', 'model_name', 'input_size', 'weights_sha256')):
        raise ValueError('Stage 1/2 DINOv2 feature settings differ; rerun Stage 1 with the same model and weights as Stage 2.')
    size = config['tiles']['size']
    read = ImageCache(lambda path: read_bgr(Path(path)))

    def crop(path, center):
        image = read(path)
        cx, cy = center['u'] * image.shape[1], center['v'] * image.shape[0]
        tile, bbox = crop_centered_tile(image, cx, cy, size)
        return tile, bbox, (round(cx - size / 2), round(cy - size / 2))

    @lru_cache(maxsize=16)
    def reference(cluster, u, v):
        return build_mean_reference_patch(extractor, (crop(path, {'u': u, 'v': v})[0] for path in bank[cluster]))

    grid = config['patch_calibration_grid_size']
    centers = [{'u': round((x + .5) / grid, 8), 'v': round((y + .5) / grid, 8)} for y in range(grid) for x in range(grid)]
    thresholds = {}
    for cluster, paths in audit.items():
        scores = []
        for index, center in enumerate(centers, 1):
            print(f'Stage 2 calibration cluster {cluster}: position {index}/{len(centers)} (Bank={len(bank[cluster])}, Audit={len(paths)})', flush=True)
            mean = reference(cluster, center['u'], center['v'])
            for _, patches in extractor.iter_bgr_batches_with_patches(crop(path, center)[0] for path in paths):
                scores.extend(score_query_against_mean_reference(p, mean).ravel() for p in patches)
        result = calibrate_thresholds(np.concatenate(scores), **config['patch_calibration'])
        thresholds[str(cluster)] = dict(result, cluster_id=cluster, audit_images=len(paths), calibration_positions=len(centers), score_metric=METRIC)
    print('Stage 2 local Audit calibration complete.', flush=True)

    metrics, maps, probe_samples, probe_vectors = [], {}, [], []
    cluster_cursor = defaultdict(int)
    rules = config['instance_rules']
    for n, record in enumerate(stage0_records, 1):
        if n == 1 or n % 25 == 0:
            print(f'Stage 2 instances: {n}/{len(stage0_records)}', flush=True)
        identifier = record['instance_id']
        one = queries[identifier]
        cluster, center = one['assigned_ok_cluster_id'], one['normalized_center']
        path = record['image_path']
        query, bbox, origin = crop(path, center)
        mask = rasterize_polygon(np.asarray(record['polygon_points'], np.float32) - np.asarray(origin), size, size)
        mean = reference(cluster, center['u'], center['v'])
        # One local Audit sample per instance, cycling the same cluster's independent OK files.
        candidates = audit[cluster]
        ok_path = candidates[cluster_cursor[cluster] % len(candidates)]
        cluster_cursor[cluster] += 1
        ok, ok_bbox, ok_origin = crop(ok_path, center)
        _, patches = extractor.embed_bgr_images_with_patches([query, ok])
        shape = (patches.shape[2], patches.shape[1])
        # Match spatial support and exclude reflected padding from both probe features.
        valid_mask = (mask > 0).astype(np.float32)
        for source, start in ((bbox, origin), (ok_bbox, ok_origin)):
            valid = np.zeros_like(valid_mask)
            x, y = source['x'] - start[0], source['y'] - start[1]
            valid[y:y + source['height'], x:x + source['width']] = 1
            valid_mask *= valid
        weights = cv2.resize(valid_mask, shape, interpolation=cv2.INTER_AREA)
        if weights.any():
            for target, source_path, source_bbox, patch in ((1, path, bbox, patches[0]), (0, ok_path, ok_bbox, patches[1])):
                vector = np.einsum('hw,hwd->d', weights, patch)
                probe_vectors.append(vector / max(np.linalg.norm(vector), 1e-12))
                probe_samples.append(dict(instance_id=identifier, target=target, image_path=source_path,
                                          query_tile=source_bbox, assigned_ok_cluster_id=cluster))
        else:
            # The sample pair has no usable shared support; still retain review metrics.
            pass
        score = score_query_against_mean_reference(patches[0], mean)
        anomaly = cv2.resize(score, (size, size), interpolation=cv2.INTER_LINEAR)
        threshold = thresholds[str(cluster)]
        low, high = threshold['warning_threshold'], threshold['high_threshold']
        values = _measure_mask(anomaly, mask, low, high, rules)
        kinds = []
        if mask.any():
            if values['mask_mean_anomaly'] < low and values['mask_normal_pixel_ratio'] >= rules['weak_normal_ratio']:
                kinds.append('suspected_weak_annotation')
            if values['mask_normal_pixel_ratio'] >= rules['coarse_normal_ratio'] or values['high_components'] >= 2:
                kinds.append('suspected_coarse_or_multiple')
            if values['outer_ring_anomaly'] >= values['inner_ring_anomaly'] + rules['boundary_margin']:
                kinds.append('suspected_boundary_misalignment')
            if values['mask_mean_anomaly'] > high:
                kinds.append('strong_visual_anomaly')
        metrics.append(dict(instance_id=identifier, image_path=path, label=record['label'],
                            stage0_risk=record['risk']['level'], stage0_proto_iou=record['proto']['iou_proto'],
                            assigned_ok_cluster_id=cluster, normalized_center=center, query_tile=bbox,
                            query_tile_virtual_origin={'x': origin[0], 'y': origin[1]}, median_ok_tile=one['median_ok_tile'],
                            bank_support=len(bank[cluster]), patch_low_threshold=low, patch_high_threshold=high,
                            patch_score_metric=METRIC, polygon_points=record['polygon_points'], candidate_types=kinds, **values))
        if set(kinds) & {'suspected_weak_annotation', 'suspected_coarse_or_multiple', 'suspected_boundary_misalignment'}:
            maps[identifier] = anomaly.astype(np.float16)
    kinds = ('suspected_weak_annotation', 'suspected_coarse_or_multiple', 'suspected_boundary_misalignment', 'strong_visual_anomaly')
    summary = dict(stage='stage2', scope='instance_only', feature_extractor=extractor.describe(),
                   reference_strategy=METRIC, cluster_patch_thresholds=thresholds, instance_count=len(metrics),
                   instance_candidate_counts={kind: sum(kind in item['candidate_types'] for item in metrics) for kind in kinds},
                   probe_sample_count=len(probe_samples))
    artifacts = dict(reference_metadata=dict(bank_by_cluster=bank, audit_by_cluster=audit, local_calibration_centers=centers),
                     instance_metrics=metrics, instance_maps=maps, probe_samples=probe_samples,
                     probe_vectors=np.asarray(probe_vectors, dtype=np.float32))
    return summary, artifacts
