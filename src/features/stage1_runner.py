"""Stage 1：OK 整图自适应分簇、簇内同位置标定与缺陷查询。"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.geometry.letterbox import make_letterbox_transform

from .clustering import adaptive_ok_clustering, assign_to_ok_clusters
from .dinov2_extractor import DinoV2Extractor, DinoV2Settings, read_bgr
from .image_cache import ImageCache
from .ok_bank import crop_centered_tile
from .ok_selection import discover_ok_images, split_ok_images
from .threshold_calibration import calibrate_thresholds, classify_distance


def run_stage1(input_dir: Path, stage0_records: list[dict[str, Any]], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """以 OK 聚类定义视觉域，在簇内同位置进行 Audit 标定和实例评分。"""
    print('Stage 1: loading DINOv2', flush=True)
    extractor = DinoV2Extractor(DinoV2Settings(**config["feature"]))
    ok_images = discover_ok_images(input_dir)
    ok_groups = _hash_groups(ok_images)
    unique_ok = [paths[0] for _, paths in sorted(ok_groups.items())]
    print(f'Stage 1: embedding {len(unique_ok)} unique OK images for clustering', flush=True)
    ok_global_vectors = extractor.embed_global_bgr_images(read_bgr(path) for path in unique_ok)
    clustering = config["clustering"]
    labels, centers, clustering_info = adaptive_ok_clustering(ok_global_vectors, clustering["min_cluster_size"], clustering["max_k"], config["ok_split"]["seed"])
    group_cluster = {hash_key: int(label) for (hash_key, _), label in zip(sorted(ok_groups.items()), labels)}

    bank_by_cluster: dict[int, list[Path]] = defaultdict(list)
    audit_by_cluster: dict[int, list[Path]] = defaultdict(list)
    split_details: dict[str, Any] = {}
    for cluster_id in sorted(set(labels.tolist())):
        cluster_images = [path for hash_key, paths in ok_groups.items() if group_cluster[hash_key] == cluster_id for path in paths]
        bank, audit, metadata = split_ok_images(cluster_images, config["ok_split"]["audit_fraction"], config["ok_split"]["seed"] + cluster_id)
        bank_by_cluster[cluster_id], audit_by_cluster[cluster_id] = bank, audit
        split_details[str(cluster_id)] = {**metadata, "bank_images": len(bank), "audit_images": len(audit)}

    read = ImageCache(lambda path: read_bgr(Path(path)))
    thresholds, audit_scores, bank_metadata = _calibrate_clusters(extractor, bank_by_cluster, audit_by_cluster, config, read)
    print('Stage 1: assigning defect images to OK clusters', flush=True)
    image_assignments = _assign_non_ok_images(stage0_records, extractor, centers)
    queries = _build_instance_queries(stage0_records, image_assignments, extractor, bank_by_cluster, thresholds, config, read)
    summary = {
        "stage": "stage1",
        "ok_selection_rule": "Images whose paired LabelMe JSON contains no valid polygon are treated as OK.",
        "ok_images": len(ok_images),
        "unique_ok_image_groups": len(ok_groups),
        "duplicate_ok_images_excluded_from_bank": len(ok_images) - len(ok_groups),
        "clustering": {**clustering_info, "method": "KMeans on Letterbox-448 DINOv2 CLS; K selected by cosine silhouette score", "cluster_centers": centers.tolist()},
        "cluster_splits": split_details,
        "cluster_thresholds": thresholds,
        "feature_extractor": extractor.describe(),
        "tile_strategy": {**config["tiles"], "matching": "same_cluster_same_normalized_position"},
        "instance_queries": len(queries),
        "query_risk_counts": {level: sum(query["stage1_risk"] == level for query in queries) for level in ("high", "warning", "normal")},
    }
    bank_metadata.extend({"kind": "audit_score", **score} for score in audit_scores)
    return queries, summary, bank_metadata


def _hash_groups(images: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(images):
        groups[hashlib.sha256(path.read_bytes()).hexdigest()].append(path)
    return dict(groups)


def _calibrate_clusters(extractor: DinoV2Extractor, bank_by_cluster: dict[int, list[Path]], audit_by_cluster: dict[int, list[Path]], config: dict[str, Any], read) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    thresholds: dict[str, Any] = {}
    audit_scores: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    tile_size = config["tiles"]["size"]
    grid_size = config["calibration"]["grid_size"]
    centers = [{"u": round((index + 0.5) / grid_size, 8), "v": round((row + 0.5) / grid_size, 8)} for row in range(grid_size) for index in range(grid_size)]
    for cluster_id, bank_images in bank_by_cluster.items():
        audits = audit_by_cluster[cluster_id]
        by_position = []
        for index, center in enumerate(centers, 1):
            print(f'Stage 1 calibration cluster {cluster_id}: position {index}/{len(centers)} (Bank={len(bank_images)}, Audit={len(audits)})', flush=True)
            references, metadata_at_position = _embed_references(extractor, bank_images, center, tile_size, read)
            queries = extractor.embed_bgr_images(_crop_at_normalized_center(read(path), center, tile_size)[0] for path in audits)
            by_position.append([
                _score_reference_vectors(vector, references, metadata_at_position,
                    {"cluster_id": cluster_id, "audit_image_path": str(path), "normalized_center": center})
                for path, vector in zip(audits, queries, strict=True)
            ])
        scores = [score for row in zip(*by_position) for score in row]
        threshold = calibrate_thresholds(np.asarray([item["distance_mean"] for item in scores]), **config["thresholds"])
        threshold.update({"cluster_id": cluster_id, "bank_images": len(bank_images), "audit_images": len(audit_by_cluster[cluster_id]), "score_metric": "same_cluster_same_position_mean_cosine_distance"})
        thresholds[str(cluster_id)] = threshold
        audit_scores.extend(scores)
        metadata.extend({"kind": "bank_image", "cluster_id": cluster_id, "image_path": str(path)} for path in bank_images)
    return thresholds, audit_scores, metadata


def _embed_references(extractor, paths, center, size, read):
    metadata = []

    def tiles():
        for path in paths:
            tile, source = _crop_at_normalized_center(read(path), center, size)
            metadata.append({"image_path": str(path), **source, "normalized_center": center})
            yield tile

    return extractor.embed_bgr_images(tiles()), metadata


def _score_reference_vectors(query, references, metadata, payload):
    ordered = sorted(
        ((1.0 - float(np.clip(query @ vector, -1.0, 1.0)), meta)
         for vector, meta in zip(references, metadata, strict=True)), key=lambda item: item[0])
    values = np.asarray([item[0] for item in ordered])
    return {**payload, "distance_mean": round(float(values.mean()), 8), "distance_median": round(float(np.median(values)), 8), "distance_std": round(float(values.std()), 8), "distance_min": round(float(values.min()), 8), "distance_max": round(float(values.max()), 8), "bank_support": len(values), "median_ok_tile": ordered[len(ordered) // 2][1]}


def _assign_non_ok_images(records: list[dict[str, Any]], extractor: DinoV2Extractor, centers: np.ndarray) -> dict[str, dict[str, Any]]:
    image_paths = sorted({record["image_path"] for record in records})
    vectors = extractor.embed_global_bgr_images(read_bgr(Path(path)) for path in image_paths)
    assigned, nearest, second = assign_to_ok_clusters(vectors, centers)
    return {path: {"assigned_ok_cluster_id": int(cluster), "distance_to_cluster_centroid": round(float(distance), 8), "second_cluster_distance": round(float(second_distance), 8), "cluster_assignment_ambiguous": bool(not np.isnan(second_distance) and second_distance - distance < 0.02)} for path, cluster, distance, second_distance in zip(image_paths, assigned, nearest, second)}


def _build_instance_queries(records: list[dict[str, Any]], assignments: dict[str, dict[str, Any]], extractor: DinoV2Extractor, bank_by_cluster: dict[int, list[Path]], thresholds: dict[str, Any], config: dict[str, Any], read) -> list[dict[str, Any]]:
    tile_size = config["tiles"]["size"]
    results = []
    for index, record in enumerate(records, 1):
        if index == 1 or index % 25 == 0:
            print(f'Stage 1 instances: {index}/{len(records)}', flush=True)
        image = read(Path(record["image_path"]))
        height, width = image.shape[:2]
        x1, y1, x2, y2 = record["geometry"]["bbox_xyxy"]
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        query_tile, query_source = crop_centered_tile(image, center_x, center_y, tile_size)
        center = _normalized_center(center_x, center_y, width, height)
        assignment = assignments[record["image_path"]]
        vector = extractor.embed_bgr_images([query_tile])[0]
        references, metadata = _embed_references(extractor, bank_by_cluster[assignment["assigned_ok_cluster_id"]], center, tile_size, read)
        score = _score_reference_vectors(vector, references, metadata,
            {"query_tile": query_source, "normalized_center": center, **assignment})
        threshold = thresholds[str(score["assigned_ok_cluster_id"])]
        transform = make_letterbox_transform(record["source_size"]["width"], record["source_size"]["height"], record["letterbox"]["target_size"])
        x1, y1, x2, y2 = record["geometry"]["bbox_xyxy"]
        results.append({"instance_id": record["instance_id"], "image_path": record["image_path"], "label": record["label"], "stage0_risk": record["risk"]["level"], "stage0_proto_iou": record["proto"]["iou_proto"], "roi_832": {"x": round(x1 * transform.scale + transform.pad_left), "y": round(y1 * transform.scale + transform.pad_top), "width": round((x2 - x1) * transform.scale), "height": round((y2 - y1) * transform.scale)}, "score_metric": "same_cluster_same_position_mean_cosine_distance", "low_threshold": threshold["warning_threshold"], "high_threshold": threshold["high_threshold"], "stage1_risk": classify_distance(score["distance_mean"], threshold), **score})
    return sorted(results, key=lambda item: item["distance_mean"], reverse=True)


def _normalized_center(x: float, y: float, width: int, height: int) -> dict[str, float]:
    return {"u": round(float(np.clip(x / width, 0, 1)), 8), "v": round(float(np.clip(y / height, 0, 1)), 8)}


def _crop_at_normalized_center(image: np.ndarray, center: dict[str, float], tile_size: int) -> tuple[np.ndarray, dict[str, int]]:
    height, width = image.shape[:2]
    return crop_centered_tile(image, center["u"] * width, center["v"] * height, tile_size)
