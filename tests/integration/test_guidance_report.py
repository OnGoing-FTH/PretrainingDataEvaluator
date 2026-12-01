import json

import cv2
import numpy as np
import pytest

from src.reports.guidance_report import write_guidance_135


def test_empty_guidance_publishes_only_current_pages(tmp_path):
    result = write_guidance_135([], [], [], tmp_path, tmp_path, 100)
    assert result['instances'] == 0
    assert {p.name for p in tmp_path.glob('*.html')} == {
        'index.html', '01_overlabel.html', '02_gray_zone.html', '03_mask_quality.html', '04_proto.html', '05_same_class.html',
    }
    index = (tmp_path / 'index.html').read_text(encoding='utf-8')
    assert '疑似漏标' not in index
    assert '本页只编排' not in index
    assert 'missing_annotation_status' not in result
    assert not list(tmp_path.rglob('*.csv'))


def test_joint_rules_and_gallery_limits(tmp_path):
    cv2.imwrite(str(tmp_path / 'source.png'), np.zeros((500, 500, 3), dtype=np.uint8))
    records, queries, metrics = [], [], []
    for i in range(3):
        shared = dict(instance_id=f'fixed:{i}', image_path='source.png', label='样本')
        points = [[240, 240], [260, 240], [250, 260]]
        records.append(dict(shared, polygon_points=points, source_size={'width': 500, 'height': 500},
                            proto={'iou_proto': .3 if i == 2 else .9, 'proto_nonzero_pixels': 4, 'fragmented': False},
                            risk={'level': 'high' if i == 2 else 'pass', 'score': i,
                                  'reasons': ['proto_iou_below_threshold'] if i == 2 else []}))
        tile = {'x': 26, 'y': 26, 'width': 448, 'height': 448}
        reference = dict(shared, assigned_ok_cluster_id=0, normalized_center={'u': .5, 'v': .5}, bank_support=2,
                         median_ok_tile=dict(tile, image_path='source.png'))
        queries.append(dict(reference, stage1_risk='normal', distance_mean=.1, low_threshold=.2,
                            high_threshold=.4, cluster_assignment_ambiguous=i == 1))
        metrics.append(dict(reference, polygon_points=points, query_tile=tile,
                            patch_score_metric='same_cluster_same_position_mean_patch_cosine_distance',
                            patch_low_threshold=.25, patch_high_threshold=.5,
                            candidate_types=['suspected_weak_annotation', 'suspected_coarse_or_multiple', 'suspected_boundary_misalignment'],
                            mask_mean_anomaly=.1, mask_normal_pixel_ratio=.9, high_components=1,
                            outer_ring_anomaly=.3, inner_ring_anomaly=.2))
    source_report = tmp_path / 'stage2'
    (source_report / 'samples').mkdir(parents=True)
    cv2.imwrite(str(source_report / 'samples/fixed_0_heat.png'), np.zeros((448, 448, 3), dtype=np.uint8))
    (source_report / 'instance_panels.json').write_text(json.dumps({'fixed:0': {'heat': 'samples/fixed_0_heat.png'}}), encoding='utf-8')
    report, artifacts = tmp_path / 'report', tmp_path / 'artifacts'
    probe = {'core_count': 2, 'samples': [dict(instance_id='fixed:0', target=0, probability=.4095,
                                             core_gray=True, query_tile=tile, image_path='source.png'),
                                         dict(instance_id='fixed:1', target=1, probability=.91,
                                              core_gray=False, query_tile=tile, image_path='source.png'),
                                         dict(instance_id='fixed:2', target=1, probability=.55,
                                              core_gray=True, query_tile=tile, image_path='source.png')]}
    consistency = dict(k=5, min_image_groups=25, review_fraction=.1, review_count=1, classes=[
        dict(label='样本', usable_vectors=25, instances=25, image_groups=25, review_count=1,
             ranked=[dict(instance_id='fixed:2', query_tile=tile, rank=1, score=.3, reference_groups=24,
                          neighbors=[dict(instance_id='fixed:0', query_tile=tile, similarity=.4)])]),
    ])
    summary = write_guidance_135(records, queries, metrics[::-1], report, artifacts, 2,
                                 image_root=tmp_path, stage2_report_dir=source_report, probe=probe,
                                 consistency=consistency)
    same_class = (report / '05_same_class.html').read_text(encoding='utf-8')
    assert '同类近邻 1｜相似度 0.4000' in same_class and 'Proto IoU 0.300' in same_class
    assert (report / 'samples/same_class_0.png').is_file()
    assert summary['same_class_review_candidates'] == summary['same_class_displayed'] == 1
    assert json.loads((artifacts / 'guidance_same_class.json').read_text()) == consistency
    gray = (report / '02_gray_zone.html').read_text(encoding='utf-8')
    assert '缺陷分数：0.4095' in gray
    assert '原始 OK 图复核' in gray and '原始缺陷图复核' in gray
    assert '类别：样本' in gray
    ok_crop = cv2.imread(str(report / 'samples/gray_review_ok_0.png'))
    defect_crop = cv2.imread(str(report / 'samples/gray_defect_0_0.png'))
    assert not ok_crop.any()
    review_crop = cv2.imread(str(report / 'samples/gray_review_defect_0.png'))
    assert np.any(np.all(defect_crop == [0, 255, 255], axis=-1))
    assert np.any(np.all(review_crop == [0, 255, 255], axis=-1))
    assert '验证折' not in gray and '请核对' not in gray
    assert '这页用来做什么' not in gray
    assert summary['overlabel_candidates'] == 1
    assert summary['mask_quality_candidates'] == 3  # overlapping rules count once per instance
    assert summary['proto_visual_joint_candidates'] == 1
    assert '../stage2/samples/fixed_0_heat.png' in (report / '01_overlabel.html').read_text()
    assert '共 3 个候选，展示 2 个' in (report / '03_mask_quality.html').read_text()
    assert '100.0%' not in (report / '04_proto.html').read_text()
    evidence = json.loads((artifacts / 'evidence_index.json').read_text())
    assert evidence['fixed:2']['stage0']['risk']['level'] == 'high'
    with pytest.raises(ValueError, match='证据不一致'):
        write_guidance_135(records, queries, [dict(metrics[0], bank_support=99)], report, artifacts, 1)


def test_proto_can_be_reported_without_visual_evidence(tmp_path):
    record = dict(instance_id='proto:1', image_path='not-needed.png', label='样本',
                  polygon_points=[[1, 1], [2, 1], [2, 2]], source_size={'width': 832, 'height': 832},
                  risk={'level': 'high', 'score': 80, 'reasons': ['proto_insufficient_pixels']},
                  proto={'iou_proto': .1, 'proto_nonzero_pixels': 1, 'fragmented': False})
    result = write_guidance_135([record], [], [], tmp_path, tmp_path, 10)
    assert result['without_stage2'] == 1
    assert result['proto_visual_joint_candidates'] == 1
    assert '未评估' in (tmp_path / '04_proto.html').read_text()
