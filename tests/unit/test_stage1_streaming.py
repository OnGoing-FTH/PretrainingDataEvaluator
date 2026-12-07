import numpy as np

from src.features.image_cache import ImageCache
from src.features.stage1_runner import _calibrate_clusters, _crop_at_normalized_center


class FakeExtractor:
    def __init__(self):
        self.crops = 0

    def embed_bgr_images(self, images):
        assert not isinstance(images, list)
        rows = []
        for image in images:
            self.crops += 1
            row = np.array([1, image[0, 0, 0] / 32], dtype=np.float32)
            rows.append(row / np.linalg.norm(row))
        return np.stack(rows)


def test_calibration_reuses_bank_features_and_matches_direct_pairs():
    bank, audit = ['b1', 'b2', 'b3', 'b4'], ['a1', 'a2', 'a3']
    images = {path: np.repeat((np.arange(64).reshape(8, 8, 1) + i * 5).astype(np.uint8), 3, axis=2)
              for i, path in enumerate(bank + audit)}
    config = {'tiles': {'size': 4}, 'calibration': {'grid_size': 2},
              'thresholds': {'warning_percentile': 95, 'high_percentile': 99.5, 'high_multiplier': 1.2}}
    extractor = FakeExtractor()
    _, scores, _ = _calibrate_clusters(extractor, {0: bank}, {0: audit}, config, images.__getitem__)
    assert extractor.crops == 4 * (len(bank) + len(audit))
    assert [score['audit_image_path'] for score in scores] == [path for path in audit for _ in range(4)]
    for score in scores:
        center = score['normalized_center']
        query, *refs = FakeExtractor().embed_bgr_images(
            _crop_at_normalized_center(images[path], center, 4)[0]
            for path in [score['audit_image_path'], *bank])
        distances = [1 - float(np.clip(query @ ref, -1, 1)) for ref in refs]
        ordered = sorted(zip(distances, bank), key=lambda pair: pair[0])
        assert score['distance_mean'] == round(float(np.mean(distances)), 8)
        assert score['median_ok_tile']['image_path'] == ordered[2][1]
        assert score['bank_support'] == len(bank)


def test_image_cache_evicts_by_bytes_and_bypasses_oversized_images():
    calls = []

    def read(n):
        calls.append(n)
        return np.zeros(n, dtype=np.uint8)

    cache = ImageCache(read, max_bytes=10)
    cache(4)
    cache(3)
    cache(4)  # mark as most recently used
    cache(5)  # evicts only 3
    cache(11)  # never cached and does not evict existing entries
    cache(4)
    cache(11)
    cache(3)
    assert calls == [4, 3, 5, 11, 11, 3]
