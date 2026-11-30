import numpy as np

from src.features.paired_patch import build_mean_reference_patch, score_query_against_mean_reference


def test_patch_score_equals_mean_of_paired_cosine_distances():
    refs = np.array([[[[1., 0.]]], [[[0., 1.]]]], dtype=np.float32)

    class Extractor:
        def iter_bgr_batches_with_patches(self, tiles):
            yield None, refs[:1]
            yield None, refs[1:]

    mean = build_mean_reference_patch(Extractor(), [None, None])
    assert np.allclose(score_query_against_mean_reference(refs[0], mean), [[.5]])
