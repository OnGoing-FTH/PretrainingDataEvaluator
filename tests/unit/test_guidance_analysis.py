import numpy as np
from src.features.guidance_analysis import grouped_probe


def test_probe_keeps_duplicate_groups_in_one_fold():
    rng=np.random.default_rng(4)
    groups=np.repeat(np.arange(20).astype(str),2)
    targets=np.repeat(np.arange(20)%2,2)
    vectors=rng.normal(size=(40,6))+targets[:,None]
    probabilities,assignments,evidence=grouped_probe(vectors,targets,groups)
    assert np.isfinite(probabilities).all()
    assert all(len(set(assignments[groups==group]))==1 for group in groups)
    assert all(not set(fold['train_groups']) & set(fold['validation_groups']) for fold in evidence)
