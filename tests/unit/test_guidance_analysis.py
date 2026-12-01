import numpy as np
from src.features.guidance_analysis import grouped_probe, same_class_consistency


def test_probe_keeps_duplicate_groups_in_one_fold():
    rng=np.random.default_rng(4)
    groups=np.repeat(np.arange(20).astype(str),2)
    targets=np.repeat(np.arange(20)%2,2)
    vectors=rng.normal(size=(40,6))+targets[:,None]
    probabilities,assignments,evidence=grouped_probe(vectors,targets,groups)
    assert np.isfinite(probabilities).all()
    assert all(len(set(assignments[groups==group]))==1 for group in groups)
    assert all(not set(fold['train_groups']) & set(fold['validation_groups']) for fold in evidence)


def test_same_class_ranks_low_and_excludes_same_file_group():
    records = [dict(instance_id=str(i), image_path=f'{i}.png', label='common' if i < 26 else 'rare')
               for i in range(27)]
    samples = [dict(record, target=1, query_tile={}) for record in records]
    samples.append(dict(samples[0], target=0))
    groups = [str(i) for i in range(27)] + ['ok']
    groups[25] = groups[0]  # different path, same file bytes
    vectors = np.tile([1., 0.], (28, 1))
    vectors[[0, 25, 26, 27]] = [0, 2]
    result = same_class_consistency(records, samples, vectors, groups)
    common, rare = result['classes']
    row = common['ranked'][0]
    assert row['instance_id'] == '0' and row['score'] == 0
    assert row['reference_groups'] == 24 and len({ref['image_group'] for ref in row['neighbors']}) == 5
    assert all(ref['instance_id'] not in {'0', '25', '26'} for ref in row['neighbors'])
    normal = next(row for row in common['ranked'] if row['instance_id'] == '1')
    assert normal['score'] == 1 and normal['reference_groups'] == 24
    assert result['review_count'] == sum(row['selected'] for row in common['ranked']) == 3
    assert rare['ranked'] == [] and rare['review_count'] == 0
