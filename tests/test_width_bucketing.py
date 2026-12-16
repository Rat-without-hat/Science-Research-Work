"""Sortish grouping, coverage and epoch randomness without any image I/O."""

import random

import pytest

from ml_project.cyrillic_data import WidthBucketBatchSampler


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize(
    "count,batch_size,multiplier",
    [
        (0, 4, 2),
        (1, 4, 2),
        (3, 4, 2),
        (4, 4, 2),
        (5, 4, 2),
        (8, 4, 2),
        (9, 4, 2),
        (24, 4, 2),
        (26, 4, 2),
        (11, 1, 2),
        (11, 4, 1),
    ],
)
def test_coverage(count, batch_size, multiplier, shuffle):
    sampler = WidthBucketBatchSampler(
        [17] * count, batch_size, multiplier, shuffle=shuffle
    )
    full, remainder = divmod(count, batch_size)
    for _ in range(2):
        batches = list(sampler)
        assert len(batches) == len(sampler) == full + bool(remainder)
        assert sorted(i for batch in batches for i in batch) == list(range(count))
        sizes = [batch_size] * full + ([remainder] if remainder else [])
        assert sorted(map(len, batches)) == sorted(sizes)


@pytest.mark.parametrize("key", ["batch_size", "bucket_size_multiplier"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_bad_parameters(key, value):
    with pytest.raises(ValueError, match=key):
        WidthBucketBatchSampler([1], **{key: value})


@pytest.mark.parametrize("width", [0, -1, 0.1, "32", False])
def test_bad_width(width):
    with pytest.raises(ValueError, match="widths"):
        WidthBucketBatchSampler([width])


def test_evaluation_is_stable_across_groups_and_seeds():
    widths = [111, 9, 9, 4, 10, 4, 15]
    for seed, multiplier in [(2, 1), (12, 100)]:
        sampler = WidthBucketBatchSampler(
            widths, 3, multiplier, shuffle=False, seed=seed
        )
        assert list(sampler) == list(sampler) == [[3, 5, 1], [2, 4, 6], [0]]


def test_single_pool_varies_neighbors_and_keeps_each_batch_sorted():
    sampler = WidthBucketBatchSampler(range(1, 9), batch_size=4, seed=42)
    assert sorted(sampler) == [[0, 1, 2, 4], [3, 5, 6, 7]]
    assert sorted(sampler) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_sortish_uses_local_pools_and_shuffles_batches():
    widths = list(range(31, 0, -1))
    sampler = WidthBucketBatchSampler(widths, 3, 4, seed=12)
    indices = list(range(len(widths)))
    random.Random(12).shuffle(indices)
    expected = []
    for start in range(0, len(indices), 12):
        pool = sorted(indices[start : start + 12], key=widths.__getitem__)
        expected.extend(pool[j : j + 3] for j in range(0, len(pool), 3))
    batches = list(sampler)
    assert sorted(batches) == sorted(expected)
    assert batches != expected


@pytest.mark.parametrize("count", [17, 137])
def test_epochs_change_membership_reproducibly(count):
    widths = range(1, count + 1)
    first = WidthBucketBatchSampler(widths, 4, 6, seed=5)
    same = WidthBucketBatchSampler(widths, 4, 6, seed=5)
    other = WidthBucketBatchSampler(widths, 4, 6, seed=6)
    state = random.getstate()
    epoch1, epoch2 = list(first), list(first)
    assert random.getstate() == state
    assert (epoch1, epoch2) == (list(same), list(same))
    assert sorted(epoch1) != sorted(epoch2)
    assert sorted(epoch1) != sorted(other)
