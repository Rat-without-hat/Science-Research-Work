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
    for epoch in range(2):
        sampler.set_epoch(epoch)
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
        expected = [[3, 5, 1], [2, 4, 6], [0]]
        assert list(sampler) == expected
        sampler.set_epoch(73)
        assert list(sampler) == expected


@pytest.mark.parametrize("epoch", [-1, 1.0, False, "3", None])
def test_invalid_epoch_preserves_previous_selection(epoch):
    sampler = WidthBucketBatchSampler(range(1, 40), 4, 2)
    sampler.set_epoch(3)
    before = list(sampler)
    with pytest.raises(ValueError, match="epoch"):
        sampler.set_epoch(epoch)
    assert sampler.epoch == 3 and list(sampler) == before


def test_random_access_and_independent_iterators():
    sampler = WidthBucketBatchSampler(range(1, 40), 4, 2)
    initial = list(sampler)
    assert sampler.epoch == 0
    sampler.set_epoch(127)
    expected = list(sampler)
    cursor = iter(sampler)
    assert next(cursor) == expected[0]
    assert list(sampler) == expected != initial
    assert sampler.epoch == 127
    sampler.set_epoch(0)
    assert list(cursor) == expected[1:]
    assert list(sampler) == initial
    sampler.set_epoch(127)
    assert list(sampler) == expected


def test_single_pool_varies_membership_beyond_two_alternating_layouts():
    sampler = WidthBucketBatchSampler(range(1, 9), batch_size=4, seed=42)
    layouts = set()
    for epoch in range(32):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert all(batch == sorted(batch) for batch in batches)
        layouts.add(tuple(sorted(map(tuple, batches))))
    assert len(layouts) > 2


@pytest.mark.parametrize("narrow,wide", [(8, 8), (6, 8), (8, 6), (4, 2)])
def test_single_pool_keeps_distant_widths_separate(narrow, wide):
    widths = list(range(100, 100 + narrow)) + list(range(10000, 10000 + wide))
    sampler = WidthBucketBatchSampler(widths, 4)
    layouts = set()
    for epoch in range(20):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert sorted(i for batch in batches for i in batch) == list(range(len(widths)))
        for batch in batches:
            assert batch == sorted(batch)
            assert widths[batch[-1]] - widths[batch[0]] < 10
        layouts.add(tuple(sorted(map(tuple, batches))))
    if narrow >= 8 or wide >= 8:
        assert len(layouts) > 2


def test_incompatible_gaps_protect_the_larger_jump():
    sampler = WidthBucketBatchSampler([8, 8, 18, 18, 10000, 10000], 4)
    for epoch in range(8):
        sampler.set_epoch(epoch)
        assert sorted(sorted(batch) for batch in sampler) == [[0, 1, 2, 3], [4, 5]]


def test_short_batch_uses_different_contiguous_slots_in_last_pool():
    widths = list(range(100, 127))
    sampler = WidthBucketBatchSampler(widths, 4, 4, seed=19)
    starts = set()
    for epoch in range(32):
        sampler.set_epoch(epoch)
        indices = list(range(len(widths)))
        random.Random(19 + epoch).shuffle(indices)
        pool = sorted(indices[16:])
        batches = list(sampler)
        assert list(sampler) == batches
        (short,) = [batch for batch in batches if len(batch) < 4]
        start = pool.index(short[0])
        assert short == pool[start : start + 3]
        starts.add(start)
        assert sorted(i for batch in batches for i in batch) == list(range(27))
    assert starts == {0, 4, 8}


def test_sortish_uses_local_pools_and_shuffles_batches():
    widths = list(range(31, 0, -1))
    sampler = WidthBucketBatchSampler(widths, 3, 4, seed=12)
    indices = list(range(len(widths)))
    random.Random(12).shuffle(indices)
    batches = list(sampler)
    expected = []
    for start in range(0, len(indices), 12):
        pool = sorted(indices[start : start + 12], key=widths.__getitem__)
        local = [batch for batch in batches if batch[0] in pool]
        local.sort(key=lambda batch: widths[batch[0]])
        assert [i for batch in local for i in batch] == pool
        expected.extend(local)
    assert batches != expected


@pytest.mark.parametrize("count", [17, 137])
def test_epochs_change_membership_reproducibly(count):
    widths = range(1, count + 1)
    first = WidthBucketBatchSampler(widths, 4, 6, seed=5)
    same = WidthBucketBatchSampler(widths, 4, 6, seed=5)
    other = WidthBucketBatchSampler(widths, 4, 6, seed=6)
    state = random.getstate()
    epoch1 = list(first)
    assert epoch1 == list(same)
    first.set_epoch(1)
    same.set_epoch(1)
    epoch2 = list(first)
    assert epoch2 == list(same)
    assert random.getstate() == state
    assert sorted(epoch1) != sorted(epoch2)
    assert sorted(epoch1) != sorted(other)
