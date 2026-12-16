"""Edit operations, exact text semantics and corpus weighting."""

import pytest

from ml_project.metrics import (
    MetricAccumulator,
    MetricResult,
    compute_metrics,
    levenshtein_distance,
)


@pytest.mark.parametrize(
    "left, right, distance",
    [
        ("", "", 0),
        ("", "кот", 3),
        ("кот", "кот", 0),
        ("кот", "крот", 1),
        ("кот", "кротик", 3),
        ("кот", "кит", 1),
        ("кот", "дом", 2),
        ("кот", "пёс", 3),
        ("касса", "каса", 1),
        ("kitten", "sitting", 3),
        ("аб", "ба", 2),
        ([], ["кот"], 1),
        (["мой", "кот"], ["мой", "рыжий", "кит"], 2),
        (["кот", "кот"], ["кот"], 1),
    ],
)
def test_distance_in_both_directions(left, right, distance):
    assert levenshtein_distance(left, right) == distance
    assert levenshtein_distance(right, left) == distance


@pytest.mark.parametrize(
    "reference, prediction, cer, wer, exact",
    [
        ("кот", "кот", 0, 0, 1),
        ("кот", "кит", 1 / 3, 1, 0),
        ("кот", "ко", 1 / 3, 1, 0),
        ("кот", "коты", 1 / 3, 1, 0),
        ("кот", "", 1, 1, 0),
        ("мой кот", "мой кит", 1 / 7, 1 / 2, 0),
        ("кот", "кот1234", 4 / 3, 1, 0),
        ("кот", "пёс", 1, 1, 0),
        ("кот", "Кот", 1 / 3, 1, 0),
        ("Ё", "Е", 1, 1, 0),
        ("кот!", "кот", 1 / 4, 1, 0),
        ("касса", "каса", 1 / 5, 1, 0),
        ("а  б", "а б", 1 / 4, 0, 0),
        (" а\tб ", "а б", 3 / 5, 0, 0),
        ("а", "а б в", 4, 2, 0),
        ("", "", None, None, 1),
        ("", "а", None, None, 0),
        ("  ", "", 1, None, 0),
    ],
)
def test_text_metrics(reference, prediction, cer, wer, exact):
    result = compute_metrics(reference, prediction)
    assert (result.cer, result.wer, result.exact_match_accuracy) == (cer, wer, exact)
    assert result.num_samples == 1 and result.exact_matches == exact


def test_empty_stream_and_reset():
    stats = MetricAccumulator()
    empty = MetricResult(None, None, None, 0, 0, 0, 0, 0, 0)
    stats.update_batch([], [])
    assert stats.compute() == empty
    stats.update("", "а б")
    snapshot = stats.compute()
    assert snapshot == MetricResult(None, None, 0, 1, 3, 2, 0, 0, 0)
    stats.update("я", "я")
    assert stats.compute() == MetricResult(3, 2, 0.5, 2, 3, 2, 1, 1, 1)
    stats.reset()
    assert stats.compute() == empty
    assert snapshot.num_samples == 1


def test_corpus_rates_are_not_line_means():
    stats = MetricAccumulator()
    stats.update("а", "")
    stats.update("два слова", "два слова")
    result = stats.compute()
    assert result.cer == 1 / 10 and result.wer == 1 / 3
    line_mean = (
        compute_metrics("а", "").cer + compute_metrics("два слова", "два слова").cer
    ) / 2
    assert line_mean == 0.5 and result.cer != line_mean


@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("reverse", [True, False])
def test_order_and_batch_size(batch_size, reverse):
    references = ["кот", "мой кот", "", "а", "а  б"]
    predictions = ["кит", "мой кот", "я", "", "а б"]
    if reverse:
        references.reverse()
        predictions.reverse()
    stats = MetricAccumulator()
    for start in range(0, len(references), batch_size):
        batch = slice(start, start + batch_size)
        stats.update_batch(references[batch], predictions[batch])
    assert stats.compute() == MetricResult(4 / 15, 3 / 6, 1 / 5, 5, 4, 3, 15, 6, 1)


def test_wrong_batch_size_does_not_change_counts():
    stats = MetricAccumulator()
    stats.update("а", "б")
    before = stats.compute()
    with pytest.raises(ValueError):
        stats.update_batch(["а", "б"], ["а"])
    with pytest.raises(TypeError):
        stats.update_batch("кот", "кот")
    assert stats.compute() == before
