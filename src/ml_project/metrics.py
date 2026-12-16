"""Streaming recognition metrics for exact, unnormalized text."""

from collections.abc import Sequence
from dataclasses import dataclass


def levenshtein_distance[T](left: Sequence[T], right: Sequence[T]) -> int:
    """Count unit-cost edits in O(n*m) time and O(min(n, m)) extra space."""
    if len(left) < len(right):
        left, right = right, left
    if not right:
        return len(left)
    if left == right:
        return 0

    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (a != b),
                )
            )
        previous = current
    return previous[-1]


@dataclass(frozen=True, slots=True)
class LineScore:
    """Absolute counts for one reference and prediction."""

    char_errors: int
    word_errors: int
    reference_chars: int
    reference_words: int
    exact_match: bool


def score_line(reference: str, prediction: str) -> LineScore:
    """Compare code points verbatim and words tokenized only by str.split()."""
    words = reference.split()
    return LineScore(
        char_errors=levenshtein_distance(reference, prediction),
        word_errors=levenshtein_distance(words, prediction.split()),
        reference_chars=len(reference),
        reference_words=len(words),
        exact_match=reference == prediction,
    )


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Corpus rates and their counts. Zero denominators yield None."""

    cer: float | None
    wer: float | None
    exact_match_accuracy: float | None
    num_samples: int
    char_errors: int
    word_errors: int
    reference_chars: int
    reference_words: int
    exact_matches: int


def _ratio(count: int, total: int) -> float | None:
    return count / total if total else None


class MetricAccumulator:
    """Accumulate absolute counts without retaining text or averaging rates."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Discard all accumulated counts."""
        self._num_samples = 0
        self._char_errors = 0
        self._word_errors = 0
        self._reference_chars = 0
        self._reference_words = 0
        self._exact_matches = 0

    def add_score(self, score: LineScore) -> None:
        """Reuse one line's edit distances across multiple groups."""
        self._num_samples += 1
        self._char_errors += score.char_errors
        self._word_errors += score.word_errors
        self._reference_chars += score.reference_chars
        self._reference_words += score.reference_words
        self._exact_matches += score.exact_match

    def update(self, reference: str, prediction: str) -> None:
        """Add one text pair, including insertions against an empty reference."""
        self.add_score(score_line(reference, prediction))

    def update_batch(
        self, references: Sequence[str], predictions: Sequence[str]
    ) -> None:
        """Add aligned strings, rejecting size mismatches before any update."""
        if isinstance(references, str) or isinstance(predictions, str):
            raise TypeError("Pass sequences of strings or use update for one line")
        if len(references) != len(predictions):
            raise ValueError("Expected one prediction per reference")
        for reference, prediction in zip(references, predictions, strict=True):
            self.update(reference, prediction)

    def compute(self) -> MetricResult:
        """Return an immutable snapshot, with no upper bound on CER or WER."""
        return MetricResult(
            cer=_ratio(self._char_errors, self._reference_chars),
            wer=_ratio(self._word_errors, self._reference_words),
            exact_match_accuracy=_ratio(self._exact_matches, self._num_samples),
            num_samples=self._num_samples,
            char_errors=self._char_errors,
            word_errors=self._word_errors,
            reference_chars=self._reference_chars,
            reference_words=self._reference_words,
            exact_matches=self._exact_matches,
        )


def compute_metrics(reference: str, prediction: str) -> MetricResult:
    """Return all three recognition rates and counts for one text pair."""
    metrics = MetricAccumulator()
    metrics.update(reference, prediction)
    return metrics.compute()
