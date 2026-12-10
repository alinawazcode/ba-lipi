"""Evaluation metrics: accuracy and paired bootstrap confidence intervals."""

from collections.abc import Sequence


def compute_accuracy(predictions: Sequence[int], answers: Sequence[int]) -> float:
    """Compute classification accuracy from predicted and reference option indices."""
    raise NotImplementedError


def paired_bootstrap_ci(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Estimate the mean accuracy gap and paired bootstrap confidence interval."""
    raise NotImplementedError

