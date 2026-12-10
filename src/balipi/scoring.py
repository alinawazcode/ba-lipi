"""Ending log-likelihood scoring for paired sentence-completion items."""

from typing import Any


def ending_log_likelihood(
    model: Any,
    context_ids: list[int],
    target_ids: list[int],
) -> float:
    """Compute the sum of token log-likelihoods for target_ids given context_ids."""
    raise NotImplementedError


def score_item(
    model: Any,
    tokenizer: Any,
    start: str,
    options: list[str],
) -> list[float]:
    """Score each candidate ending by conditioned minus unprompted log-likelihood."""
    raise NotImplementedError

