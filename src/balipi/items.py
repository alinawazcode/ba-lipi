"""Build paired Perso-Arabic and Romanized Sindhi items from Dakshina."""

from pathlib import Path
from typing import Any


def load_dakshina_pairs(tsv_path: Path) -> list[tuple[list[str], list[str]]]:
    """Load deduplicated Sindhi sentence pairs from a Dakshina TSV file."""
    raise NotImplementedError


def build_paired_items(
    pairs: list[tuple[list[str], list[str]]],
    n_items: int,
    seed: int = 42,
    exclude_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Construct paired four-choice sentence-completion items in both scripts."""
    raise NotImplementedError

