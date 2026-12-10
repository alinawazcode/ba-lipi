"""Generate JSON reports and summary comparison tables from evaluation runs."""

from pathlib import Path
from typing import Any


def write_json_report(report: dict[str, Any], output_path: Path) -> None:
    """Write a structured per-model evaluation report to JSON."""
    raise NotImplementedError


def format_summary_table(reports: list[dict[str, Any]]) -> str:
    """Format a markdown or plain-text comparison table across evaluated models."""
    raise NotImplementedError

