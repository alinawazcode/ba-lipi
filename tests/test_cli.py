"""CLI smoke tests for balipi."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from balipi import __version__
from balipi.cli import main


def _balipi_executable() -> str:
    suffix = ".exe" if sys.platform == "win32" else ""
    candidate = Path(sys.executable).with_name(f"balipi{suffix}")
    if candidate.exists():
        return str(candidate)
    return "balipi"


def test_cli_version_subprocess() -> None:
    result = subprocess.run(
        [_balipi_executable(), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert __version__ in result.stdout


def test_cli_run_not_implemented_subprocess() -> None:
    result = subprocess.run(
        [_balipi_executable(), "run", "--model", "org/model"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "not implemented yet" in result.stdout


def test_cli_run_not_implemented(capsys) -> None:
    exit_code = main(["run", "--model", "org/model"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "not implemented yet" in captured.out
