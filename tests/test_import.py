"""Import and version tests for the balipi package."""

import balipi


def test_import_and_version() -> None:
    assert balipi.__version__ == "0.0.1"

