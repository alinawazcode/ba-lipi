# Contributing to Ba-Lipi

Thank you for your interest in contributing to Ba-Lipi.

## Local setup

Create a virtual environment and install the package with development dependencies:

```bash
python -m venv .venv
pip install -e .[dev]
```

## Checks

Before opening a pull request, run linting and tests:

```bash
ruff check .
pytest
```

## Issues and model requests

- Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md) to report bugs or broken commands.
- New models for evaluation are requested via the [model request template](.github/ISSUE_TEMPLATE/model_request.md).

## Logo

The Ba-Lipi logo files in `assets/` (`logo-mark.svg`, `logo.svg`, `logo-dark.svg`, and `social-preview.png`) are licensed under **CC BY-SA 4.0**, the same licence used for the project's data assets.

