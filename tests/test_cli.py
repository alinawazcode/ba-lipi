import subprocess
import sys

import pytest

from balipi.cli import build_parser, main


def test_cli_version_subprocess():
    out = subprocess.run([sys.executable, "-m", "balipi.cli", "--version"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.startswith("balipi ")


def test_no_command_prints_help_and_exits_2():
    assert main([]) == 2


def test_run_requires_a_model():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run"])


def test_unknown_or_todo_model_is_refused(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("models:\n  - {name: A, hf_id: TODO}\n", encoding="utf-8")
    for name in ("A", "missing"):
        with pytest.raises(SystemExit):
            main(["run", "--model", name, "--config", str(cfg)])
