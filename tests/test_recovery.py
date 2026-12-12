import numpy as np
import pandas as pd
import pytest

from balipi.cli import main
from balipi.metrics import recovery_summary, recovery_table


def frame(n, arabic, roman=None, translit=None, seed=0):
    rng = np.random.default_rng(seed)
    cols = {"id": range(n), "answer": [0] * n}
    for name, acc in (("arabic", arabic), ("roman", roman), ("translit", translit)):
        if acc is not None:
            cols[f"pred_{name}_pmi"] = np.where(rng.random(n) < acc, 0, 1)
    return pd.DataFrame(cols)


def test_recovery_is_translit_minus_roman():
    main_frames = {"m": frame(2000, 0.8, roman=0.5, seed=1)}
    translit = {"m": frame(2000, None, translit=0.7, seed=2)}
    s = recovery_summary(main_frames, translit, "pmi", n_boot=300)
    m = s["models"]["m"]
    assert m["recovery"] == pytest.approx(m["accuracy_translit"] - m["accuracy_roman"])
    assert m["remaining_gap"] == pytest.approx(m["accuracy_arabic"] - m["accuracy_translit"])
    assert 0.1 < m["recovery"] < 0.3
    assert "Mean recovery" in recovery_table(s)


def test_mismatched_items_are_refused():
    a = {"m": frame(50, 0.8, roman=0.5)}
    b = {"m": frame(50, None, translit=0.7)}
    b["m"]["id"] = b["m"]["id"] + 1
    with pytest.raises(ValueError):
        recovery_summary(a, b, "pmi", n_boot=50)
    with pytest.raises(ValueError):
        recovery_summary(a, {}, "pmi", n_boot=50)


def test_run_refuses_unknown_scripts_and_missing_text(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("models:\n  - {name: A, hf_id: x/y}\n", encoding="utf-8")
    items = tmp_path / "items.json"
    items.write_text('[{"id": 1, "answer": 0, "arabic": {}, "roman": {}}]', encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["run", "--model", "A", "--config", str(cfg), "--items", str(items),
              "--scripts", "klingon"])
    with pytest.raises(SystemExit) as err:
        main(["run", "--model", "A", "--config", str(cfg), "--items", str(items),
              "--scripts", "translit"])
    assert "translit-items" in str(err.value)
