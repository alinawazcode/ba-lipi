import json

import numpy as np
import pandas as pd
import pytest

from balipi.cli import main
from balipi.diagnostics import (
    dose_response,
    dose_response_table,
    item_quality,
    slope_ci,
    versus_baseline,
    versus_baseline_table,
)


def make_items(n=200):
    """Item i has its first (i mod 5) of 4 words converted correctly."""
    gold, latin = ["ب", "ج", "د", "ه"], ["b", "j", "d", "h"]
    items = []
    for i in range(n):
        k = i % 5                                    # 0 to 4 right words out of 4
        arabic = " ".join(gold)
        roman = " ".join(latin)
        translit = " ".join(gold[j] if j < k else "غ" for j in range(4))
        text = {"arabic": arabic, "roman": roman, "translit": translit}
        items.append({"id": i, "answer": 0,
                      **{s: {"start": text[s], "options": [text[s]] * 4} for s in text}})
    return items


def frame(n, rates, seed):
    rng = np.random.default_rng(seed)
    cols = {"id": range(n), "answer": [0] * n}
    for script, rate in rates.items():
        cols[f"pred_{script}_pmi"] = np.where(rng.random(n) < rate, 0, 1)
    return pd.DataFrame(cols)


def test_item_quality_counts_right_words():
    q = item_quality(make_items(5))
    assert list(q) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_item_quality_skips_digit_words_and_gives_nan_when_empty():
    item = {"id": 1, "answer": 0,
            "arabic": {"start": "1968ع", "options": ["۾"] * 4},
            "roman": {"start": "1968a", "options": ["men"] * 4},
            "translit": {"start": "1968a", "options": ["۾"] * 4}}
    assert item_quality([item])[0] == 1.0            # the digit word is not counted
    only_digits = {**item, "arabic": {"start": "1968ع", "options": ["19ع"] * 4},
                   "roman": {"start": "1968a", "options": ["19a"] * 4},
                   "translit": {"start": "1968a", "options": ["19a"] * 4}}
    assert np.isnan(item_quality([only_digits])[0])


def test_slope_ci_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    x = rng.random(500)
    slope, ci = slope_ci(x, -0.5 * x + rng.normal(0, 0.05, 500), n_boot=400)
    assert slope == pytest.approx(-0.5, abs=0.05) and ci[0] < -0.5 < ci[1]


def test_dose_response_shows_a_shrinking_gap():
    n = 1000
    items = make_items(n)
    k = np.arange(n) % 5
    quality = k / 4
    # translit is right as often as Perso-Arabic when conversion is clean
    arabic_rate, translit_rate = 0.8, 0.5 + 0.3 * quality
    rng = np.random.default_rng(1)
    main = {"m": pd.DataFrame({
        "id": range(n), "answer": 0,
        "pred_arabic_pmi": np.where(rng.random(n) < arabic_rate, 0, 1),
        "pred_roman_pmi": np.where(rng.random(n) < 0.5, 0, 1)})}
    tl = {"m": pd.DataFrame({
        "id": range(n), "answer": 0,
        "pred_translit_pmi": np.where(rng.random(n) < translit_rate, 0, 1)})}
    s = dose_response(items, main, tl, groups=5, n_boot=300)
    gaps = [g["mean_remaining_gap"] for g in s["groups"]]
    assert len(s["groups"]) == 5 and sum(g["items"] for g in s["groups"]) == n
    assert gaps[0] > gaps[-1] + 0.15
    assert s["remaining_gap_per_10_points"] < 0 < s["recovery_per_10_points"]
    assert "Remaining gap" in dose_response_table(s)


def test_mismatched_results_are_refused():
    items = make_items(20)
    a = {"m": frame(20, {"arabic": 0.8, "roman": 0.5}, 1)}
    b = {"m": frame(20, {"translit": 0.7}, 2)}
    b["m"]["id"] = b["m"]["id"] + 1
    with pytest.raises(ValueError):
        dose_response(items, a, b, n_boot=50)
    with pytest.raises(ValueError):
        versus_baseline(items, a, {}, n_boot=50)
    with pytest.raises(ValueError):
        dose_response(make_items(10), {"m": frame(20, {"arabic": 0.8, "roman": 0.5}, 1)},
                      {"m": frame(20, {"translit": 0.7}, 2)}, n_boot=50)


def test_versus_baseline_picks_the_strongest_baseline_per_script():
    items = make_items(300)
    main = {"m": frame(300, {"arabic": 0.9, "roman": 0.3}, 1)}
    tl = {"m": frame(300, {"translit": 0.6}, 2)}
    s = versus_baseline(items, main, tl, n_boot=200)
    assert set(s["scripts"]) == {"arabic", "roman", "translit"}
    block = s["scripts"]["arabic"]
    assert block["baseline"] in {"shared_words", "char_trigrams", "longest_ending",
                                 "shortest_ending"}
    m = block["models"]["m"]
    assert m["difference"] == pytest.approx(m["accuracy"] - block["baseline_accuracy"])
    assert "Strongest baseline" in versus_baseline_table(s)


def test_diagnose_command_writes_files(tmp_path):
    items = make_items(120)
    path = tmp_path / "items.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "tl").mkdir()
    frame(120, {"arabic": 0.8, "roman": 0.5}, 1).to_csv(tmp_path / "raw" / "m.csv", index=False)
    frame(120, {"translit": 0.7}, 2).to_csv(tmp_path / "tl" / "m.csv", index=False)
    code = main(["diagnose", "--items", str(path), "--raw", str(tmp_path / "raw"),
                 "--translit", str(tmp_path / "tl"), "--out", str(tmp_path / "out"),
                 "--n-boot", "100"])
    assert code == 0
    for name in ("dose_response.json", "dose_response.md", "vs_baseline.json", "vs_baseline.md"):
        assert (tmp_path / "out" / name).exists()


def test_diagnose_needs_transliterated_items(tmp_path):
    path = tmp_path / "items.json"
    path.write_text(json.dumps([{"id": 1, "answer": 0, "arabic": {}, "roman": {}}]),
                    encoding="utf-8")
    assert main(["diagnose", "--items", str(path)]) == 2
