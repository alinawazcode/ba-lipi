import json

from balipi.baselines import (
    char_trigram_overlap,
    correct_arrays,
    shared_words,
    summarize,
)
from balipi.cli import main


def make_items(n=200):
    items = []
    for i in range(n):
        start = f"w{i} common a b c"
        right = f"w{i} tail"          # repeats a word from the start
        wrong = [f"x{i}{k} other tail words" for k in range(3)]
        options = [right] + wrong
        part = {"start": start, "options": options}
        items.append({"id": i, "answer": 0, "arabic": part, "roman": part})
    return items


def test_cue_baseline_solves_items_with_a_repeated_word():
    arrays = correct_arrays(make_items())
    assert arrays["shared_words"]["arabic"].mean() == 1.0


def test_no_cue_means_chance_not_a_position_bias():
    items = make_items(2000)
    for it in items:                     # remove every cue
        it["arabic"]["start"] = "zzz"
        it["roman"]["start"] = "zzz"
    arrays = correct_arrays(items)
    assert 0.20 < arrays["shared_words"]["arabic"].mean() < 0.30


def test_overlap_functions():
    assert shared_words("a b c", "c d") == 1
    assert char_trigram_overlap("abcd", "abcd") == 1.0
    assert char_trigram_overlap("abc", "xyz") == 0.0


def test_summary_and_cli(tmp_path):
    items = make_items(60)
    s = summarize(items, n_boot=200)
    assert set(s["baselines"]) >= {"shared_words", "longest_ending"}
    path = tmp_path / "items.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    assert main(["baselines", "--items", str(path), "--out", str(tmp_path / "out"),
                 "--n-boot", "200"]) == 0
    assert (tmp_path / "out" / "baselines.md").exists()
