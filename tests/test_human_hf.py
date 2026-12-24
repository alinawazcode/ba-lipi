import json

import numpy as np
import pandas as pd
import pytest

from balipi.cli import main
from balipi.hf import export
from balipi.human import pick, render_form, score, wilson


def items(n=120, translit=True):
    out = []
    for i in range(n):
        row = {"id": i * 3 + 1, "answer": i % 4}
        for script in ("arabic", "roman") + (("translit",) if translit else ()):
            row[script] = {"start": f"{script} start {i}",
                           "options": [f"{script} end {i} {k}" for k in range(4)]}
        out.append(row)
    return out


def test_pick_is_balanced_repeatable_and_hides_the_answer():
    form, key = pick(items(), n=50, seed=3)
    assert len(form) == 50 and sorted(k["no"] for k in key) == list(range(1, 51))
    assert sum(k["script"] == "arabic" for k in key) == 25
    assert len({k["id"] for k in key}) == 50
    assert all("answer" not in f and f["rtl"] == (k["script"] == "arabic")
               for f, k in zip(form, key, strict=True))
    assert (form, key) == pick(items(), n=50, seed=3)
    assert form[0]["start"].startswith(key[0]["script"])


def test_render_form_embeds_items_and_escapes_script_tags():
    form = [{"no": 1, "rtl": True, "start": "x </script> y", "options": ["a", "b", "c", "d"]}]
    html = render_form(form)
    assert "</script> y" not in html and "<\\/script> y" in html and "answers_" in html


def test_wilson_interval_contains_the_estimate():
    low, high = wilson(27, 30)
    assert low < 0.9 < high and 0.7 < low
    assert np.isnan(wilson(0, 0)[0])


def make_frames(source_items):
    rows = [{"id": i["id"], "pred_arabic_pmi": i["answer"], "pred_roman_pmi": 9}
            for i in source_items]
    return {"m": pd.DataFrame(rows)}


def test_score_counts_per_script_and_includes_models():
    source = items()
    _, key = pick(source, n=10, seed=1)
    answers = {"annotator": "AB", "answers": {str(k["no"]): k["answer"] for k in key}}
    answers["answers"]["1"] = None
    s = score(answers, key, make_frames(source))
    assert s["scripts"]["all"]["items"] == 10 and s["scripts"]["all"]["skipped"] == 1
    assert s["scripts"]["all"]["correct"] == 9
    assert s["scripts"]["arabic"]["models"]["m"] == 1.0
    assert s["scripts"]["roman"]["models"]["m"] == 0.0
    with pytest.raises(ValueError):
        score({"answers": {"1": 0}}, key)


def test_commands_round_trip(tmp_path):
    path = tmp_path / "items.json"
    path.write_text(json.dumps(items()), encoding="utf-8")
    out = tmp_path / "human"
    assert main(["human-form", "--items", str(path), "--n", "10", "--out", str(out)]) == 0
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"annotator": "AB",
                                   "answers": {str(k["no"]): k["answer"] for k in key}}),
                       encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir()
    make_frames(items())["m"].to_csv(raw / "m.csv", index=False)
    assert main(["human-score", "--answers", str(answers), "--key", str(out / "key.json"),
                 "--raw", str(raw), "--out", str(tmp_path / "res")]) == 0
    assert "100.0%" in (tmp_path / "res" / "human_reference.md").read_text(encoding="utf-8")


def test_export_hf_writes_flat_files_and_card(tmp_path):
    main_path, fresh_path = tmp_path / "m.json", tmp_path / "f.json"
    main_path.write_text(json.dumps(items(20)), encoding="utf-8")
    fresh_path.write_text(json.dumps(items(5, translit=False)), encoding="utf-8")
    sources = tmp_path / "s.json"
    sources.write_text("{}", encoding="utf-8")
    info = export(main_path, fresh_path, sources, tmp_path / "hf", repo="me/ba-lipi")
    assert info["main"] == 20 and info["main_scripts"] == ["arabic", "roman", "translit"]
    row = json.loads((tmp_path / "hf" / "main.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(row) == {"id", "answer", "arabic_start", "arabic_options", "roman_start",
                        "roman_options", "translit_start", "translit_options"}
    fresh_row = json.loads((tmp_path / "hf" / "fresh.jsonl").read_text(
        encoding="utf-8").splitlines()[0])
    assert "roman_start" not in fresh_row
    card = (tmp_path / "hf" / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---") and 'load_dataset("me/ba-lipi"' in card
    assert "## Example" in card and '"arabic_start"' in card and "__EXAMPLE__" not in card
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"id": 1, "answer": 0, "arabic": {"start": "a", "options": []}}]),
                   encoding="utf-8")
    with pytest.raises(ValueError):
        export(bad, fresh_path, sources, tmp_path / "hf2")
