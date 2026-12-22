import json

import numpy as np
import pandas as pd
import pytest

from balipi.cli import main
from balipi.fresh import (
    article_texts,
    build_fresh,
    collect_sentences,
    compare_fresh,
    fresh_table,
    new_articles,
    split_sentences,
    unpaired_difference,
    usable,
)

WORDS = ["ڪتاب", "پڙهو", "شهر", "سنڌ", "ماڻهو", "ٻار", "پاڻي", "ڏينهن", "رات", "گهر",
         "ملڪ", "ٻولي", "تاريخ", "علم", "فن", "ڳوٺ", "رستو", "ٻوٽو"]


def sentence(k, length=12):
    return " ".join(WORDS[(k + j * 3) % len(WORDS)] + ("ا" * (k % 4)) for j in range(length)) + "۔"


def test_new_articles_keeps_only_first_revisions_and_follows_continue():
    pages = [
        {"query": {"allrevisions": [
            {"pageid": 1, "title": "A", "revisions": [
                {"revid": 10, "parentid": 0, "timestamp": "2026-07-02T00:00:00Z"}]},
            {"pageid": 2, "title": "B", "revisions": [
                {"revid": 11, "parentid": 5, "timestamp": "2026-07-03T00:00:00Z"}]}]},
         "continue": {"arvcontinue": "x"}},
        {"query": {"allrevisions": [
            {"pageid": 3, "title": "C", "revisions": [
                {"revid": 12, "parentid": 0, "timestamp": "2026-07-04T00:00:00Z"}]}]}}]
    calls = []

    def fake(params):
        calls.append(params)
        return pages[len(calls) - 1]
    found = new_articles("2026-07-01", get=fake, pause=0)
    assert [a["title"] for a in found] == ["A", "C"]
    assert calls[0]["arvstart"] == "2026-07-01T00:00:00Z" and calls[1]["arvcontinue"] == "x"


def test_split_and_usable():
    text = "عنوان\n" + sentence(1) + " " + sentence(2) + "[3]\nshort"
    parts = split_sentences(text)
    assert len(parts) == 4 and "[3]" not in " ".join(parts)
    assert usable(sentence(1)) and not usable("ڪتاب شهر")
    assert not usable(sentence(1) + " english")                 # Latin letters
    assert not usable(" ".join(["12"] * 12))                    # no Perso-Arabic letters


def test_collect_drops_known_templated_and_repeated_sentences():
    arts = [{"pageid": i, "title": f"T{i}", "created": "2026-08-01T00:00:00Z"}
            for i in range(1, 9)]
    texts = {i: sentence(i) + "\n" + sentence(i + 20) for i in range(1, 9)}
    texts[8] = sentence(1)                                      # a repeat of article 1
    pool = collect_sentences(arts, texts, exclude={sentence(2)}, per_article=2,
                             template_limit=99, seed=0)
    kept = [s for s, _ in pool]
    assert sentence(2) not in kept and len(kept) == len(set(kept))
    templated = [{"pageid": 100 + i, "title": "S", "created": "x"} for i in range(6)]
    stub_texts = {100 + i: "هي هڪ ننڍڙو گاءُ آهي " + " ".join(WORDS[i:i + 8]) + "۔"
                  for i in range(6)}
    assert collect_sentences(templated, stub_texts, template_limit=5) == []


def test_build_fresh_has_one_script_and_a_valid_answer():
    pool = [(sentence(k, length=10 + k % 5), {"pageid": k}) for k in range(60)]
    items = build_fresh(pool, 20, seed=1)
    assert len(items) == 20 and all("roman" not in i for i in items)
    for item in items:
        assert 0 <= item["answer"] < 4 and len(item["arabic"]["options"]) == 4


def test_unpaired_difference_finds_a_known_shift():
    rng = np.random.default_rng(0)
    main = (rng.random((2, 2000)) < 0.6).astype(float)
    fresh = (rng.random((2, 300)) < 0.5).astype(float)
    out = unpaired_difference(fresh, main, n_boot=500)
    assert out["mean_difference"] == pytest.approx(-0.1, abs=0.05)
    assert out["mean_difference_ci"][1] < 0


def frames(items, rate, seed):
    rng = np.random.default_rng(seed)
    n = len(items)
    return pd.DataFrame({"id": [i["id"] for i in items], "answer": [i["answer"] for i in items],
                         "pred_arabic_pmi": np.where(rng.random(n) < rate,
                                                     [i["answer"] for i in items], 9)})


def test_compare_and_command(tmp_path):
    pool = [(sentence(k, length=10 + k % 5), {"pageid": k}) for k in range(160)]
    main_items = build_fresh(pool[:100], 80, seed=1)
    fresh_items = build_fresh(pool[100:], 40, seed=2)
    main_f = {"m": frames(main_items, 0.7, 1)}
    fresh_f = {"m": frames(fresh_items, 0.7, 2)}
    s = compare_fresh(main_f, fresh_f, main_items, fresh_items, n_boot=200)
    assert s["n_main"] == 80 and s["n_fresh"] == 40
    assert "Margin over baseline" in fresh_table(s)
    with pytest.raises(ValueError):
        compare_fresh(main_f, {"m": fresh_f["m"].iloc[:10]}, main_items, fresh_items, n_boot=50)
    with pytest.raises(ValueError):
        compare_fresh(main_f, {}, main_items, fresh_items, n_boot=50)

    for name, items, fr in (("raw", main_items, main_f), ("raw_fresh", fresh_items, fresh_f)):
        (tmp_path / name).mkdir()
        fr["m"].to_csv(tmp_path / name / "m.csv", index=False)
    (tmp_path / "main.json").write_text(json.dumps(main_items), encoding="utf-8")
    (tmp_path / "fresh.json").write_text(json.dumps(fresh_items), encoding="utf-8")
    code = main(["fresh-compare", "--main", str(tmp_path / "raw"),
                 "--fresh", str(tmp_path / "raw_fresh"), "--items", str(tmp_path / "main.json"),
                 "--fresh-items", str(tmp_path / "fresh.json"), "--out", str(tmp_path / "out"),
                 "--n-boot", "100"])
    assert code == 0 and (tmp_path / "out" / "fresh_check.json").exists()


def test_article_texts_batches_only_for_introductions():
    calls = []

    def fake(params):
        calls.append(params)
        ids = [int(p) for p in params["pageids"].split("|")]
        return {"query": {"pages": [{"pageid": i, "extract": f"text {i}"} for i in ids]}}
    got = article_texts(list(range(45)), get=fake, pause=0)
    assert len(got) == 45 and len(calls) == 3 and all(c["exintro"] == 1 for c in calls)
    calls.clear()
    got = article_texts([1, 2, 3], get=fake, pause=0, intro=False)
    assert len(got) == 3 and len(calls) == 3 and all("exintro" not in c for c in calls)
