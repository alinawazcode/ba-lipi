import json

import numpy as np
import pandas as pd
import pytest

from balipi.cli import main
from balipi.extra import analyse, exact_mcnemar, holm, logistic_cluster, table


def test_exact_mcnemar_known_values():
    assert exact_mcnemar(0, 0) == 1.0
    assert exact_mcnemar(5, 5) == 1.0
    assert exact_mcnemar(0, 10) == pytest.approx(2 / 1024)
    assert exact_mcnemar(10, 0) == exact_mcnemar(0, 10)
    assert exact_mcnemar(3, 9) == pytest.approx(598 / 4096)


def test_holm_adjusts_in_input_order_and_stays_monotone():
    assert holm([0.04, 0.001, 0.2]) == pytest.approx([0.08, 0.003, 0.2])
    assert holm([0.01, 0.011]) == pytest.approx([0.02, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_logistic_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 1.2 * x)))
    y = (rng.random(n) < p).astype(float)
    X = np.column_stack([np.ones(n), x])
    beta, se = logistic_cluster(X, y, np.arange(n))
    assert beta == pytest.approx([-0.5, 1.2], abs=0.08)
    assert (se > 0).all() and (se < 0.1).all()


def test_cluster_se_is_larger_when_clusters_repeat_the_outcome():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(400), 5)
    x = np.repeat(rng.normal(size=400), 5)
    y = np.repeat((rng.random(400) < 0.5).astype(float), 5)
    X = np.column_stack([np.ones(len(y)), x])
    _, se_plain = logistic_cluster(X, y, np.arange(len(y)))
    _, se_cluster = logistic_cluster(X, y, g)
    assert se_cluster[1] > 1.5 * se_plain[1]


def make_data(n=120, seed=0):
    """Perso-Arabic is easier than Roman; the transliterated text sits in between."""
    rng = np.random.default_rng(seed)
    gold = ["ب", "ج", "د", "ه"]
    latin = ["b", "j", "d", "h"]
    items = []
    for i in range(n):
        k = i % 5
        tr = " ".join(gold[j] if j < k else "غ" for j in range(4))
        text = {"arabic": " ".join(gold), "roman": " ".join(latin), "translit": tr}
        options = [text["arabic"] + " " + "x" * w for w in range(4)]
        items.append({"id": i, "answer": i % 4,
                      "arabic": {"start": text["arabic"], "options": options},
                      "roman": {"start": text["roman"], "options": options},
                      "translit": {"start": tr, "options": options}})
    frames, tframes = {}, {}
    for name, skill in (("a", 0.8), ("b", 0.6)):
        ans = np.array([it["answer"] for it in items])

        def pred(p, ans=ans):
            ok = rng.random(len(ans)) < p
            return np.where(ok, ans, (ans + 1) % 4)

        frames[name] = pd.DataFrame({"id": range(n), "answer": ans,
                                     "pred_arabic_pmi": pred(skill),
                                     "pred_roman_pmi": pred(skill - 0.25)})
        tframes[name] = pd.DataFrame({"id": range(n), "answer": ans,
                                      "pred_translit_pmi": pred(skill - 0.1)})
    return items, frames, tframes


def test_analyse_structure_and_counts():
    items, frames, tframes = make_data()
    r = analyse(items, frames, tframes, n_boot=200)
    assert r["models"] == ["a", "b"]
    n = r["subset_hard"]["items"] + r["subset_easy"]["items"] + r["items_right_in_one_script_only"]
    assert n == len(items)
    for m in r["models"]:
        d = r["mcnemar"][m]
        assert d["only_arabic"] > d["only_roman"]
        assert 0 <= d["p"] <= d["p_holm"] <= 1
    assert r["logit_script"]["roman"]["odds_ratio"] < 1
    assert "word_accuracy" in r["logit_translit"]
    assert "Exploratory analyses" in table(r)


def test_analyse_refuses_mismatched_ids():
    items, frames, tframes = make_data(40)
    frames["a"] = frames["a"].iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="do not match"):
        analyse(items, frames, tframes, n_boot=50)


def test_cli_extra_writes_files(tmp_path):
    items, frames, tframes = make_data(60)
    (tmp_path / "raw").mkdir()
    (tmp_path / "tr").mkdir()
    for k, f in frames.items():
        f.to_csv(tmp_path / "raw" / f"{k}.csv", index=False)
        tframes[k].to_csv(tmp_path / "tr" / f"{k}.csv", index=False)
    path = tmp_path / "items.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    code = main(["extra", "--items", str(path), "--raw", str(tmp_path / "raw"),
                 "--translit", str(tmp_path / "tr"), "--out", str(tmp_path / "out"),
                 "--n-boot", "100"])
    assert code == 0
    assert (tmp_path / "out" / "extra_analysis.json").exists()
    assert "McNemar" in (tmp_path / "out" / "extra_analysis.md").read_text(encoding="utf-8")
