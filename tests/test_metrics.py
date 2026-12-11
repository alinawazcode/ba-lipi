import numpy as np
import pandas as pd

from balipi.metrics import paired_bootstrap, summarize


def test_bootstrap_interval_covers_a_known_gap():
    rng = np.random.default_rng(0)
    # two models, 1000 items: gap of about +0.10
    gap = (rng.random((2, 1000)) < 0.55).astype(float) - (rng.random((2, 1000)) < 0.45)
    out = paired_bootstrap(gap, n_boot=2000, seed=1)
    lo, hi = out["mean_gap_ci"]
    assert lo < out["mean_gap"] < hi
    assert 0.0 < out["mean_gap"] < 0.2
    assert len(out["per_model"]) == 2


def test_no_difference_gives_an_interval_around_zero():
    gap = np.zeros((3, 200))
    out = paired_bootstrap(gap, n_boot=500, seed=1)
    assert out["mean_gap"] == 0.0 and out["mean_gap_ci"] == [0.0, 0.0]


def test_summarize_reads_prediction_columns():
    n = 100
    frame = pd.DataFrame({
        "id": range(n), "answer": [0] * n,
        "pred_arabic_pmi": [0] * 80 + [1] * 20,
        "pred_roman_pmi": [0] * 60 + [1] * 40,
        "tokens_arabic": [50] * n, "tokens_roman": [40] * n})
    s = summarize({"m": frame}, "pmi", n_boot=500)
    assert s["models"]["m"]["accuracy_arabic"] == 0.8
    assert abs(s["models"]["m"]["gap"] - 0.2) < 1e-9
