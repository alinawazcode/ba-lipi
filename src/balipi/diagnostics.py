"""Two checks that go beyond the headline numbers.

1. Dose-response. Items are split into equal-sized groups by how many of their
   words the transliterator got right. If the gap that remains after
   transliteration (Perso-Arabic minus transliterated) is mostly conversion
   noise, it should shrink as the conversion gets better. The remaining gap is
   measured against the same model's Perso-Arabic result on the same items, so
   it does not depend on how hard the items are.
2. Comparison with the strongest no-model baseline, per script.

Both are exploratory: the groups were fixed before looking at results, but the
baseline was picked from the results.
"""
import random
from pathlib import Path

import numpy as np

from .baselines import BASELINES, pick
from .metrics import paired_bootstrap
from .translit import needs_translit, split_punct


def read_frames(folder):
    import pandas as pd
    return {f.stem: pd.read_csv(f) for f in sorted(Path(folder).glob("*.csv"))}


def item_quality(items):
    """Share of correctly converted words per item, over the start and all four endings.

    Words with digits and words whose true form is empty are not counted.
    A text whose word counts differ between the three scripts is skipped.
    Items with no countable word get NaN.
    """
    out = []
    for item in items:
        ar, ro, tr = item["arabic"], item["roman"], item["translit"]
        texts = [(ar["start"], ro["start"], tr["start"])]
        texts += list(zip(ar["options"], ro["options"], tr["options"], strict=True))
        good = total = 0
        for a, r, t in texts:
            aw, rw, tw = a.split(), r.split(), t.split()
            if not len(aw) == len(rw) == len(tw):
                continue
            for gold_word, roman_word, pred_word in zip(aw, rw, tw, strict=True):
                gold = split_punct(gold_word)[1]
                if not needs_translit(split_punct(roman_word)[1]) or not gold:
                    continue
                total += 1
                good += split_punct(pred_word)[1] == gold
        out.append(good / total if total else float("nan"))
    return np.array(out)


def hits(frame, script, variant):
    return (frame[f"pred_{script}_{variant}"] == frame["answer"]).to_numpy(float)


def _aligned(main, translit, variant):
    names = [m for m in main if m in translit]
    if not names:
        raise ValueError("No model has both a main and a transliterated result.")
    for m in names:
        if list(main[m]["id"]) != list(translit[m]["id"]):
            raise ValueError(f"{m}: the two result files cover different items.")
    arrays = {
        "arabic": np.array([hits(main[m], "arabic", variant) for m in names]),
        "roman": np.array([hits(main[m], "roman", variant) for m in names]),
        "translit": np.array([hits(translit[m], "translit", variant) for m in names])}
    return names, arrays


def slope_ci(x, y, n_boot=10000, seed=0, chunk=500):
    """Least-squares slope of y on x, with a 95% interval from resampling items."""
    rng = np.random.default_rng(seed)
    n = len(x)

    def slope(xs, ys):
        xc = xs - xs.mean(axis=-1, keepdims=True)
        return (xc * (ys - ys.mean(axis=-1, keepdims=True))).sum(axis=-1) / (xc ** 2).sum(axis=-1)

    boots = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - start), n))
        boots.append(slope(x[idx], y[idx]))
    boots = np.concatenate(boots)
    return float(slope(x, y)), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def dose_response(items, main, translit, variant="pmi", groups=4, n_boot=10000, seed=0):
    names, arr = _aligned(main, translit, variant)
    quality = item_quality(items)
    if len(quality) != arr["arabic"].shape[1]:
        raise ValueError("The item file and the result files have different lengths.")
    keep = np.flatnonzero(~np.isnan(quality))
    order = keep[np.argsort(quality[keep], kind="stable")]      # ties are split in item order
    parts = [order[g * len(order) // groups:(g + 1) * len(order) // groups]
             for g in range(groups)]

    result = {"variant": variant, "n_items": len(keep), "groups": []}
    for g, idx in enumerate(parts):
        recovery = paired_bootstrap(arr["translit"][:, idx] - arr["roman"][:, idx], n_boot, seed)
        remaining = paired_bootstrap(arr["arabic"][:, idx] - arr["translit"][:, idx], n_boot, seed)
        result["groups"].append({
            "group": g + 1, "items": len(idx),
            "word_accuracy_min": float(quality[idx].min()),
            "word_accuracy_mean": float(quality[idx].mean()),
            "word_accuracy_max": float(quality[idx].max()),
            "accuracy_arabic": float(arr["arabic"][:, idx].mean()),
            "accuracy_roman": float(arr["roman"][:, idx].mean()),
            "accuracy_translit": float(arr["translit"][:, idx].mean()),
            "mean_recovery": recovery["mean_gap"], "mean_recovery_ci": recovery["mean_gap_ci"],
            "mean_remaining_gap": remaining["mean_gap"],
            "mean_remaining_gap_ci": remaining["mean_gap_ci"],
            "per_model_remaining_gap": {
                m: remaining["per_model"][k]["gap"] for k, m in enumerate(names)}})
    x = quality[keep]
    remaining_item = (arr["arabic"] - arr["translit"])[:, keep].mean(axis=0)
    recovery_item = (arr["translit"] - arr["roman"])[:, keep].mean(axis=0)
    for key, y in (("remaining_gap", remaining_item), ("recovery", recovery_item)):
        slope, ci = slope_ci(x, y, n_boot, seed)
        # change in accuracy points per 10 points of item word accuracy
        result[f"{key}_per_10_points"] = slope * 0.1
        result[f"{key}_per_10_points_ci"] = [ci[0] * 0.1, ci[1] * 0.1]
    return result


def dose_response_table(s):
    def ci(x):
        return f"[{x[0] * 100:+.1f}, {x[1] * 100:+.1f}]"
    header = (f"Variant: {s['variant']}, items: {s['n_items']}, "
              "means across models, items grouped by transliteration word accuracy")
    lines = [header, "",
             ("| Group | Items | Word accuracy (range) | Perso-Arabic | Roman | Transliterated "
              "| Recovery | 95% CI | Remaining gap | 95% CI |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g in s["groups"]:
        lines.append(
            f"| {g['group']} | {g['items']} | {g['word_accuracy_min']:.0%} to "
            f"{g['word_accuracy_max']:.0%} | {g['accuracy_arabic']:.1%} | "
            f"{g['accuracy_roman']:.1%} | {g['accuracy_translit']:.1%} | "
            f"{g['mean_recovery'] * 100:+.1f} | {ci(g['mean_recovery_ci'])} | "
            f"{g['mean_remaining_gap'] * 100:+.1f} | {ci(g['mean_remaining_gap_ci'])} |")
    gap_line = ("Change in remaining gap for each +10 points of item word accuracy: "
                f"{s['remaining_gap_per_10_points'] * 100:+.2f} points "
                f"{ci(s['remaining_gap_per_10_points_ci'])}")
    recovery_line = ("Change in recovery for each +10 points of item word accuracy: "
                     f"{s['recovery_per_10_points'] * 100:+.2f} points "
                     f"{ci(s['recovery_per_10_points_ci'])}")
    lines += ["", gap_line, recovery_line]
    return "\n".join(lines)


def baseline_hits(items, script, seed=0):
    """{baseline name: 0/1 array}. The tie-breaking matches the baselines command."""
    out = {}
    for name, fn in BASELINES.items():
        rng = random.Random(f"{seed}-{name}-{script}")
        out[name] = np.array([
            float(pick(fn, it[script]["start"], it[script]["options"], rng) == it["answer"])
            for it in items])
    return out


def versus_baseline(items, main, translit, variant="pmi", n_boot=10000, seed=0):
    names, arr = _aligned(main, translit, variant)
    result = {"variant": variant, "n_items": int(arr["arabic"].shape[1]), "scripts": {}}
    for script in ("arabic", "roman", "translit"):
        base = baseline_hits(items, script, seed)
        best = max(base, key=lambda k: base[k].mean())
        boot = paired_bootstrap(arr[script] - base[best][None, :], n_boot, seed)
        result["scripts"][script] = {
            "baseline": best, "baseline_accuracy": float(base[best].mean()),
            "mean_difference": boot["mean_gap"], "mean_difference_ci": boot["mean_gap_ci"],
            "models": {m: {"accuracy": float(arr[script][k].mean()),
                           "difference": boot["per_model"][k]["gap"],
                           "ci": boot["per_model"][k]["ci"]}
                       for k, m in enumerate(names)}}
    return result


def versus_baseline_table(s):
    def ci(x):
        return f"[{x[0] * 100:+.1f}, {x[1] * 100:+.1f}]"
    intro = (f"Variant: {s['variant']}, items: {s['n_items']}. "
             "Difference = model accuracy minus the strongest baseline, in points.")
    lines = [intro, ""]
    for script, block in s["scripts"].items():
        title = (f"Script: {script}. Strongest baseline: {block['baseline']} "
                 f"({block['baseline_accuracy']:.1%})")
        lines += [title, "", "| Model | Accuracy | Difference | 95% CI |",
                  "| --- | --- | --- | --- |"]
        for m, v in block["models"].items():
            lines.append(f"| {m} | {v['accuracy']:.1%} | {v['difference'] * 100:+.1f} "
                         f"| {ci(v['ci'])} |")
        mean_line = (f"Mean difference: {block['mean_difference'] * 100:+.1f} "
                     f"{ci(block['mean_difference_ci'])}")
        lines += ["", mean_line, ""]
    return "\n".join(lines).rstrip()
