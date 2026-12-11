"""Baselines that never read for meaning.

They show how much of the task can be solved from surface cues alone, such as
words repeated between the first half and the right ending. A model result
only means something when it is compared with these.
"""
import random

import numpy as np

from .items import SCRIPTS
from .metrics import paired_bootstrap


def shared_words(start, option):
    return len(set(start.split()) & set(option.split()))


def char_trigram_overlap(start, option):
    def grams(text):
        t = text.replace(" ", "")
        return {t[i:i + 3] for i in range(len(t) - 2)}
    a, b = grams(start), grams(option)
    return len(a & b) / max(1, len(a | b))


def longest(start, option):
    return len(option)


def shortest(start, option):
    return -len(option)


BASELINES = {
    "shared_words": shared_words,
    "char_trigrams": char_trigram_overlap,
    "longest_ending": longest,
    "shortest_ending": shortest,
}


def pick(score_fn, start, options, rng):
    """Best-scoring option; ties are broken at random, so no cue means chance."""
    scores = [score_fn(start, o) for o in options]
    best = max(scores)
    return rng.choice([i for i, s in enumerate(scores) if s == best])


def correct_arrays(items, seed=0):
    """{baseline: {script: array of 0/1 over items}}."""
    out = {}
    for name, fn in BASELINES.items():
        out[name] = {}
        for script in SCRIPTS:
            rng = random.Random(f"{seed}-{name}-{script}")
            out[name][script] = np.array([
                float(pick(fn, it[script]["start"], it[script]["options"], rng)
                      == it["answer"]) for it in items])
    return out


def summarize(items, n_boot=10000, seed=0):
    arrays = correct_arrays(items, seed)
    result = {"n_items": len(items), "baselines": {}}
    for name, per_script in arrays.items():
        gap = (per_script["arabic"] - per_script["roman"])[None, :]
        boot = paired_bootstrap(gap, n_boot, seed)
        result["baselines"][name] = {
            "accuracy_arabic": float(per_script["arabic"].mean()),
            "accuracy_roman": float(per_script["roman"].mean()),
            "gap": boot["mean_gap"], "ci": boot["mean_gap_ci"]}
    return result


def markdown_table(summary):
    lines = [f"Baselines that never read for meaning, items: {summary['n_items']}", "",
             "| Baseline | Perso-Arabic | Roman | Gap (points) | 95% CI |",
             "| --- | --- | --- | --- | --- |"]
    for name, b in summary["baselines"].items():
        lines.append(
            f"| {name} | {b['accuracy_arabic']:.1%} | {b['accuracy_roman']:.1%} | "
            f"{b['gap'] * 100:+.1f} | [{b['ci'][0] * 100:+.1f}, {b['ci'][1] * 100:+.1f}] |")
    return "\n".join(lines)
