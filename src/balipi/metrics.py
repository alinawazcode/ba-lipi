"""Accuracy and paired bootstrap intervals."""
import numpy as np

from .items import SCRIPTS
from .scoring import VARIANTS


def correct_matrix(frames, variant):
    """frames: {model: DataFrame}. Returns {script: array (models, items)} of 0/1."""
    names = list(frames)
    out = {}
    for script in SCRIPTS:
        out[script] = np.array([
            (frames[m][f"pred_{script}_{variant}"] == frames[m]["answer"]).to_numpy()
            for m in names], dtype=float)
    return names, out


def paired_bootstrap(gap, n_boot=10000, seed=0, chunk=500):
    """gap: array (models, items) of per-item accuracy differences.

    Resamples items, the same ones for every model. Returns the mean across
    models and each model's own mean, with 95% percentile intervals.
    """
    rng = np.random.default_rng(seed)
    models, n = gap.shape
    boot = np.empty((n_boot, models))
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        boot[start:start + size] = gap[:, idx].mean(axis=2).T
    pooled = boot.mean(axis=1)

    def interval(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {
        "mean_gap": float(gap.mean()),
        "mean_gap_ci": interval(pooled),
        "per_model": [{"gap": float(gap[k].mean()), "ci": interval(boot[:, k])}
                      for k in range(models)],
    }


def summarize(frames, variant="pmi", n_boot=10000, seed=0):
    names, correct = correct_matrix(frames, variant)
    gap = correct["arabic"] - correct["roman"]
    result = paired_bootstrap(gap, n_boot, seed)
    result["variant"] = variant
    result["n_items"] = int(gap.shape[1])
    result["models"] = {}
    for k, name in enumerate(names):
        frame = frames[name]
        result["models"][name] = {
            "accuracy_arabic": float(correct["arabic"][k].mean()),
            "accuracy_roman": float(correct["roman"][k].mean()),
            "tokens_arabic": float(frame["tokens_arabic"].mean()),
            "tokens_roman": float(frame["tokens_roman"].mean()),
            **result["per_model"][k],
        }
    del result["per_model"]
    return result


def summarize_all(frames, n_boot=10000, seed=0):
    return {v: summarize(frames, v, n_boot, seed) for v in VARIANTS}


def markdown_table(summary):
    lines = [f"Variant: {summary['variant']}, items: {summary['n_items']}", "",
             "| Model | Perso-Arabic | Roman | Gap (points) | 95% CI | Tokens (PA / Roman) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, m in summary["models"].items():
        lines.append(
            f"| {name} | {m['accuracy_arabic']:.1%} | {m['accuracy_roman']:.1%} | "
            f"{m['gap'] * 100:+.1f} | [{m['ci'][0] * 100:+.1f}, {m['ci'][1] * 100:+.1f}] | "
            f"{m['tokens_arabic']:.1f} / {m['tokens_roman']:.1f} |")
    lo, hi = summary["mean_gap_ci"]
    mean = summary["mean_gap"] * 100
    summary_line = (f"Mean gap across models: {mean:+.1f} points "
                    f"(95% CI [{lo * 100:+.1f}, {hi * 100:+.1f}])")
    lines += ["", summary_line]
    return "\n".join(lines)


def recovery_summary(main, translit, variant="pmi", n_boot=10000, seed=0):
    """Compare Perso-Arabic, Roman and transliterated-Roman accuracy.

    main: {model: frame with pred_arabic_* and pred_roman_*}.
    translit: {model: frame with pred_translit_*}, run on the same items.
    recovery = transliterated minus Roman; remaining gap = Perso-Arabic minus
    transliterated. Resamples items, the same ones for every model.
    """
    names = [m for m in main if m in translit]
    if not names:
        raise ValueError("No model has both a main and a transliterated result.")
    for m in names:
        if list(main[m]["id"]) != list(translit[m]["id"]):
            raise ValueError(f"{m}: the two result files cover different items.")

    def hits(frame, script):
        return (frame[f"pred_{script}_{variant}"] == frame["answer"]).to_numpy(float)

    a = np.array([hits(main[m], "arabic") for m in names])
    r = np.array([hits(main[m], "roman") for m in names])
    t = np.array([hits(translit[m], "translit") for m in names])
    recovery = paired_bootstrap(t - r, n_boot, seed)
    remaining = paired_bootstrap(a - t, n_boot, seed)
    result = {"variant": variant, "n_items": int(a.shape[1]),
              "mean_recovery": recovery["mean_gap"],
              "mean_recovery_ci": recovery["mean_gap_ci"],
              "mean_remaining_gap": remaining["mean_gap"],
              "mean_remaining_gap_ci": remaining["mean_gap_ci"], "models": {}}
    for k, m in enumerate(names):
        gap = float(a[k].mean() - r[k].mean())
        result["models"][m] = {
            "accuracy_arabic": float(a[k].mean()),
            "accuracy_roman": float(r[k].mean()),
            "accuracy_translit": float(t[k].mean()),
            "recovery": recovery["per_model"][k]["gap"],
            "recovery_ci": recovery["per_model"][k]["ci"],
            "remaining_gap": remaining["per_model"][k]["gap"],
            "remaining_gap_ci": remaining["per_model"][k]["ci"],
            "share_of_gap_recovered": (recovery["per_model"][k]["gap"] / gap
                                       if gap > 0.02 else None)}
    return result


def recovery_table(summary):
    def ci(x):
        return f"[{x[0] * 100:+.1f}, {x[1] * 100:+.1f}]"
    lines = [f"Variant: {summary['variant']}, items: {summary['n_items']}", "",
             ("| Model | Perso-Arabic | Roman | Transliterated | Recovery (points) | 95% CI "
              "| Remaining gap (points) | 95% CI |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in summary["models"].items():
        lines.append(
            f"| {name} | {m['accuracy_arabic']:.1%} | {m['accuracy_roman']:.1%} | "
            f"{m['accuracy_translit']:.1%} | {m['recovery'] * 100:+.1f} | "
            f"{ci(m['recovery_ci'])} | {m['remaining_gap'] * 100:+.1f} | "
            f"{ci(m['remaining_gap_ci'])} |")
    mean = summary["mean_recovery"] * 100
    total = f"Mean recovery across models: {mean:+.1f} points {ci(summary['mean_recovery_ci'])}"
    lines += ["", total]
    return "\n".join(lines)
