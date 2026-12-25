"""Exploratory analyses added after the main results.

1. Gap on items that the character-trigram baseline answers correctly or wrongly.
2. Exact McNemar tests per model (Perso-Arabic against Roman), Holm-adjusted.
3. Logistic regressions with model fixed effects and standard errors clustered by item.

None of these was part of the fixed design. The paper says so.
"""
from math import comb

import numpy as np

from .diagnostics import baseline_hits, hits, item_quality
from .metrics import paired_bootstrap


def exact_mcnemar(only_a, only_b):
    """Two-sided exact p-value for discordant counts, under p = 0.5."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, pvalues[idx] * (m - rank)))
        adjusted[idx] = running
    return [float(x) for x in adjusted]


def logistic_cluster(X, y, groups, n_iter=50, tol=1e-10):
    """Logistic regression by IRLS with cluster-robust standard errors.

    The covariance uses the usual small-sample factor G/(G-1) * (N-1)/(N-K).
    Returns (coefficients, standard errors). X must include a constant column.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-X @ beta))
        w = np.clip(p * (1 - p), 1e-10, None)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    w = np.clip(p * (1 - p), 1e-10, None)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    scores = X * (y - p)[:, None]
    ids = np.unique(groups)
    index = {g: i for i, g in enumerate(ids)}
    cluster_sums = np.zeros((len(ids), k))
    for row, g in zip(scores, groups, strict=True):
        cluster_sums[index[g]] += row
    meat = cluster_sums.T @ cluster_sums
    g_count = len(ids)
    factor = g_count / (g_count - 1) * (n - 1) / (n - k)
    cov = factor * bread @ meat @ bread
    return beta, np.sqrt(np.diag(cov))


def _words(text):
    return len(text.split())


def _design(columns, models, model_index):
    cols = [np.ones(len(model_index))]
    names = ["const"]
    for j, m in enumerate(models[1:], start=1):
        cols.append((model_index == j).astype(float))
        names.append(f"model_{m}")
    for name, values in columns.items():
        cols.append(np.asarray(values, float))
        names.append(name)
    return np.column_stack(cols), names


def _coef_table(names, beta, se, keep):
    out = {}
    for name in keep:
        i = names.index(name)
        z = beta[i] / se[i]
        from math import erfc, exp, sqrt
        out[name] = {"coef": float(beta[i]), "se": float(se[i]),
                     "odds_ratio": float(exp(beta[i])),
                     "odds_ratio_ci": [float(exp(beta[i] - 1.96 * se[i])),
                                       float(exp(beta[i] + 1.96 * se[i]))],
                     "p": float(erfc(abs(z) / sqrt(2)))}
    return out


def analyse(items, main, translit, variant="pmi", n_boot=10000, seed=0):
    """main and translit: {model: DataFrame}, as read by diagnostics.read_frames."""
    models = [m for m in main if m in translit]
    for m in models:
        ids = [it["id"] for it in items]
        if list(main[m]["id"]) != ids or list(translit[m]["id"]) != ids:
            raise ValueError(f"{m}: result files do not match the item file.")
    pa = np.array([hits(main[m], "arabic", variant) for m in models])
    ro = np.array([hits(main[m], "roman", variant) for m in models])
    tr = np.array([hits(translit[m], "translit", variant) for m in models])
    n = len(items)
    base = {s: baseline_hits(items, s, seed)["char_trigrams"]
            for s in ("arabic", "roman", "translit")}
    result = {"variant": variant, "n_items": n, "models": models}

    hard = (base["arabic"] == 0) & (base["roman"] == 0)
    easy = (base["arabic"] == 1) & (base["roman"] == 1)
    for label, mask in (("hard", hard), ("easy", easy)):
        boot = paired_bootstrap((pa - ro)[:, mask], n_boot, seed)
        result[f"subset_{label}"] = {
            "items": int(mask.sum()), "mean_gap": boot["mean_gap"],
            "mean_gap_ci": boot["mean_gap_ci"],
            "accuracy_arabic": float(pa[:, mask].mean()),
            "accuracy_roman": float(ro[:, mask].mean()),
            "models": {m: {"gap": boot["per_model"][k]["gap"],
                           "ci": boot["per_model"][k]["ci"],
                           "accuracy_arabic": float(pa[k, mask].mean()),
                           "accuracy_roman": float(ro[k, mask].mean())}
                       for k, m in enumerate(models)}}
    result["items_right_in_one_script_only"] = int(n - hard.sum() - easy.sum())

    only_pa = [int(((pa[k] == 1) & (ro[k] == 0)).sum()) for k in range(len(models))]
    only_ro = [int(((pa[k] == 0) & (ro[k] == 1)).sum()) for k in range(len(models))]
    p = [exact_mcnemar(a, b) for a, b in zip(only_pa, only_ro, strict=True)]
    result["mcnemar"] = {m: {"only_arabic": only_pa[k], "only_roman": only_ro[k],
                             "p": p[k], "p_holm": holm(p)[k]}
                         for k, m in enumerate(models)}

    gaps = (pa - ro).mean(axis=1)
    result["leave_one_out_mean_gap"] = {
        m: float(np.delete(gaps, k).mean()) for k, m in enumerate(models)}
    result["median_gap"] = float(np.median(gaps))

    length = np.array([_words(it["arabic"]["start"])
                       + _words(it["arabic"]["options"][it["answer"]]) for it in items], float)
    centred = (length - length.mean()) / 10
    k_models = len(models)
    rows = np.repeat(np.arange(k_models), 2 * n)
    item_id = np.tile(np.concatenate([np.arange(n), np.arange(n)]), k_models)
    roman = np.tile(np.concatenate([np.zeros(n), np.ones(n)]), k_models)
    y = np.concatenate([np.concatenate([pa[k], ro[k]]) for k in range(k_models)])
    b = np.tile(np.concatenate([base["arabic"], base["roman"]]), k_models)
    cols = {"roman": roman, "length": np.tile(np.concatenate([centred, centred]), k_models),
            "baseline_right": b, "roman_x_baseline": roman * b}
    X, names = _design(cols, models, rows)
    beta, se = logistic_cluster(X, y, item_id)
    table = _coef_table(names, beta, se, ["roman", "length", "baseline_right",
                                          "roman_x_baseline"])
    X0, X1 = X.copy(), X.copy()
    X0[:, names.index("roman")] = 0
    X0[:, names.index("roman_x_baseline")] = 0
    X1[:, names.index("roman")] = 1
    X1[:, names.index("roman_x_baseline")] = b
    def prob(M):
        return 1 / (1 + np.exp(-M @ beta))

    table["average_gap"] = float((prob(X0) - prob(X1)).mean())
    table["roman_odds_ratio_when_baseline_right"] = float(
        np.exp(beta[names.index("roman")] + beta[names.index("roman_x_baseline")]))
    result["logit_script"] = table

    quality = item_quality(items)
    ok = np.where(~np.isnan(quality))[0]
    rows2 = np.repeat(np.arange(k_models), len(ok))
    item2 = np.tile(ok, k_models)
    y2 = np.concatenate([tr[k, ok] for k in range(k_models)])
    word_acc = np.tile((quality[ok] - np.nanmean(quality[ok])) * 10, k_models)
    cols2 = {"word_accuracy": word_acc, "length": np.tile(centred[ok], k_models),
             "baseline_right": np.tile(base["translit"][ok], k_models),
             "arabic_right": np.concatenate([pa[k, ok] for k in range(k_models)])}
    X2, names2 = _design(cols2, models, rows2)
    beta2, se2 = logistic_cluster(X2, y2, item2)
    result["logit_translit"] = _coef_table(
        names2, beta2, se2, ["word_accuracy", "length", "baseline_right", "arabic_right"])
    keep = [i for i, nm in enumerate(names2) if nm != "arabic_right"]
    beta3, se3 = logistic_cluster(X2[:, keep], y2, item2)
    result["logit_translit_without_arabic_control"] = _coef_table(
        [names2[i] for i in keep], beta3, se3, ["word_accuracy", "length", "baseline_right"])
    return result


def table(result):
    def pts(x, signed=False):
        return f"{x * 100:+.1f}" if signed else f"{x * 100:.1f}"

    def ci(c):
        return f"[{pts(c[0], True)}, {pts(c[1], True)}]"

    head = (f"Exploratory analyses ({result['variant']}, {result['n_items']} items, "
            f"{len(result['models'])} models)")
    lines = [head, "",
             "| Items | Count | Perso-Arabic | Roman | Mean gap [95% CI] |",
             "|---|---|---|---|---|"]
    for label, name in (("hard", "trigram baseline wrong in both scripts"),
                        ("easy", "trigram baseline right in both scripts")):
        s = result[f"subset_{label}"]
        lines.append(f"| {name} | {s['items']} | {pts(s['accuracy_arabic'])}% | "
                     f"{pts(s['accuracy_roman'])}% | {pts(s['mean_gap'], True)} "
                     f"{ci(s['mean_gap_ci'])} |")
    lines += ["", f"Right in one script only: {result['items_right_in_one_script_only']} items.",
              "", "Exact McNemar tests, Perso-Arabic against Roman (Holm over models)", "",
              "| Model | Only Perso-Arabic right | Only Roman right | p | Holm p |",
              "|---|---|---|---|---|"]
    for m, d in result["mcnemar"].items():
        lines.append(f"| {m} | {d['only_arabic']} | {d['only_roman']} | "
                     f"{d['p']:.2g} | {d['p_holm']:.2g} |")
    loo = ", ".join(f"without {m} {pts(v, True)}"
                    for m, v in result["leave_one_out_mean_gap"].items())
    summary = (f"Mean gap, leaving one model out: {loo}. "
               f"Median gap {pts(result['median_gap'], True)}.")
    lines += ["", summary, ""]
    s = result["logit_script"]
    r = s["roman"]
    heading = ("Logistic regression, correctness on the Perso-Arabic and Roman text "
               "(model fixed effects, standard errors clustered by item)")
    ratio = (f"- Roman against Perso-Arabic: odds ratio {r['odds_ratio']:.2f} "
             f"({r['odds_ratio_ci'][0]:.2f} to {r['odds_ratio_ci'][1]:.2f}); "
             f"{s['roman_odds_ratio_when_baseline_right']:.2f} on items the baseline gets right.")
    lines += [heading, "", ratio,
              f"- Average gap implied: {pts(s['average_gap'], True)} points.", ""]
    for key, title in (("logit_translit", "controlling for correctness on the Perso-Arabic text"),
                       ("logit_translit_without_arabic_control", "without that control")):
        w = result[key]["word_accuracy"]
        lines.append(f"- Transliterated text, per 10 points of item word accuracy, {title}: "
                     f"odds ratio {w['odds_ratio']:.2f} ({w['odds_ratio_ci'][0]:.2f} to "
                     f"{w['odds_ratio_ci'][1]:.2f}).")
    return "\n".join(lines)
