"""A memorization check: sentences from Sindhi Wikipedia articles created after the models.

The main items come from Wikipedia text that was online long before the models
were trained. If a model had memorized that text, its Perso-Arabic accuracy
would be inflated. Here the same kind of items are built from articles whose
first revision is dated after the release of every model tested, and the models
are scored in Perso-Arabic only. Roman text is not needed for this check.

Wikipedia text is CC BY-SA 4.0; the pages used are listed in a sources file.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from .diagnostics import baseline_hits
from .items import build_items

API = "https://sd.wikipedia.org/w/api.php"
USER_AGENT = "balipi/0.1 (https://github.com/alinawazcode/ba-lipi; research use)"
SENTENCE_END = re.compile(r"(?<=[\u06d4.!?\u061f])\s+")
LATIN = re.compile(r"[A-Za-z]")
ARABIC_LETTER = re.compile(r"[\u0600-\u06ff\u0750-\u077f]")


def api_get(params, retries=4):
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def new_articles(since, get=api_get, pause=0.2, max_pages=None):
    """Articles whose first revision is dated on or after `since` (YYYY-MM-DD).

    Returns [{"pageid", "title", "created"}]. Redirects have no text and drop
    out later.
    """
    params = {"action": "query", "list": "allrevisions", "arvdir": "newer",
              "arvstart": f"{since}T00:00:00Z", "arvnamespace": 0,
              "arvprop": "ids|timestamp", "arvlimit": 500}
    found = {}
    while True:
        data = get(params)
        for page in data.get("query", {}).get("allrevisions", []):
            for rev in page["revisions"]:
                if rev.get("parentid") == 0:
                    found[page["pageid"]] = {"pageid": page["pageid"], "title": page["title"],
                                             "created": rev["timestamp"]}
        if "continue" not in data or (max_pages and len(found) >= max_pages):
            break
        params = {**params, **data["continue"]}
        time.sleep(pause)
    return sorted(found.values(), key=lambda p: p["pageid"])


def article_texts(pageids, get=api_get, pause=0.2, intro=True, progress=0):
    """{pageid: plain text} using the TextExtracts service.

    The service returns several pages per request only for the introduction, so
    intro=True asks for 20 pages at a time. Full text (intro=False) takes one
    request per page.
    """
    size = 20 if intro else 1
    texts = {}
    for n, i in enumerate(range(0, len(pageids), size), 1):
        chunk = pageids[i:i + size]
        params = {"action": "query", "prop": "extracts", "explaintext": 1,
                  "exsectionformat": "plain", "exlimit": "max",
                  "pageids": "|".join(str(p) for p in chunk)}
        if intro:
            params["exintro"] = 1
        data = get(params)
        for page in data.get("query", {}).get("pages", []):
            if page.get("extract"):
                texts[page["pageid"]] = page["extract"]
        if progress and n % progress == 0:
            print(f"  {i + len(chunk)}/{len(pageids)} articles read")
        time.sleep(pause)
    return texts


def split_sentences(text):
    sentences = []
    for line in text.splitlines():
        line = re.sub(r"\[\d+\]", "", line).strip()
        for piece in SENTENCE_END.split(line):
            piece = " ".join(piece.split())
            if piece:
                sentences.append(piece)
    return sentences


def usable(sentence, min_words=10, max_words=30):
    """Right length, Perso-Arabic script, no Latin letters."""
    words = sentence.split()
    return (min_words <= len(words) <= max_words and not LATIN.search(sentence)
            and len(ARABIC_LETTER.findall(sentence)) >= 0.7 * len(sentence.replace(" ", "")))


def collect_sentences(articles, texts, exclude=(), per_article=3, min_words=10,
                      max_words=30, template_limit=5, seed=0):
    """Candidate sentences with their source article.

    Drops sentences found in `exclude` (for example the Dakshina text), repeated
    sentences, and sentences that open with a phrase used by `template_limit`
    or more candidates, which are the mark of machine-made stub articles.
    """
    import random
    rng = random.Random(seed)
    skip = set(exclude)
    pool, seen = [], set()
    for article in articles:
        sentences = [s for s in split_sentences(texts.get(article["pageid"], ""))
                     if usable(s, min_words, max_words) and s not in skip and s not in seen]
        rng.shuffle(sentences)
        for s in sentences[:per_article]:
            seen.add(s)
            pool.append((s, article))
    openings = Counter(" ".join(s.split()[:3]) for s, _ in pool)
    return [(s, a) for s, a in pool if openings[" ".join(s.split()[:3])] < template_limit]


def build_fresh(pool, n, seed=42):
    """Items in the same form as the main ones, with the Perso-Arabic text only."""
    pairs = [(s.split(), s.split()) for s, _ in pool]
    items = build_items(pairs, n, seed)
    for item in items:
        del item["roman"]                  # the builder expects two scripts; only one is real
    return items


def sources_table(pool, since):
    seen = {}
    for _, article in pool:
        seen[article["pageid"]] = {
            **article, "url": "https://sd.wikipedia.org/?curid=" + str(article["pageid"])}
    return {"source": "Sindhi Wikipedia (sd.wikipedia.org), text under CC BY-SA 4.0",
            "articles_created_since": since,
            "note": "Every article that supplied a candidate sentence; the items use a subset.",
            "articles": sorted(seen.values(), key=lambda a: a["pageid"])}


# ---- comparison with the main items ---------------------------------------

def _hits(frames, names, variant):
    return np.array([(frames[m][f"pred_arabic_{variant}"] == frames[m]["answer"]).to_numpy(float)
                     for m in names])


def unpaired_difference(fresh, main, n_boot=10000, seed=0, chunk=250):
    """fresh - main, with each set of items resampled on its own.

    fresh, main: arrays (models, items). Returns the mean across models and each
    model's own difference, with 95% percentile intervals.
    """
    rng = np.random.default_rng(seed)
    models = fresh.shape[0]
    boot = np.empty((n_boot, models))
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        f_idx = rng.integers(0, fresh.shape[1], size=(size, fresh.shape[1]))
        m_idx = rng.integers(0, main.shape[1], size=(size, main.shape[1]))
        boot[start:start + size] = (fresh[:, f_idx].mean(axis=2)
                                    - main[:, m_idx].mean(axis=2)).T

    def interval(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    pooled = boot.mean(axis=1)
    return {"mean_difference": float(fresh.mean() - main.mean()),
            "mean_difference_ci": interval(pooled),
            "per_model": [{"difference": float(fresh[k].mean() - main[k].mean()),
                           "ci": interval(boot[:, k])} for k in range(models)]}


def compare_fresh(main_frames, fresh_frames, main_items, fresh_items,
                  variant="pmi", n_boot=10000, seed=0):
    names = [m for m in main_frames if m in fresh_frames]
    if not names:
        raise ValueError("No model has both a main and a fresh result.")
    for frames, items in ((main_frames, main_items), (fresh_frames, fresh_items)):
        for m in names:
            if list(frames[m]["id"]) != [i["id"] for i in items]:
                raise ValueError(f"{m}: the result file does not match its item file.")
    main, fresh = _hits(main_frames, names, variant), _hits(fresh_frames, names, variant)
    base_main, base_fresh = baseline_hits(main_items, "arabic", seed), \
        baseline_hits(fresh_items, "arabic", seed)
    best_main = max(base_main, key=lambda k: base_main[k].mean())
    best_fresh = max(base_fresh, key=lambda k: base_fresh[k].mean())
    accuracy = unpaired_difference(fresh, main, n_boot, seed)
    margin = unpaired_difference(fresh - base_fresh[best_fresh][None, :],
                                 main - base_main[best_main][None, :], n_boot, seed)
    result = {"variant": variant, "n_main": int(main.shape[1]), "n_fresh": int(fresh.shape[1]),
              "baseline_main": {"name": best_main, "accuracy": float(base_main[best_main].mean())},
              "baseline_fresh": {"name": best_fresh,
                                 "accuracy": float(base_fresh[best_fresh].mean())},
              "mean_accuracy_difference": accuracy["mean_difference"],
              "mean_accuracy_difference_ci": accuracy["mean_difference_ci"],
              "mean_margin_difference": margin["mean_difference"],
              "mean_margin_difference_ci": margin["mean_difference_ci"], "models": {}}
    for k, m in enumerate(names):
        result["models"][m] = {
            "accuracy_main": float(main[k].mean()), "accuracy_fresh": float(fresh[k].mean()),
            "difference": accuracy["per_model"][k]["difference"],
            "difference_ci": accuracy["per_model"][k]["ci"],
            "margin_difference": margin["per_model"][k]["difference"],
            "margin_difference_ci": margin["per_model"][k]["ci"]}
    return result


def fresh_table(s):
    def ci(x):
        return f"[{x[0] * 100:+.1f}, {x[1] * 100:+.1f}]"
    head = (f"Variant: {s['variant']}. Perso-Arabic only. Main items: {s['n_main']}, "
            f"fresh items: {s['n_fresh']}.")
    base = (f"Strongest baseline on main items: {s['baseline_main']['name']} "
            f"({s['baseline_main']['accuracy']:.1%}); on fresh items: "
            f"{s['baseline_fresh']['name']} ({s['baseline_fresh']['accuracy']:.1%}).")
    columns = ("| Model | Main | Fresh | Fresh minus main | 95% CI "
               "| Margin over baseline, fresh minus main | 95% CI |")
    lines = [head, base, "", columns, "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in s["models"].items():
        lines.append(
            f"| {name} | {m['accuracy_main']:.1%} | {m['accuracy_fresh']:.1%} | "
            f"{m['difference'] * 100:+.1f} | {ci(m['difference_ci'])} | "
            f"{m['margin_difference'] * 100:+.1f} | {ci(m['margin_difference_ci'])} |")
    mean_line = (f"Mean across models, fresh minus main: "
                 f"{s['mean_accuracy_difference'] * 100:+.1f} "
                 f"{ci(s['mean_accuracy_difference_ci'])}; margin over baseline: "
                 f"{s['mean_margin_difference'] * 100:+.1f} "
                 f"{ci(s['mean_margin_difference_ci'])}")
    lines += ["", mean_line]
    return "\n".join(lines)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
