"""A second human reference: a native speaker answers 50 items blind.

Each of the 50 randomly chosen items is shown in one script only, half in
Perso-Arabic and half in Roman, so nobody sees the same sentence twice. The form
is a single HTML file that works offline; the answers come back as a small JSON
file. The key (which script each item was shown in, and the correct answer) stays
with the researcher.
"""
import json
import math
import random

import numpy as np

FORM = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sindhi sentence completion</title>
<style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:24px auto;padding:0 16px;line-height:1.5}
.item{border:1px solid #ccc;border-radius:8px;padding:12px 16px;margin:14px 0}
.start{font-size:1.25rem;margin-bottom:8px}.rtl{direction:rtl;text-align:right;font-family:'Noto Naskh Arabic','Noto Nastaliq Urdu',serif;font-size:1.35rem}
label{display:block;padding:4px 0;cursor:pointer}
button{font-size:1rem;padding:8px 16px}#msg{margin-top:12px;font-weight:600}
</style></head><body>
<h1>Sindhi sentence completion</h1>
<p>Each item shows the <b>first half of a sentence</b> and four possible <b>second halves</b>.
Exactly one is the real ending; the others come from other sentences. Choose the real one.</p>
<ul><li>Work alone, without a dictionary, a translator or an AI tool.</li>
<li>If you cannot decide, still pick the most likely one. You can leave an item empty if you truly have no idea.</li>
<li>Some items are in Perso-Arabic script and some in Roman letters. Nobody sees the same sentence in both.</li></ul>
<p>Your initials (not your full name): <input id="who" maxlength="12"></p>
<div id="items"></div>
<button onclick="finish()">Finish and save my answers</button><div id="msg"></div>
<script>
const ITEMS = __ITEMS__;
const box = document.getElementById('items');
ITEMS.forEach(it => {
  const d = document.createElement('div'); d.className = 'item';
  const dir = it.rtl ? ' rtl' : '';
  let h = '<div><b>' + it.no + ' / ' + ITEMS.length + '</b></div><div class="start' + dir + '"></div>';
  it.options.forEach((o, k) => { h += '<label class="' + dir.trim() + '"><input type="radio" name="q' + it.no + '" value="' + k + '"> <span></span></label>'; });
  d.innerHTML = h;
  d.querySelector('.start').textContent = it.start + ' ...';
  d.querySelectorAll('label span').forEach((s, k) => s.textContent = 'ABCD'[k] + '. ... ' + it.options[k]);
  box.appendChild(d);
});
function finish() {
  const answers = {}; let n = 0;
  ITEMS.forEach(it => { const c = document.querySelector('input[name=q' + it.no + ']:checked'); answers[it.no] = c ? +c.value : null; if (c) n++; });
  const who = document.getElementById('who').value.trim() || 'anonymous';
  const blob = new Blob([JSON.stringify({annotator: who, answers: answers})], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'answers_' + who + '.json'; a.click();
  document.getElementById('msg').textContent = n + ' of ' + ITEMS.length + ' answered. A file named answers_' + who + '.json was saved; please send it back.';
}
</script></body></html>
"""


def pick(items, n=50, seed=7):
    """The form's items (no answers) and the key."""
    rng = random.Random(seed)
    chosen = rng.sample(range(len(items)), n)
    scripts = ["arabic"] * (n // 2) + ["roman"] * (n - n // 2)
    rng.shuffle(scripts)
    form, key = [], []
    for no, (index, script) in enumerate(zip(chosen, scripts, strict=True), 1):
        item = items[index]
        form.append({"no": no, "rtl": script == "arabic",
                     "start": item[script]["start"], "options": item[script]["options"]})
        key.append({"no": no, "id": item["id"], "script": script, "answer": item["answer"]})
    return form, key


def render_form(form):
    data = json.dumps(form, ensure_ascii=False).replace("</", "<\\/")
    return FORM.replace("__ITEMS__", data)


def wilson(correct, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


def score(answers, key, frames=None, variant="pmi"):
    """Human accuracy per script (Wilson intervals) and, if given, each model's
    accuracy on the very same items."""
    given = answers["answers"]
    if {int(k) for k in given} != {k["no"] for k in key}:
        raise ValueError("The answers do not match the key (different item numbers).")
    out = {"annotator": answers.get("annotator"), "variant": variant, "scripts": {}}
    for script in (None, "arabic", "roman"):
        rows = [k for k in key if script is None or k["script"] == script]
        right = sum(given[str(k["no"])] == k["answer"] for k in rows)
        skipped = sum(given[str(k["no"])] is None for k in rows)
        block = {"items": len(rows), "correct": right, "skipped": skipped,
                 "accuracy": right / len(rows), "ci": wilson(right, len(rows)), "models": {}}
        for name, frame in (frames or {}).items():
            by_id = frame.set_index("id")
            hits = np.array([by_id.loc[k["id"], f"pred_{k['script']}_{variant}"] == k["answer"]
                             for k in rows], float)
            block["models"][name] = float(hits.mean())
        out["scripts"][script or "all"] = block
    return out


def score_table(s):
    lines = [f"Annotator: {s['annotator']}. Models: {s['variant']} scoring, on the same items.", "",
             "| Script | Items | Human correct | Human accuracy | 95% CI | Skipped |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, b in s["scripts"].items():
        lines.append(f"| {name} | {b['items']} | {b['correct']} | {b['accuracy']:.1%} | "
                     f"[{b['ci'][0]:.0%}, {b['ci'][1]:.0%}] | {b['skipped']} |")
    models = s["scripts"]["all"]["models"]
    if models:
        lines += ["", "Model accuracy on the same items:", "",
                  "| Model | All | Perso-Arabic | Roman |", "| --- | --- | --- | --- |"]
        for m in models:
            lines.append(f"| {m} | {s['scripts']['all']['models'][m]:.1%} | "
                         f"{s['scripts']['arabic']['models'][m]:.1%} | "
                         f"{s['scripts']['roman']['models'][m]:.1%} |")
    return "\n".join(lines)
