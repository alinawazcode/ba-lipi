"""Ba-Lipi Phase 0 pilot on Dakshina Sindhi (human romanizations).

Task: given the first half of a sentence, pick its real second half from four.

  python balipi_pilot.py prepare   # downloads data, builds items and a review sheet
  python balipi_pilot.py run       # scores both scripts with one Qwen model
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
TSV = Path("dakshina_dataset_v1.0/sd/romanized/sd.romanized.rejoined.tsv")
MODEL = "Qwen/Qwen3-4B"
SCRIPTS = ["arabic", "roman"]


def download():
    if TSV.exists():
        return
    print("Downloading Dakshina (large archive; only Sindhi files are kept)...")
    subprocess.run(
        f"set -o pipefail; wget -qO- {URL} | "
        "tar -x --wildcards 'dakshina_dataset_v1.0/sd/romanized/*'",
        shell=True, check=True, executable="/bin/bash")


def read_pairs():
    """Keep sentences whose two versions can be cut at the same word."""
    pairs, seen = [], set()
    for line in TSV.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) != 2:
            continue
        native, roman = fields[0].split(), fields[1].split()
        if len(native) == len(roman) and 10 <= len(native) <= 30 \
                and fields[0] not in seen:
            seen.add(fields[0])
            pairs.append((native, roman))
    return pairs


def halves(words):
    mid = len(words) // 2
    return " ".join(words[:mid]), " ".join(words[mid:])


def build_items(pairs, n=100, seed=42):
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    items = []
    for i in order:
        if len(items) == n:
            break
        length = len(pairs[i][0])
        similar = [j for j in order
                   if j != i and abs(len(pairs[j][0]) - length) <= 2]
        if len(similar) < 3:
            continue
        options = [i] + rng.sample(similar, 3)
        rng.shuffle(options)
        item = {"id": i, "answer": options.index(i)}
        for k, name in enumerate(SCRIPTS):
            item[name] = {
                "start": halves(pairs[i][k])[0],
                "options": [halves(pairs[j][k])[1] for j in options],
            }
        items.append(item)
    return items


def prepare():
    import pandas as pd
    download()
    pairs = read_pairs()
    print(f"{len(pairs)} usable sentence pairs")
    items = build_items(pairs)
    Path("pilot_items.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"id": it["id"], "start": it["arabic"]["start"],
             **{str(k + 1): o for k, o in enumerate(it["arabic"]["options"])},
             "your_answer": ""} for it in items[:30]]
    pd.DataFrame(rows).to_csv("pilot_review.csv", index=False,
                              encoding="utf-8-sig")
    print(f"Wrote pilot_items.json ({len(items)} items) and pilot_review.csv")


def log_likelihood(model, context_ids, target_ids):
    import torch
    ids = torch.tensor([context_ids + target_ids], device=model.device)
    with torch.no_grad():
        logp = model(ids).logits[0].float().log_softmax(-1)
    # the token at position i is predicted by the logits at i - 1
    return sum(logp[len(context_ids) - 1 + i, t].item()
               for i, t in enumerate(target_ids))


def predict(model, tok, start, options):
    """Pick the ending that the first half makes most more likely."""
    encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    neutral, context = encode("\n"), encode("\n" + start)
    scores = []
    for option in options:
        target = encode(" " + option)
        # subtracting the unprompted score stops common phrasing from winning
        scores.append(log_likelihood(model, context, target)
                      - log_likelihood(model, neutral, target))
    return max(range(len(scores)), key=scores.__getitem__)


def run():
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = json.loads(Path("pilot_items.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda:0").eval()

    rows = [{"id": it["id"], "answer": it["answer"] + 1} for it in items]
    for name in SCRIPTS:
        for row, it in zip(rows, items):
            part = it[name]
            row[f"pred_{name}"] = predict(
                model, tok, part["start"], part["options"]) + 1
            text = part["start"] + " " + part["options"][it["answer"]]
            row[f"tokens_{name}"] = len(tok(text)["input_ids"])
        print(f"finished {name}")
    data = pd.DataFrame(rows)
    data.to_csv("pilot_results.csv", index=False)

    n = len(data)
    for name in SCRIPTS:
        right = int((data[f"pred_{name}"] == data["answer"]).sum())
        print(f"{name:7s} correct {right}/{n} ({right / n:.0%}), "
              f"mean tokens {data[f'tokens_{name}'].mean():.1f}")
    arabic = (data["pred_arabic"] == data["answer"]).mean()
    if arabic < 0.40:
        print("FAIL: near guessing (25%). Try a stronger model.")
    elif arabic > 0.95:
        print("TOO EASY: the wrong endings need to be harder.")
    else:
        print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "run"])
    {"prepare": prepare, "run": run}[parser.parse_args().step]()
