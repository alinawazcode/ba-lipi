"""Export the items in the flat form the Hugging Face dataset viewer reads."""
import json
import shutil
from pathlib import Path

CARD = """---
license: cc-by-sa-4.0
language:
- sd
pretty_name: Ba-Lipi
task_categories:
- multiple-choice
size_categories:
- 1K<n<10K
configs:
- config_name: main
  data_files: main.jsonl
  default: true
- config_name: fresh
  data_files: fresh.jsonl
tags:
- sindhi
- roman-sindhi
- transliteration
- low-resource
- benchmark
---

# Ba-Lipi (ٻه لپي)

Ba-Lipi is an open benchmark that measures how well language models understand Sindhi written in Roman letters compared with Perso-Arabic script. *Ba-Lipi* means "two scripts".

Each item gives the first half of a sentence and four possible endings: the real one and three from other sentences of similar length. The same sentences and the same wrong endings appear in both scripts.

## Configurations

- `main` (2,000 items): Perso-Arabic (`arabic_*`), Roman (`roman_*`) and machine-transliterated Perso-Arabic (`translit_*`) versions of each item.
- `fresh` (300 items): Perso-Arabic items from Sindhi Wikipedia articles created after 2026-07-01, used to check for memorization. The articles are listed in `fresh_sources.json`.

## Columns

| Column | Meaning |
| --- | --- |
| `id` | Position of the sentence in the filtered Dakshina list (`main`) or in the candidate pool (`fresh`) |
| `answer` | Index (0 to 3) of the correct ending |
| `<script>_start` | The first half of the sentence |
| `<script>_options` | The four candidate endings |

`<script>` is `arabic`, `roman` or `translit` (`main` only has all three; `fresh` has `arabic`).

## Use

```python
from datasets import load_dataset
main = load_dataset("__REPO__", "main", split="train")
```

This is an evaluation set. Please do not train on it. Scoring code, results and the full data card are in the code repository: https://github.com/alinawazcode/ba-lipi

## Sources and licence

CC BY-SA 4.0. Main items derive from the Dakshina dataset (Roark et al., 2020; Google Research, CC BY-SA 4.0), whose Roman Sindhi text was written by native speakers. Fresh items derive from Sindhi Wikipedia (CC BY-SA 4.0). The `translit_*` text is model output, not human writing.

## Limits

Source sentences come from Wikipedia and may have been seen in pretraining; each sentence has one romanization; a letter-pattern baseline reaches about 45% (chance is 25%).
"""


def flat(item, scripts):
    row = {"id": item["id"], "answer": item["answer"]}
    for script in scripts:
        row[f"{script}_start"] = item[script]["start"]
        row[f"{script}_options"] = item[script]["options"]
    return row


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def export(main_path, fresh_path, sources_path, out_dir, repo="<your-username>/ba-lipi"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    main = json.loads(Path(main_path).read_text(encoding="utf-8"))
    fresh = json.loads(Path(fresh_path).read_text(encoding="utf-8"))
    main_scripts = [s for s in ("arabic", "roman", "translit") if s in main[0]]
    if "roman" not in main_scripts:
        raise ValueError("The main item file needs both scripts.")
    write_jsonl([flat(i, main_scripts) for i in main], out / "main.jsonl")
    write_jsonl([flat(i, ["arabic"]) for i in fresh], out / "fresh.jsonl")
    shutil.copyfile(sources_path, out / "fresh_sources.json")
    (out / "README.md").write_text(CARD.replace("__REPO__", repo), encoding="utf-8")
    return {"main": len(main), "fresh": len(fresh), "main_scripts": main_scripts}
