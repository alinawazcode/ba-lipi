"""Export the items in the flat form the Hugging Face dataset viewer reads."""
import json
import shutil
from pathlib import Path

CARD = r"""---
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

Each item gives the first half of a sentence and four possible endings: the real one and three from other sentences of similar length. The same sentences and the same wrong endings appear in both scripts, so only the script changes. Chance is 25%.

## What it is for

Measuring how much a language model loses when Sindhi is written in Roman letters instead of Perso-Arabic script, and how much of that loss is recovered by transliterating the Roman text back. Many people write Sindhi in Roman letters online, without a single spelling standard, so this matters for real use.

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

`<script>` is `arabic`, `roman` or `translit` (`main` has all three; `fresh` has `arabic` only).

## Example

A real item from `main` (the shortest of the first 200), with the answer index:

```json
__EXAMPLE__
```

## How to evaluate

For each item, give the model the start, then score every ending by the log-probability the model assigns to it. Use the ending's log-probability given the start minus its log-probability with no context (pointwise mutual information, `pmi`), and pick the highest. Run the same items in each script and compare accuracy. Code that does this, with bootstrap intervals, is in the repository: https://github.com/alinawazcode/ba-lipi

```python
from datasets import load_dataset
main = load_dataset("__REPO__", "main", split="train")
```

## v1 results

Five models, 2,000 items, `pmi` scoring. Intervals are 95% bootstrap intervals over items.

| Model | Perso-Arabic | Roman | Gap (points) | After transliteration |
| --- | --- | --- | --- | --- |
| Gemma 4 E4B | 72.8% | 50.2% | +22.6 [+19.8, +25.4] | 65.9% |
| Qwen3.5-4B Base | 62.0% | 47.1% | +14.9 [+12.0, +17.7] | 57.2% |
| Qwen3-4B | 53.2% | 44.2% | +8.9 [+6.2, +11.8] | 48.1% |
| Qwen3.5-2B Base | 52.6% | 47.4% | +5.2 [+2.2, +8.2] | 49.4% |
| Tiny Aya Base | 47.4% | 48.4% | -0.9 [-3.6, +1.7] | 45.5% |

Mean gap across the five models: +10.1 points [+8.4, +11.9]. A baseline that only compares letter patterns, without reading meaning, scores 44.4% in Perso-Arabic and 45.1% in Roman, so accuracies near 45% mean little. The full analysis is in the repository.

## How it was built

- **Source:** the Sindhi sentences of the Dakshina dataset (Roark et al., 2020), which are Wikipedia sentences with Roman versions written by native speakers.
- **Items:** sentences with 10 to 30 words and the same word count in both scripts were cut in the middle. The three wrong endings come from other sentences within 2 words of the same length. 2,000 items were sampled with a fixed seed, excluding the 100 pilot sentences.
- **Transliterated text (`translit_*`):** each Roman word is converted back by a small fine-tuned model (ByT5-small) plus a lookup of the most frequent native word for each spelling, built from Dakshina sentences that are not items. It converts about 82% of words correctly on held-out sentences. This text is model output, not human writing.
- **Fresh items:** the same builder on introductions of Sindhi Wikipedia articles whose first revision is dated 2026-07-01 or later, with templated stub articles, sentences with Latin letters and sentences found in Dakshina removed.
- **Human check:** a native speaker answered 30 pilot items and got 27 right. A second person, a native Sindhi speaker from the Shikarpur and Larkana area and a member of the project team, answered 50 items blind, 25 per script, and got 92% right in both scripts (46 of 50, 95% interval 81% to 97%).

## Limits

- Source sentences come from Wikipedia and may have been seen in pretraining. A check on new articles found no sign of inflated scores, but cannot rule out a small effect.
- Each sentence has one romanization, so natural spelling variation in Roman Sindhi is not covered.
- Sentence completion from split halves is a constructed task, not real chat messages.
- The fresh items lean toward geography articles and are somewhat easier on surface cues.
- This is an evaluation set. Please do not train on it.

## Licence and credit

CC BY-SA 4.0. Main items derive from the Dakshina dataset (Google Research, CC BY-SA 4.0). Fresh items derive from Sindhi Wikipedia (CC BY-SA 4.0); the pages are listed in `fresh_sources.json`. Share adaptations under the same licence.

## Citation

Paper: [arXiv:2612.42031](https://arxiv.org/abs/2612.42031) (preprint, not peer reviewed).

```bibtex
@article{nawaz2026balipi_paper,
  title         = {Ba-Lipi: How Much Do Language Models Lose When Sindhi Is Written in Roman Letters?},
  author        = {Nawaz, Ali and Fareed, Muqadas and Sanjrani, Ameer Amanullah},
  year          = {2026},
  eprint        = {2612.42031},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.42031}
}

@misc{nawaz2026balipi,
  title  = {Ba-Lipi: A Roman Sindhi benchmark for language models},
  author = {Nawaz, Ali and Fareed, Muqadas and Sanjrani, Ameer Amanullah},
  year   = {2026},
  doi    = {10.5281/zenodo.25598334},
  note   = {Version 0.1.0. https://github.com/alinawazcode/ba-lipi}
}
```

Please also cite the source of the main items:

```bibtex
@inproceedings{roark-etal-2020-processing,
  title     = {Processing {South} {Asian} Languages Written in the {Latin} Script: the {Dakshina} Dataset},
  author    = {Roark, Brian and Wolf-Sonkin, Lawrence and Kirov, Christo and Mielke, Sabrina J. and Johny, Cibu and Demir{\c{s}}ahin, I{\c{s}}in and Hall, Keith},
  booktitle = {Proceedings of the Twelfth Language Resources and Evaluation Conference},
  year      = {2020},
  address   = {Marseille, France},
  publisher = {European Language Resources Association},
  pages     = {2413--2423}
}
```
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


def shortest_example(rows, look=200):
    """The item with the least text among the first `look`, as pretty JSON."""
    def size(row):
        return sum(len(str(v)) for k, v in row.items() if k != "id")
    return json.dumps(min(rows[:look], key=size), ensure_ascii=False, indent=2)


def export(main_path, fresh_path, sources_path, out_dir, repo="<your-username>/ba-lipi"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    main = json.loads(Path(main_path).read_text(encoding="utf-8"))
    fresh = json.loads(Path(fresh_path).read_text(encoding="utf-8"))
    main_scripts = [s for s in ("arabic", "roman", "translit") if s in main[0]]
    if "roman" not in main_scripts:
        raise ValueError("The main item file needs both scripts.")
    rows = [flat(i, main_scripts) for i in main]
    write_jsonl(rows, out / "main.jsonl")
    write_jsonl([flat(i, ["arabic"]) for i in fresh], out / "fresh.jsonl")
    shutil.copyfile(sources_path, out / "fresh_sources.json")
    card = CARD.replace("__REPO__", repo).replace("__EXAMPLE__", shortest_example(rows))
    (out / "README.md").write_text(card, encoding="utf-8")
    return {"main": len(main), "fresh": len(fresh), "main_scripts": main_scripts}
