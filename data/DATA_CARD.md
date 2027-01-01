# Ba-Lipi Data Card

## Summary

Ba-Lipi is an open benchmark that measures how well language models understand Sindhi written in Roman letters compared with Perso-Arabic script.

The main dataset consists of 2,000 paired four-choice sentence-completion items in Perso-Arabic Sindhi and human-romanized Sindhi. Two derived files are released with it.

- **Hugging Face dataset link:** https://huggingface.co/datasets/alinawazmahar/ba-lipi
- **Version:** v1
- **DOI (code, data and results archive):** [10.5281/zenodo.25598334](https://doi.org/10.5281/zenodo.25598334)
- **Paper (preprint, not peer reviewed):** [arXiv:2612.42031](https://arxiv.org/abs/2612.42031)

## Files

| File | Content | Items | SHA-256 |
| --- | --- | --- | --- |
| `items_v1.json` | Main items, Perso-Arabic and Roman | 2,000 | `de9f7ed762fc4c2d5a7a489f2250290b2fad2fe3ee957277c7901d0a3b96c3ec` |
| `items_v1_translit.json` | The same items plus a machine-transliterated version of the Roman text | 2,000 | `a8a493ca05af0360ede1a08e95503a0b9bfe2ec1b1d8a85c191a1c5935bb3c89` |
| `fresh_v1.json` | Perso-Arabic items from new Sindhi Wikipedia articles, for the memorization check | 300 | `828e1e1e0e3358b62f6936600e16b44f6c9f9264f2ab39d57643ccbc7d68ec42` |
| `fresh_v1_sources.json` | The Wikipedia pages the fresh sentences came from | 1,973 pages | `de8c518ae0b334a82a7b27af813f3e11bf2af42be1e251b2cc51bffd84d54f1b` |

Each item has `id`, `answer` (index 0 to 3 of the correct ending), and for each script a `start` (the first half) and `options` (four endings). For `items_v1.json` and `items_v1_translit.json` the `id` is the position of the sentence in the filtered Dakshina list described below. `fresh_v1.json` has Perso-Arabic text only.

## Source

- **Main items:** Dakshina, sentences in `sd.romanized.rejoined.tsv`
  - **Paper:** Roark et al., 2020, *"Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset"*
  - **URL:** https://github.com/google-research-datasets/dakshina
  - **Licence:** CC BY-SA 4.0
  - Dakshina's sentences are Wikipedia text; the Roman versions were written by native speakers.
- **Transliterator training:** the Dakshina Sindhi word lists (`sd.translit.sampled`) and Dakshina sentence pairs that are not among the items.
- **Fresh items:** Sindhi Wikipedia (sd.wikipedia.org), articles whose first revision is dated 2026-07-01 or later, CC BY-SA 4.0. The pages are listed in `fresh_v1_sources.json`; the list covers every page that supplied a candidate sentence, a superset of those in the items.

## Construction

- Sentences are kept when the Perso-Arabic and Roman versions have the same number of words, 10 to 30 words, and the Perso-Arabic text is not a duplicate. Each is cut in the middle: the first half is the context, the second half is the correct ending.
- The three wrong endings come from other sentences whose length is within 2 words of the true sentence.
- Each item uses the same four choices in both scripts.
- 2,000 items were sampled with seed 42 (`configs/experiment_v1.yaml`). The 100 Phase 0 pilot sentences (`pilot/pilot_items.json`) are excluded, both as items and as wrong endings. The correct ending sits at each position 462 to 517 times, and no item has duplicate endings.
- **Transliterated version:** a fine-tuned ByT5-small model converts each Roman word to Perso-Arabic, then a lookup of the most frequent native word for each Roman spelling (from Dakshina sentences that are not items) overrides it. Words containing digits are left unchanged. It converts 82.5% of words correctly on held-out sentences and 87.2% on the items (see [docs/translit_v2.md](../docs/translit_v2.md)). This text is model output, not human writing.
- **Fresh items** use the same builder on Perso-Arabic introductions of new articles. Sentences with Latin letters, sentences also found in Dakshina, repeated sentences, and sentences that open with a phrase shared by 5 or more candidates (templated stubs) are removed, with at most 3 sentences per article.

## Quality checks

- The item file has 2,000 unique ids, no overlap with the pilot items and no duplicate endings.
- One person, a native speaker, answered 30 of the pilot items and got 27 right; the three misses were slips.
- A second person, a native Sindhi speaker from the Shikarpur and Larkana area and a member of the project team, answered 50 main items blind, 25 shown in each script: 46 correct (92%, 95% interval 81% to 97%), 23 of 25 in Perso-Arabic and 23 of 25 in Roman. The answers and the key are in `results/human_reference/`.
- Near-duplicates: among 400 sampled items, 10 had a sentence in the transliterator's training sentences overlapping at least half of their words, 4 at least 70% and none 90%.

## Licence

Released items are licensed under **CC BY-SA 4.0**. Credit Dakshina (Roark et al., 2020) for the main items and Sindhi Wikipedia contributors for the fresh items, and share adaptations under the same licence.

## Intended use

Evaluating how language models handle Sindhi in two scripts. Please do not train on these items.

## Known limitations

- Source sentences come from Wikipedia text, so language models may have seen the Perso-Arabic originals during pretraining. A check on newer articles found no sign of an inflated score, but it cannot rule out a small effect.
- Each sentence has only one romanization, which does not capture all natural spelling variation in Roman Sindhi.
- Sentence completion from split halves is a constructed benchmark task rather than real user chat messages.
- A surface-cue baseline (comparing letter patterns) reaches 44% to 45% against 25% by chance, so accuracies near 45% mean little.
- The fresh items lean toward geography articles (about 21% of the sentences mention places or directions) and are somewhat easier on surface cues.
- The transliterated text contains conversion errors, and its quality is for Dakshina-style spelling.

## Status

Dataset v1 is built, checked as above, and published on Hugging Face.
