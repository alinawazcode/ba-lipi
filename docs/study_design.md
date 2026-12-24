# Study Design

**Date:** 2026-12-10

## Research questions

1. How far does accuracy drop from Perso-Arabic to Romanized Sindhi?
2. How does the drop differ between models and relate to token counts?
3. How much accuracy returns if Romanized input is transliterated back first?

## Primary comparison (fixed before running)

The primary comparison, fixed before running experiments, is the **average accuracy gap across models** between Perso-Arabic and Romanized Sindhi, reported with **paired bootstrap 95% confidence intervals**.

Per-model results are treated as **exploratory**.

## Task and scoring

- **Task:** Given the first half of a Sindhi sentence, choose the real second half from four options (25% random guessing baseline). Each item presents the same four choices in both scripts.
- **Scoring:** Ending log-likelihood conditioned on the first half, minus its unprompted log-likelihood without the first half.

## Phase 0 pilot result

- **Model check:** `Qwen3-4B` scored **54/100** in Perso-Arabic and **50/100** in Roman; this gap is not distinguishable from chance.
- **Human check:** One human (the author) scored **27/30** on 30 items, which supports that the items are answerable.

## Fixed design (v1)

Version 1 of the study design was fixed on **2026-12-11** in `configs/experiment_v1.yaml` before running the full benchmark. Any changes made after that date must be recorded in `docs/decisions.md`.

- **Data:** 2,000 paired items drawn from Dakshina Sindhi (`sd`, `romanized.rejoined.tsv`) using random seed `42`. Sentences must contain between 10 and 30 words, and all item IDs from `pilot/pilot_items.json` are excluded. Each item has four choices, with three distractors sampled from other sentences whose word count is within 2 of the true sentence.
- **Scripts:** Perso-Arabic (`arabic`) and Romanized (`roman`).
- **Scoring:** The primary score is the ending log-likelihood after the first half minus its log-likelihood without the first half, evaluated against a 25% (0.25) guessing baseline. Raw log-likelihood and length-normalized log-likelihood are kept as sensitivity checks.
- **Models:** Five models: `Qwen/Qwen3-4B` (post-trained, pilot continuity), `Qwen/Qwen3.5-2B-Base` and `Qwen/Qwen3.5-4B-Base` (size trend), `google/gemma-4-E4B` (different family; its card does not say clearly whether it is a base or instruction-tuned checkpoint) and `CohereLabs/tiny-aya-base` (Sindhi is not in its language list). The IDs were verified against the model cards before the full run.
- **Statistics:** The primary comparison is the mean accuracy gap (Perso-Arabic minus Roman) across models with a 95% paired bootstrap confidence interval (10,000 resamples). Exploratory analyses cover per-model gaps, per-length-bucket gaps, and token counts per script.
- **Human reference:** 50 items answered blind by a second native speaker (a member of the project team, from the Shikarpur and Larkana dialect area), half shown in each script (`balipi human-form`, `balipi human-score`). Result: 46 of 50 correct (92%), 23 of 25 in each script; see `results/human_reference.md`.

## Threats to validity

- Wikipedia text so models may have seen the Perso-Arabic originals
- One romanization per sentence
- Constructed task, not real chat messages
- Distractors may be easier or harder in one script
- Results apply only to these models
- Qwen3-4B is post-trained while the others are base models, so results across models are not strictly like for like.
- The baselines were chosen after seeing model results. The transliterator is trained on word lists from the same source as the test sentences, so word-level accuracy may be higher than on other text.

