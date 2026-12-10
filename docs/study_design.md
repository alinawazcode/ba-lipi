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

## Open items (TODO)

- **TODO:** Final model list
- **TODO:** Number of items in the final test set (excluding the 100 Phase 0 pilot sentences)
- **TODO:** Transliterator choice (and error measurement outside the test set)
- **TODO:** Second human reference

