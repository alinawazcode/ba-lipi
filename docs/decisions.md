# Decision Log

Record methodological and engineering decisions here with dates before or when changes take effect.

<!--
## YYYY-MM-DD — Short decision title

- **Context:** Why this decision was needed.
- **Decision:** What was chosen.
- **Alternatives considered:** Other options evaluated.
- **Consequences:** Impact on code, data, or evaluation.
-->


## 2026-12-11 — Likelihood scoring and 5B parameter cap for v1

Dropped three prompt templates because the task uses likelihood scoring with no prompt; kept raw and length-normalized scoring as sensitivity checks. Excluded models above 5B parameters from v1 so every run fits one T4 in fp16.


## 2026-12-11 — Fixed model IDs and multimodal loader fallback

Model IDs fixed before the full run. Qwen3.5 uses the -Base checkpoints. Qwen3-4B stays post-trained, as in the pilot, for continuity. Gemma 4 E4B is used as published; its card does not clearly say whether it is base or instruction-tuned. Tiny Aya Base is gated and CC-BY-NC-4.0; weights are not redistributed. Loader tries AutoModelForCausalLM, then AutoModelForMultimodalLM, because the Qwen3.5 and Gemma 4 cards load with the latter.


## 2026-12-11 — Full run v1 results and surface-cue baselines

Full run done on 2,000 items. Primary comparison (fixed in advance): mean accuracy gap +10.1 points, 95% CI [+8.4, +11.9], across five models; per-model gaps range from -0.9 to +22.6. Added no-model baselines to measure surface cues. Next: memorization check with new sentences, human reference on 50 items, transliteration test.


## 2026-12-12 — Baseline check and ByT5-small transliteration test

Baseline check: a character-trigram overlap baseline scores 44.4% (Perso-Arabic) and 45.1% (Roman) with no model. Model Roman accuracy (44-50%) is close to it. The baselines were defined after seeing model results, so this comparison is exploratory. Added a transliteration test: a ByT5-small model trained on the Dakshina Sindhi word lists converts Roman text word by word; words with digits are left unchanged.
