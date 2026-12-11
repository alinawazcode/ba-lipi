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
