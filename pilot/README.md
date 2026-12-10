# Phase 0 Pilot

These files come from the Phase 0 pilot:

- `balipi_pilot.py` — standalone pilot script used to generate items and run the initial check.
- `pilot_items.json` — 100 paired sentence-completion items (Perso-Arabic and Romanized Sindhi).
- `pilot_results.csv` — per-item predictions and token counts from the Phase 0 pilot run.
- `pilot_review.csv` — 30-item human answerability review sheet.

## Important notes

- **Exclude from final test set:** The 100 pilot sentences in `pilot_items.json` must be excluded from the final benchmark test set.
- **Data licence:** `pilot_items.json` is derived from the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Google Research, CC BY-SA 4.0) and keeps that CC BY-SA 4.0 licence.

