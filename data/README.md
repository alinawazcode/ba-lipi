# Data

All files here are derived from the Dakshina dataset (Google Research) or Sindhi Wikipedia and are licensed **CC BY-SA 4.0**. Credit Dakshina and Sindhi Wikipedia contributors. Details, checksums and limitations are in [DATA_CARD.md](DATA_CARD.md).

- `items_v1.json`: the 2,000 main items, built by `balipi build-items` from `configs/experiment_v1.yaml` (seed 42).
- `items_v1_translit.json`: the same items with a machine-transliterated Roman text, built by `balipi translit-items`.
- `fresh_v1.json` and `fresh_v1_sources.json`: 300 Perso-Arabic items from new Sindhi Wikipedia articles and the pages they came from, built by `balipi fresh-items`.
- Phase 0 pilot items live in `pilot/pilot_items.json` and are excluded from the main items.

The Dakshina archive itself is downloaded on demand and is not stored in the repository.
