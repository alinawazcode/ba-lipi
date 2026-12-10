# Ba-Lipi Data Card

## Summary

Ba-Lipi is an open benchmark that measures how well language models understand Sindhi written in Roman letters compared with Perso-Arabic script.

The dataset consists of paired four-choice sentence-completion items in Perso-Arabic Sindhi and human-romanized Sindhi.

- **Final item count:** TODO
- **Hugging Face dataset link:** TODO
- **Release archive checksums:** TODO

## Source

- **Dataset:** Dakshina
- **Paper:** Roark et al., 2020, *"Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset"*
- **URL:** https://github.com/google-research-datasets/dakshina
- **Licence:** CC BY-SA 4.0

## Construction

- Each item asks a model to pick the real second half of a sentence from four choices.
- The three wrong endings come from other sentences of similar length.
- Each item uses the same four choices in both Perso-Arabic and Romanized scripts.
- **Exclusion rule:** The 100 Phase 0 pilot sentences in `pilot/pilot_items.json` must be excluded from the final test set (TODO: implement exclusion filter in Phase 2).
- **Filtering and deduplication:** TODO (remove duplicates and broken sentences).
- **Human quality check:** TODO (50-item native-speaker review and second human reference).

## Licence

Released items are licensed under **CC BY-SA 4.0** and must credit Dakshina (Roark et al., 2020).

## Known limitations

- Source sentences come from Wikipedia text, so language models may have seen the Perso-Arabic originals during pretraining.
- Each sentence has only one romanization, which does not capture all natural spelling variation in Roman Sindhi.
- Sentence completion from split halves is a constructed benchmark task rather than real user chat messages.

## Status

**Not yet released.** Dataset construction, filtering, human validation, and Hugging Face publication are TODO (planned for Phase 2 and Phase 5).

