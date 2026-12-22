# Memorization check on new articles

**Question.** The main items use Wikipedia sentences that were online long before the models
were trained. Did the models score well in Perso-Arabic partly because they had seen that text?

**Design.** Build the same kind of four-choice items from Sindhi Wikipedia articles whose
first revision is dated after the release of every model tested (default: on or after
2026-07-01). Score the five models in Perso-Arabic only. Compare, for each model, accuracy on the
fresh items with accuracy on the main items, and the margin over the strongest no-model baseline
on each set. The baseline margin matters because the two sets differ in style, so surface cues
may be easier or harder in one of them.

**Text used.** By default the introduction of each article (the service returns several pages
per request only for introductions). `--full-text` reads whole articles, one request each.

**Reading it.** Memorization predicts lower accuracy and a smaller margin on the fresh items.
With about 300 fresh items, each model's interval is about plus or minus 5 points, so the check can
rule out a large effect but not a small one. It cannot rule out knowledge of the same topics
from older articles.

**Choices fixed before looking at fresh results.** The date, the 10 to 30 word range, at most
3 sentences per article, the removal of sentences that open with a phrase shared by 5 or more
candidates (machine-made stub articles), the removal of Latin-letter sentences and of any sentence
that also appears in the Dakshina text, the item builder (same as the main items), and `pmi` as
the scoring variant.

**Before citing it in the paper.** Check each model's release date on its model card and confirm
that it precedes the `--since` date. Wikipedia text is CC BY-SA 4.0; credit the pages in
`data/fresh_v1_sources.json`.
