# Exploratory analyses

These analyses were added after the first results were read. They are not part of the fixed design in `study_design.md`, and the paper labels them exploratory.

Run `balipi extra`. It reads the same result files as `balipi diagnose` and writes `results/extra_analysis.json` and `results/extra_analysis.md`.

## What it computes

1. **Easy and hard items.** Items are split by whether the character-trigram baseline answers them correctly. The split uses no model output. "Hard" means the baseline is wrong in both scripts (825 items), "easy" means it is right in both (616 items). The remaining 559 items are right in one script only and are not analysed. The gap is the mean over models, with a paired bootstrap over items (10,000 resamples).
2. **Paired tests.** For each model, an exact McNemar test on the items it answers correctly in only one script. Holm correction over the five models.
3. **Leave-one-model-out and median gap**, because the headline mean depends on the model set.
4. **Logistic regressions.** Item-level correctness with model fixed effects, standard errors clustered by item (with the usual small-sample factor).
   - Perso-Arabic and Roman text: Roman indicator, sentence length, baseline success, and Roman times baseline success.
   - Transliterated text: the item's word accuracy (per 10 points), sentence length, baseline success, and, in one version, whether the same model answered the Perso-Arabic version correctly.

The regression is written in numpy (IRLS with a cluster-robust covariance) so the package needs no extra dependency. It reproduces the output of `statsmodels` `GLM` with a binomial family and cluster covariance, which was used to check it.

## How to read the results

- The hard and easy split conditions on a baseline that is itself an overlap measure. It shows where the gap appears. It does not show that models understand Perso-Arabic text on the hard items.
- The word-accuracy association is across items. Items that convert well may differ in other ways.
