Exploratory analyses (pmi, 2000 items, 5 models)

| Items | Count | Perso-Arabic | Roman | Mean gap [95% CI] |
|---|---|---|---|---|
| trigram baseline wrong in both scripts | 825 | 50.2% | 33.2% | +17.0 [+14.4, +19.6] |
| trigram baseline right in both scripts | 616 | 68.9% | 70.6% | -1.7 [-4.5, +1.2] |

Right in one script only: 559 items.

Exact McNemar tests, Perso-Arabic against Roman (Holm over models)

| Model | Only Perso-Arabic right | Only Roman right | p | Holm p |
|---|---|---|---|---|
| Gemma_4_E4B | 685 | 234 | 5.7e-52 | 2.9e-51 |
| Qwen3-4B | 513 | 334 | 8.3e-10 | 2.5e-09 |
| Qwen3.5-2B | 497 | 393 | 0.00055 | 0.0011 |
| Qwen3.5-4B | 600 | 302 | 1.8e-23 | 7.4e-23 |
| Tiny_Aya_Base | 368 | 387 | 0.51 | 0.51 |

Mean gap, leaving one model out: without Gemma_4_E4B +7.0, without Qwen3-4B +10.4, without Qwen3.5-2B +11.4, without Qwen3.5-4B +8.9, without Tiny_Aya_Base +12.9. Median gap +8.9.

Logistic regression, correctness on the Perso-Arabic and Roman text (model fixed effects, standard errors clustered by item)

- Roman against Perso-Arabic: odds ratio 0.49 (0.45 to 0.55); 0.90 on items the baseline gets right.
- Average gap implied: +10.3 points.

- Transliterated text, per 10 points of item word accuracy, controlling for correctness on the Perso-Arabic text: odds ratio 1.22 (1.11 to 1.34).
- Transliterated text, per 10 points of item word accuracy, without that control: odds ratio 1.11 (1.03 to 1.19).
