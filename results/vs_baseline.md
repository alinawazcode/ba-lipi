Variant: pmi, items: 2000. Difference = model accuracy minus the strongest baseline, in points.

Script: arabic. Strongest baseline: char_trigrams (44.4%)

| Model | Accuracy | Difference | 95% CI |
| --- | --- | --- | --- |
| Gemma_4_E4B | 72.8% | +28.3 | [+25.5, +31.1] |
| Qwen3-4B | 53.2% | +8.8 | [+5.9, +11.7] |
| Qwen3.5-2B | 52.6% | +8.2 | [+5.3, +11.1] |
| Qwen3.5-4B | 62.0% | +17.6 | [+14.8, +20.4] |
| Tiny_Aya_Base | 47.4% | +3.0 | [+0.4, +5.7] |

Mean difference: +13.2 [+10.9, +15.5]

Script: roman. Strongest baseline: char_trigrams (45.1%)

| Model | Accuracy | Difference | 95% CI |
| --- | --- | --- | --- |
| Gemma_4_E4B | 50.2% | +5.1 | [+2.5, +7.7] |
| Qwen3-4B | 44.2% | -0.9 | [-3.5, +1.8] |
| Qwen3.5-2B | 47.4% | +2.2 | [-0.3, +4.8] |
| Qwen3.5-4B | 47.1% | +1.9 | [-0.7, +4.6] |
| Tiny_Aya_Base | 48.4% | +3.2 | [+0.5, +5.9] |

Mean difference: +2.3 [+0.2, +4.4]

Script: translit. Strongest baseline: char_trigrams (43.0%)

| Model | Accuracy | Difference | 95% CI |
| --- | --- | --- | --- |
| Gemma_4_E4B | 65.9% | +22.9 | [+20.1, +25.8] |
| Qwen3-4B | 48.1% | +5.1 | [+2.2, +8.0] |
| Qwen3.5-2B | 49.4% | +6.4 | [+3.5, +9.2] |
| Qwen3.5-4B | 57.2% | +14.2 | [+11.3, +17.2] |
| Tiny_Aya_Base | 45.5% | +2.5 | [-0.1, +5.1] |

Mean difference: +10.2 [+7.9, +12.6]
