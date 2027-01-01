<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" width="420" alt="Ba-Lipi logo">
  </picture>
</p>

# Ba-Lipi (ٻه لپي)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25598334.svg)](https://doi.org/10.5281/zenodo.25598334)
[![arXiv](https://img.shields.io/badge/arXiv-2612.42031-b31b1b.svg)](https://arxiv.org/abs/2612.42031)

Ba-Lipi is an open benchmark that measures how well language models understand Sindhi written in Roman letters compared with Perso-Arabic script.

*Ba-Lipi means "two scripts" in Sindhi.*

## What it measures

Ba-Lipi compares language model comprehension on paired Sindhi sentences written in both Perso-Arabic and Romanized scripts. Each item gives the first half of a sentence and four possible endings: the real one and three from other sentences of similar length. The same sentences and the same wrong endings are used in both scripts, so the only thing that changes is the script. It measures:

- Accuracy on paired sentence completion in Perso-Arabic vs. Romanized Sindhi
- Token count differences between the two scripts
- Accuracy recovered when Romanized input is transliterated back to Perso-Arabic before scoring
- How much of what the models do rests on surface cues, using simple baselines that never read meaning

## Results (v1)

Five models, 2,000 items, scored by how much more likely each ending makes the sentence than no context at all (`pmi`). Intervals are 95% paired bootstrap intervals over items. Chance is 25%.

| Model | Perso-Arabic | Roman | Gap (points) | After transliteration | Recovered (points) |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 E4B | 72.8% | 50.2% | +22.6 [+19.8, +25.4] | 65.9% | +15.7 [+12.8, +18.6] |
| Qwen3.5-4B Base | 62.0% | 47.1% | +14.9 [+12.0, +17.7] | 57.2% | +10.2 [+7.2, +13.1] |
| Qwen3-4B | 53.2% | 44.2% | +8.9 [+6.2, +11.8] | 48.1% | +3.9 [+0.9, +6.7] |
| Qwen3.5-2B Base | 52.6% | 47.4% | +5.2 [+2.2, +8.2] | 49.4% | +2.0 [-0.9, +4.9] |
| Tiny Aya Base | 47.4% | 48.4% | -0.9 [-3.6, +1.7] | 45.5% | -2.9 [-5.6, -0.1] |

- **Mean gap across the five models: +10.1 points** [+8.4, +11.9]. The interval covers these five models only; per-model results are exploratory.
- **Transliterating back recovers on average +5.8 points** [+4.0, +7.5], about 57% of the gap. A gap of +4.4 points [+3.5, +5.3] remains.
- **Roman accuracy is flat (44 to 50%) while Perso-Arabic accuracy varies (47 to 73%).** Token counts do not explain the gap.
- **In Roman, models are close to a no-model floor.** A baseline that only compares letter patterns scores 45.1% in Roman and 44.4% in Perso-Arabic. Models average +2.3 points above it in Roman [+0.2, +4.4] and +13.2 above it in Perso-Arabic [+10.9, +15.5].
- **The cleaner the transliteration, the smaller the remaining gap.** Items were split into four equal groups by how many of their words were converted correctly. The remaining gap falls from +7.0 points (worst group) to +1.7 (best group), about 2.7 points for every 10 points of word accuracy [-4.1, -1.4]. The transliterator converts 82.5% of words correctly on held-out sentences.
- **People do not lose the meaning in Roman.** A second person (a native Sindhi speaker from the Shikarpur and Larkana area and a member of the project team) answered 50 items without seeing the answers, 25 in each script, and got 92% right in both (23 of 25 each; overall 46 of 50, 95% interval 81% to 97%). The best of the five models reaches 50.2% in Roman. The human samples are small, so the intervals are wide.
- **No sign of memorized text.** On 300 items built from Sindhi Wikipedia articles created after the models were released, Perso-Arabic accuracy was not lower than on the main items (mean +5.1 points [+1.3, +9.0]). The fresh text is easier on surface cues, so this rules out a large memorization effect but not a small one.

Full tables are in `results/` (`summary.md`, `recovery.md`, `dose_response.md`, `vs_baseline.md`, `extra_analysis.md`, `fresh_check.md`, `human_reference.md`). The dataset is on Hugging Face: https://huggingface.co/datasets/alinawazmahar/ba-lipi. The study design is in [docs/study_design.md](docs/study_design.md) and the transliterator in [docs/translit_v2.md](docs/translit_v2.md).

### Limits to keep in mind

- One task (sentence completion), five small models, one Roman spelling per sentence. The model set mixes base and post-trained models, and Tiny Aya does not list Sindhi among its languages.
- The romanizations are Dakshina's native-speaker romanizations. Other writers spell differently, and the transliteration result is for Dakshina-style spelling.
- The strongest baseline was chosen after seeing results, so comparisons with it are exploratory.
- The gap between the two scripts depends on how items are scored. The `raw` and `len` variants agree in direction but not in size (see `results/`).

## Quick start

Running the models requires the `models` extra (`pip install -e ".[models]"`) and a GPU. Analysis of saved results does not.

```bash
pip install -e ".[models]"
balipi build-items                          # items from Dakshina
balipi run --model "Qwen3-4B"               # one model from configs/experiment_v1.yaml
balipi analyze                              # gap table with bootstrap intervals
balipi baselines                            # no-model baselines
balipi train-translit && balipi translit-items
balipi run --model "Qwen3-4B" --items data/items_v1_translit.json --scripts translit --out results/raw_translit
balipi recovery
balipi diagnose                             # dose-response and baseline comparison
balipi extra                                # easy and hard items, paired tests, regressions
```

The raw per-item predictions for every model are in `results/raw/`, `results/raw_translit/` and `results/raw_fresh/`, so every table can be recomputed without a GPU.

## FAQ

**What is Roman Sindhi?**
Roman Sindhi is Sindhi written with Latin (Roman) letters instead of the Perso-Arabic script, commonly used in informal digital text without a single fixed spelling standard.

**Why compare two scripts?**
Evaluating models on the exact same sentences in both scripts isolates the effect of script representation on language understanding.

**Which data does Ba-Lipi use?**
Sindhi sentences from the Dakshina dataset, romanized by native speakers (CC BY-SA 4.0). A separate 300-item set built from new Sindhi Wikipedia articles is used only for the memorization check.

**Can I train on it?**
Please don't. It is an evaluation set, and training on it would make results on it meaningless.

## Data and licences

- **Code:** Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
- **Data:** Benchmark items derived from the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Google Research) and from Sindhi Wikipedia are licensed under **CC BY-SA 4.0** and must credit their sources. See [data/DATA_CARD.md](data/DATA_CARD.md) and [data/README.md](data/README.md) for details.

## Authors

Ali Nawaz (alinawaz.code@gmail.com), Muqadas Fareed and Ameer Amanullah Sanjrani.

## Citation

**Paper:** [arXiv:2612.42031](https://arxiv.org/abs/2612.42031) (also on [Preprints.org](https://www.preprints.org/manuscript/202612.3056), [DOI 10.20944/preprints202612.3056.v1](https://doi.org/10.20944/preprints202612.3056.v1)). The paper is a preprint and has not been peer reviewed.

If you use Ba-Lipi, please cite the paper. The software and data archive has its own DOI; both are in [CITATION.cff](CITATION.cff).

```bibtex
@article{nawaz2026balipi_paper,
  title         = {Ba-Lipi: How Much Do Language Models Lose When Sindhi Is Written in Roman Letters?},
  author        = {Nawaz, Ali and Fareed, Muqadas and Sanjrani, Ameer Amanullah},
  year          = {2026},
  eprint        = {2612.42031},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.42031}
}

@misc{nawaz2026balipi,
  title  = {Ba-Lipi: A Roman Sindhi benchmark for language models},
  author = {Nawaz, Ali and Fareed, Muqadas and Sanjrani, Ameer Amanullah},
  year   = {2026},
  doi    = {10.5281/zenodo.25598334},
  note   = {Version 0.1.0. https://github.com/alinawazcode/ba-lipi}
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, checks, and how to open issues or request new models.
