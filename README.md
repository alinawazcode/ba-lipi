# Ba-Lipi (ٻه لپي)

Ba-Lipi is an open benchmark that measures how well language models understand Sindhi written in Roman letters compared with Perso-Arabic script.

## What it measures

Ba-Lipi compares language model comprehension on paired Sindhi sentences written in both Perso-Arabic and Romanized scripts. It is designed to measure:

- Accuracy on paired sentence completion in Perso-Arabic vs. Romanized Sindhi
- Token count differences between the two scripts
- Accuracy recovery when Romanized input is transliterated back to Perso-Arabic before scoring

## Status

Ba-Lipi is in **early development** (Phase 1 of the [project plan](docs/plan.md)). There are **no benchmark results yet**, and the full dataset and evaluation pipeline are not yet released.

## Quick start

Running the full pipeline requires the `models` extra (`pip install -e ".[models]"`) and a GPU:

```bash
pip install -e ".[models]"
balipi build-items
balipi run --model "<name>"
balipi analyze
```

## FAQ

**What is Roman Sindhi?**
Roman Sindhi is Sindhi written with Latin (Roman) letters instead of the Perso-Arabic script, commonly used in informal digital text without a single fixed spelling standard.

**Why compare two scripts?**
Evaluating models on the exact same sentences in both scripts isolates the effect of script representation and tokenization on downstream language understanding.

**Which data does Ba-Lipi use?**
Sindhi sentences from the Dakshina dataset, romanized by native speakers (CC BY-SA 4.0).

## Data and licences

- **Code:** Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
- **Data:** Benchmark items derived from the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) (Google Research) are licensed under **CC BY-SA 4.0** and must credit Dakshina. See [data/DATA_CARD.md](data/DATA_CARD.md) and [data/README.md](data/README.md) for details.

## Citation

If you use Ba-Lipi, please cite it using the metadata in [CITATION.cff](CITATION.cff). (An arXiv paper link is TODO.)

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, checks, and how to open issues or request new models.

