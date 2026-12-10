# Ba-Lipi: Project and Paper Plan

Dec 9, 2026 · @Ali Nawaz

## The idea

This project measures how much language models lose when the same Sindhi text is written in Roman letters instead of Perso-Arabic script, and how much of that loss transliteration can recover.

A developer building a Sindhi chatbot or classifier needs to know this before choosing a model. The result is a tool that answers it for any supported Hugging Face model, plus a paper reporting what it finds.

## Name and discoverability

The project name is **Ba-Lipi** (ٻه لپي, "two scripts"), with the subtitle "A Roman Sindhi benchmark for language models". The subtitle carries the words people are likely to search. Use `balipi` for the package and command, and `ba-lipi` for the repository. On 9 December 2026, neither was registered on PyPI. Check GitHub and Hugging Face when you create the repositories.

For answer engine optimization (AEO):

- Use the same name on GitHub, Hugging Face, PyPI and in the paper title.
- Open every README and card with: "Ba-Lipi is an open benchmark that measures how well language models understand Sindhi written in Roman letters compared with Perso-Arabic script."
- Add README questions with short answers, such as "Which open model understands Roman Sindhi best?"
- Put results in text tables, not only images.
- Add `CITATION.cff` and link the paper, code, dataset and package to each other.

These steps help search and answer engines find the project, but cannot guarantee that it is cited.

## Research questions and method

The study asks three questions:

1. How far does accuracy drop from Perso-Arabic to Romanized Sindhi?
2. How does the drop differ between models, and how does it relate to token counts?
3. How much accuracy returns if Romanized input is transliterated back first?

| Part | Version 1 | Later |
| --- | --- | --- |
| Data | [Dakshina](https://github.com/google-research-datasets/dakshina) Sindhi sentences romanized by native speakers (CC BY-SA 4.0) | Newly written items |
| Task | Pick the real second half of a sentence from four choices | A labelled task such as topic classification |
| Scripts | Perso-Arabic, Romanized | Devanagari |
| Models | Small Qwen, Gemma and Aya models | More models |
| Human reference | One native speaker answers 50 items | More people |
| Fix tested | One Roman to Perso-Arabic transliterator | Compare several |

Each item has the same four choices in both scripts. The model scores each ending's log-likelihood after the first half, minus its score without it. The three wrong endings come from other sentences of similar length.

The primary comparison, fixed before running, is the average accuracy gap across models. Report paired bootstrap 95% confidence intervals and treat per-model results as exploratory. Include the 25% guessing baseline and token counts per script.

Keep pilot sentences out of the final test set. Any released items must credit Dakshina and use the same CC BY-SA 4.0 licence.

## Final outputs

The finished project is five public things.

| Output | What it contains | Done when |
| --- | --- | --- |
| Python package (`balipi`) | Loaders, metrics, model runner, transliteration step | `balipi run --model <model-id>` produces a report |
| Dataset on Hugging Face | Paired items built from Dakshina, data card | Another person can load it and understand its limits |
| Results | JSON per model and one comparison table | One script regenerates every number |
| GitHub repository | README, tests, examples, licence | A new user gets a report by following the README |
| Paper on arXiv | Method, results, error analysis | Every claim traces to a result file |

A report for one model shows accuracy per script, the gap with its interval, the recovery from transliteration, and example failures.

For your portfolio, the one-line summary is: built and released an evaluation tool and paired dataset for script robustness in Sindhi.

## The paper

**Working title:** Ba-Lipi: Evaluating Language Models on Romanized Sindhi

**Draft abstract** (brackets are filled only from real results):

> Sindhi is formally written in Perso-Arabic script, but it is also typed in Roman letters without a fixed spelling. We build a paired sentence completion test of \[N\] items from human-romanized Sindhi in the Dakshina dataset. Across \[M\] open models, accuracy changes by \[X\] points from Perso-Arabic to Romanized input. Transliterating the input back recovers \[Z\] points. We release the items and an open-source tool to repeat the evaluation on other models.

| Section | Content |
| --- | --- |
| 1. Introduction | The script problem and the three questions |
| 2. Related work | Sindhi resources, tokenization studies, Romanized text in other languages |
| 3. Data | Dakshina source, item construction, human check |
| 4. Experiments | Models, prompts, metrics |
| 5. Results | Script gap, model differences, recovery |
| 6. Error analysis | Which sounds, words and topics fail |
| 7. Limitations and release | Wikipedia text, one constructed task, one romanization per sentence, links |

Planned exhibits are a table of accuracy by model and script, a chart of the gap with intervals, and a table of typical errors.

**Related work to read before citing** (found by search, not read in full):

- [SindhiLLM: adapting TinyLlama to Sindhi](https://arxiv.org/pdf/2612.11651), includes a transliteration test
- [The Sindhi Token Tax](https://www.jsrd.org.pk/index.php/jsrd/article/view/547)
- [Your Sindhi tokenizer paper](https://arxiv.org/html/2611.20126)
- [The Indic Token Tax in 2026](https://arxiv.org/pdf/2611.13058)
- [Script Gap: LLM triage in native and Romanized scripts](https://arxiv.org/pdf/2512.10780)
- [SdQuAD, a Sindhi question answering dataset](https://aclanthology.org/2026.resourceful-4.6/)

Also read earlier Roman Sindhi work, including [challenges in Romanized Sindhi text](https://thesai.org/Downloads/Volume10No9/Paper_29-Identification_of_Issues_and_Challenges_in_Romanized_Sindhi_Text.pdf) and [sentiment analysis of Roman Sindhi](https://journals.sagepub.com/doi/full/10.1177/21582440231197452). Do not claim to be the first work on Roman Sindhi. State possible memorization of public test data as a limitation.

## Phases

Each phase ends with a check; start the next one only when it passes.

### Phase 0: Pilot

- [ ] Build 100 items from Dakshina with the pilot script
- [ ] Run one Qwen model on both scripts
- [ ] Answer the 30 review items yourself

Passes when Perso-Arabic accuracy is between 40% and 95%, and the review items make sense to you.

### Phase 1: Setup and reading

- [ ] Create the GitHub repository and Hugging Face pages under the name
- [ ] Draft the data card with Dakshina credit and licence
- [ ] Read the related work and write down what is new here
- [ ] Fix the primary comparison, models and prompts in a dated file

Passes when the design is written and the licence allows release.

### Phase 2: Data

- [ ] Build the full item set, excluding pilot sentences
- [ ] Remove duplicates and broken sentences
- [ ] Have a native speaker answer 50 items and flag unfair ones

Passes when the checked items are answerable and have only one correct ending.

### Phase 3: Code

- [ ] Build data loaders, ending scoring, metrics and confidence intervals
- [ ] Add the command line tool and unit tests
- [ ] Pin model versions and random seeds

Passes when one command produces a report and tests pass.

### Phase 4: Experiments

- [ ] Run all models on both scripts
- [ ] Choose a transliterator, train or test it on sentences outside the test set, and measure its error
- [ ] Rerun on transliterated input
- [ ] Review the failures by hand

Passes when one script regenerates every table.

### Phase 5: Release

- [ ] Publish the dataset with its data card
- [ ] Publish the package on PyPI
- [ ] Finish the README with results, questions and answers, and citation file
- [ ] Ask someone else to install and run it

Passes when a new user gets a report by following the README.

### Phase 6: Paper

- [ ] Write from the result files, including limitations
- [ ] Check every citation
- [ ] Post to arXiv and link it from every project page

Passes when every number in the paper matches a result file.

## Risks

| Risk | Response |
| --- | --- |
| Models score near guessing in Perso-Arabic | Try stronger models before building more |
| The task is too easy | Pick wrong endings that share words or topic with the real one |
| Models have seen the Wikipedia originals | State it; add newly written items later |
| The script gap is small | Report it; it is still useful for developers |

A leaderboard, Devanagari and morphology tests come after version 1, as separate releases.
