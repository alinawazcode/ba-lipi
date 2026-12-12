# Transliterator: v1 and v2

The transliteration arm of Ba-Lipi converts Roman Sindhi back to Perso-Arabic script before a
model reads it. How well that works limits how much any model can recover, so the
transliterator is measured on its own against the true Perso-Arabic words.

## v1 (commit a77275b)

ByT5-small fine-tuned on the Dakshina Sindhi word lists, one word at a time.
Best dev word accuracy 39.2% (epoch 4 of 12). On the 2,000 item sentences it reported
52.0% word accuracy, which was too high, for the reason below.

## Problems found in v1 (before any model was scored on the transliterated text)

1. **Measurement bug.** `split_punct` used a regular-expression `\W` test. That test treats the
   Sindhi words ۾ ("in") and ۽ ("and") as punctuation, because each is a single symbol, and it
   strips a vowel mark at the end of a word. Those words were skipped in the accuracy count, and
   word-final vowel marks were cut from the true words. Re-measured with the fix, v1 word
   accuracy on the same predictions is 49.2%, not 52.0%.
2. **The most frequent words were wrong.** Roman "aen" (۽) and "men" or "me" or "main" (۾) were
   converted to ائين and مين about 4,800 times in the 88,500 words of the items. The word lists
   hold word types, so the very common words are rare in them.
3. **Degenerate output.** Words such as "tho." came out as a letter followed by a long run of tatweel
   (ـــــ) in about 5% of the texts.
4. Punctuation was left Latin ("," and "?") where the true text uses ، and ؟.

## v2 changes

- `split_punct` uses Unicode categories, keeping ۾, ۽ and word-final vowel marks in the word.
- Tatweel is removed from model output.
- ، ؛ ؟ replace , ; ? around converted words.
- A frequent-word lookup: for each Roman spelling, the most frequent native word in the Dakshina
  sentence pairs **that are not item sentences**. The threshold on how often a spelling must be
  seen is chosen on 15% of those sentences held out, by word accuracy, never on item results.
  The model alone is one of the candidates.

None of these steps looked at how language models score the transliterated text. v1 and v2
are both reported, so the change can be audited.
