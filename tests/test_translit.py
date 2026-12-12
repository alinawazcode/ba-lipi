import pytest

from balipi.translit import (
    aligned_word_pairs,
    convert_text,
    edit_distance,
    needs_translit,
    quality,
    read_lexicon,
    roman_cores,
    roman_to_native,
    split_punct,
    training_pairs,
    transliterate_items,
)

ITEM = {
    "id": 1, "answer": 0,
    "arabic": {"start": "(اب جد 1968ع", "options": ["هو، ٽيو.", "ڪو ڏيو۔"]},
    "roman": {"start": "(ab jad 1968e", "options": ["hoo, tyo.", "ko dyo."]},
}
TABLE = {"ab": "اب", "jad": "جد", "hoo": "هو", "tyo": "ٽيو", "ko": "ڪو", "dyo": "ڏيو"}


def test_read_lexicon_and_tables(tmp_path):
    path = tmp_path / "lex.tsv"
    path.write_text("اب\tab\t2\nاب\taab\t1\nبد\tbad\nbroken\n", encoding="utf-8")
    rows = read_lexicon(path)
    assert rows == [("اب", "ab", 2), ("اب", "aab", 1), ("بد", "bad", 1)]
    assert training_pairs(rows) == [("aab", "اب"), ("ab", "اب"), ("bad", "بد")]
    assert roman_to_native(rows)["ab"] == {"اب"}


def test_punctuation_and_digits_are_kept():
    assert split_punct("(ab,") == ("(", "ab", ",")
    assert split_punct("...") == ("...", "", "")
    assert not needs_translit("1968e") and not needs_translit("")
    assert convert_text("(ab jad 1968e", TABLE) == "(اب جد 1968e"
    assert convert_text("hoo, tyo.", TABLE) == "هو, ٽيو."


def test_transliterate_items_adds_a_third_script():
    out = transliterate_items([ITEM], TABLE)
    assert set(out[0]) >= {"arabic", "roman", "translit"}
    assert out[0]["translit"]["start"] == "(اب جد 1968e"
    assert len(out[0]["translit"]["options"]) == 2
    assert "translit" not in ITEM            # the input is not changed


def test_roman_cores_skip_digit_words():
    assert roman_cores([ITEM]) == {"ab", "jad", "hoo", "tyo", "ko", "dyo"}


def test_aligned_pairs_and_quality():
    pairs = list(aligned_word_pairs([ITEM]))
    assert ("ab", "اب") in [(split_punct(r)[1], split_punct(n)[1]) for r, n in pairs]
    wrong = {**TABLE, "tyo": "غلط"}
    report = quality([ITEM], wrong, train_romans={"ab", "jad"})
    assert report["skipped_words"] == 1                  # the digit word
    assert report["all"]["words"] == 6
    assert report["all"]["word_accuracy"] == pytest.approx(5 / 6)
    assert report["seen"]["words"] == 2 and report["unseen"]["words"] == 4
    assert report["all"]["char_error_rate"] > 0


def test_edit_distance():
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("", "ab") == 2


def test_training_loop_learns_and_saves(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from balipi.translit import load_trained, train, translate_words

    tok = transformers.ByT5Tokenizer()
    config = transformers.T5Config(
        vocab_size=384, d_model=32, d_kv=8, d_ff=64, num_layers=1,
        num_decoder_layers=1, num_heads=2, pad_token_id=0, eos_token_id=1,
        decoder_start_token_id=0)
    model = transformers.T5ForConditionalGeneration(config)
    letters = "abcdefgh"
    rows = [(w[::-1], w, 1) for w in (a + b + c for a in letters[:4]
                                      for b in letters[2:6] for c in letters[4:])]
    result = train(rows, rows[:20], tmp_path / "m", epochs=25, batch_size=16, lr=3e-3,
                   model=model, tok=tok, log=lambda *_: None)
    assert result["losses"][-1] < result["losses"][0] * 0.8
    assert (tmp_path / "m" / "config.json").exists()
    loaded, loaded_tok = load_trained(tmp_path / "m")
    out = translate_words(loaded, loaded_tok, ["cba", "dcb"], num_beams=1)
    assert set(out) == {"cba", "dcb"} and all(isinstance(v, str) for v in out.values())
