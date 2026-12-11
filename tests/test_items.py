import pytest

from balipi.items import build_items, check_pilot_alignment, halves, read_pairs


def make_tsv(path, n=300):
    lines = []
    for i in range(n):
        length = 10 + (i % 15)
        native = " ".join(f"n{i}w{k}" for k in range(length))
        roman = " ".join(f"r{i}w{k}" for k in range(length))
        lines.append(f"{native}\t{roman}")
    lines.append("only one field")                      # malformed
    lines.append("a b c\tx y")                           # word counts differ
    lines.append(lines[0])                               # duplicate
    path.write_text("\n".join(lines), encoding="utf-8")


@pytest.fixture()
def pairs(tmp_path):
    tsv = tmp_path / "x.tsv"
    make_tsv(tsv)
    return read_pairs(tsv)


def test_read_pairs_filters(pairs):
    assert len(pairs) == 300
    assert all(len(n) == len(r) for n, r in pairs)


def test_items_have_one_correct_ending_in_both_scripts(pairs):
    items = build_items(pairs, 50, seed=1)
    assert len(items) == 50
    for item in items:
        assert len(set(item["arabic"]["options"])) == 4
        gold = halves(pairs[item["id"]][0])[1]
        assert item["arabic"]["options"][item["answer"]] == gold
        gold_roman = halves(pairs[item["id"]][1])[1]
        assert item["roman"]["options"][item["answer"]] == gold_roman


def test_same_seed_same_items_and_excluded_ids_never_appear(pairs):
    a = build_items(pairs, 40, seed=7)
    assert a == build_items(pairs, 40, seed=7)
    excluded = {x["id"] for x in a}
    b = build_items(pairs, 40, seed=7, exclude_ids=excluded)
    used = {x["id"] for x in b}
    assert not used & excluded
    # wrong endings must not come from excluded sentences either
    banned = {halves(pairs[i][0])[1] for i in excluded}
    for item in b:
        assert not set(item["arabic"]["options"]) & banned


def test_too_many_items_raises(pairs):
    with pytest.raises(ValueError):
        build_items(pairs, 10_000, seed=1)


def test_pilot_alignment_detects_a_shifted_list(pairs):
    items = build_items(pairs, 3, seed=2)
    check_pilot_alignment(pairs, items)
    with pytest.raises(ValueError):
        check_pilot_alignment(pairs[1:], items)
