from balipi.scoring import combine


def test_pmi_removes_the_pull_of_common_endings():
    # option 0 is likely anywhere; option 1 gains most from the first half
    with_start = [[-1.0, -1.0], [-1.5, -1.5], [-9.0], [-9.0]]
    without = [[-1.0, -1.0], [-6.0, -6.0], [-9.0], [-9.0]]
    picks = combine(with_start, without)
    assert picks["raw"] == 0
    assert picks["pmi"] == 1


def test_length_normalized_prefers_short_options_less():
    with_start = [[-2.0, -2.0, -2.0, -2.0], [-3.0]]
    without = [[-4.0] * 4, [-3.5]]
    picks = combine(with_start, without)
    assert picks["raw"] == 1          # -3 beats -8
    assert picks["len"] == 0          # -2 per token beats -3 per token
