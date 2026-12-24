"""FrameROVER: the frame-based combination of Hoffmeister et al. 2006, p. 538, Eq. 5 and 6.

The costs in the comments are hand arithmetic, in frames."""
from __future__ import annotations

import random
from fractions import Fraction

import pytest

from pyrover import (
    DOVER, ROVER, DOVERLap, FrameROVER, HybridSelect, Hypothesis, IntervalVote, MajoritySelect, Token,
)
from pyrover.io import read_ctm
from pyrover.cli import main


def source(*words, weight=1.0):
    """A source from `(word, first frame, end frame)`, in frames of 0.02 s (the default)."""
    return Hypothesis(tuple(Token(w, start * 0.02, end * 0.02) for w, start, end in words), weight=weight)


A = source(("the", 0, 4), ("cat", 4, 10))
B = source(("a", 0, 3), ("cat", 3, 10))
C = source(("the", 0, 4), ("hat", 4, 10))


# the [0,4): (4 - 8/3) / (1 + 0.05 * 3) = 1.1594    a [0,3): (3 - 1) / 1.1 = 1.8182
# cat [4,10): (6 - 4) / 1.25 = 1.6    cat [3,10): (7 - (1/3 + 6 * 2/3)) / 1.3 = 2.0513    hat [4,10): (6 - 2) / 1.25 = 3.2
def test_the_worked_example():
    result = FrameROVER().combine([A, B, C])
    assert result.text == "the cat"
    assert result.score == pytest.approx(-(4 / 3 / 1.15 + 2 / 1.25))
    assert result.scores == pytest.approx((-(4 / 3 / 1.15 + 1.6), -(2 / 1.1 + (8 / 3) / 1.3), -(4 / 3 / 1.15 + 3.2)))
    assert result.index is None and result.sources == (A, B, C)
    assert result.tokens == list(A.tokens)  # the tokens of the sources, with their times


def test_the_output_can_be_in_no_source():
    # x [0,4) and y [4,8) each have 2 of 3 sources
    sources = [source(("x", 0, 4), ("q", 4, 8)), source(("x", 0, 4), ("y", 4, 8)), source(("p", 0, 4), ("y", 4, 8))]
    assert FrameROVER()(sources) == "x y"
    sources = [source(("x", 0, 4), ("q", 4, 8), ("z", 8, 9)), source(("x", 0, 4), ("y", 4, 8), ("r", 8, 9)), source(("p", 0, 4), ("y", 4, 8), ("z", 8, 9))]
    assert FrameROVER()(sources) == "x y z"


def test_alpha_0_counts_frames_and_alpha_1_takes_the_mean_of_each_word():
    # s: one word of 10 frames, p = 0.4. t (0.35) and u (0.25): x and y of 5 frames each, u differs in the first word.
    # x: p = 0.35, y: p = 0.6
    # alpha 0: s = 6;     x y = 5 * 0.65 + 5 * 0.4 = 5.25   -> x y
    # alpha 1: s = 0.6;   x y = 0.65 + 0.4 = 1.05           -> s
    sources = [source(("s", 0, 10)), source(("x", 0, 5), ("y", 5, 10)), source(("w", 0, 5), ("y", 5, 10))]
    weights = [40, 35, 25]
    zero, one = (FrameROVER(alpha=a).combine(sources, weights) for a in (0, 1))
    assert (zero.text, one.text) == ("x y", "s")
    assert (zero.score, one.score) == (pytest.approx(-5.25), pytest.approx(-0.6))


def test_the_weights_are_the_system_priors():
    assert FrameROVER()([A, C]) == "the cat"  # 1 to 1: the first source
    assert FrameROVER().combine([A, C], weights=[1, 2]).text == "the hat"
    assert FrameROVER(weights=[1, 2]).combine([A, C]).text == "the hat"
    # cat: 6 * 2/3 / 1.25 = 3.2; hat: 6 * 1/3 / 1.25 = 1.6. The scale of the weights changes nothing
    assert FrameROVER().combine([A, C], weights=[10, 20]).scores == pytest.approx((-3.2, -1.6))


def test_a_gap_votes_for_no_word():
    # "um" has 1 of 3 sources in 4..8, the empty word has 2
    full, short = source(("a", 0, 4), ("um", 4, 8), ("b", 8, 12)), source(("a", 0, 4), ("b", 8, 12))
    assert FrameROVER()([full, short, short]) == "a b"
    assert FrameROVER()([full, full, short]) == "a um b"
    # before the first word, after the last word, and a source with no words
    assert FrameROVER()([source(("a", 0, 4), ("b", 4, 8), ("c", 8, 12)), source(("b", 4, 8)), source(("b", 4, 8))]) == "b"
    assert FrameROVER()([source(("a", 0, 4)), [], []]) == ""
    assert FrameROVER()([[], []]) == ""


def test_one_source_gives_its_own_words_back():
    words = source(("a", 3, 7), ("b", 7, 9), ("b", 9, 20), ("c", 31, 40))
    result = FrameROVER().combine([words])
    assert (result.tokens, result.score, result.scores) == (list(words.tokens), 0, (0,))


def test_each_word_keeps_one_frame_or_more():
    # all times of a, b and c round to frame 0. The words take the frames 0, 1 and 2, and d starts at 3
    short = Hypothesis((Token("a", 0.0, 0.002), Token("b", 0.002, 0.004), Token("c", 0.004, 0.008), Token("d", 0.008, 1)))
    assert FrameROVER()([short]) == "a b c d"
    assert FrameROVER()([short, short, []]) == "a b c d"
    assert FrameROVER(frame=10)([A]) == "the cat"
    zero = Hypothesis((Token("a", 1, 1), Token("b", 1, 1)))
    assert FrameROVER()([zero]) == "a b"


def test_words_of_one_source_that_overlap_share_no_frame():
    # a [0,6), b [4,10): the first word keeps the frames 4 and 5, so b is [6,10) and equals the b of the other source
    result = FrameROVER().combine([source(("a", 0, 6), ("b", 4, 10)), source(("a", 0, 6), ("b", 6, 10))])
    assert result.scores == (0, 0)


def test_a_tie_goes_to_the_first_source_from_the_start_of_the_output():
    x, y = source(("x", 0, 4), ("p", 4, 8)), source(("y", 0, 4), ("q", 4, 8))
    assert FrameROVER()([x, y]) == "x p"
    assert FrameROVER()([y, x]) == "y q"
    # a word and a gap with one vote each: the first source decides
    one = source(("x", 0, 4))
    assert FrameROVER()([one, []]) == "x"
    assert FrameROVER()([[], one]) == ""


def test_two_empty_stretches_are_cheaper_as_one_arc():
    # x p: 2 * (4 * 0.5 / 1.15) = 3.48. The gap of the empty source: 8 * 0.5 / 1.35 = 2.96
    result = FrameROVER().combine([source(("x", 0, 4), ("p", 4, 8)), []])
    assert (result.text, result.score) == ("", pytest.approx(-4 / 1.35))


# "red car", with a boundary at 0.20 s in two sources and at 0.22 s in the others
CARS = [[Token(a, 0, middle), Token(b, middle, 0.4)] for a, b, middle in (
    ("bed", "car", 0.20), ("red", "far", 0.22), ("red", "bar", 0.22), ("led", "car", 0.20))]


def test_words_of_two_sources_join_only_at_a_shared_frame():
    # frames of 0.02 s: "red" ends at frame 11 and "car" starts at frame 10, so no path has both.
    # bed car: 10 * 0.75 / 1.45 + 10 * 0.5 / 1.45 = 8.62. red far: 11 * 0.5 / 1.5 + 9 * 0.75 / 1.4 = 8.49
    assert FrameROVER()(CARS) == "red far"
    # frames of 0.05 s: both boundaries are frame 4
    assert FrameROVER(frame=0.05)(CARS) == "red car"


def test_a_word_of_every_source_can_be_lost():
    # source a in frames: give [0,12), a [12,14), cat [14,35). Source b: give [0,14), a [14,16), cat [16,35).
    # give of b has p = 0.5 in the frames 12 and 13: 1 / 1.65. cat of a has p = 0.5 in the frames 14 and 15: 1 / 2.
    # They touch at frame 14 and cost 1.11. The path of source a costs 1 / 1.05 for "a" and 1 / 2 for "cat": 1.45
    a = [Token("give", 0, 0.25), Token("a", 0.25, 0.29), Token("cat", 0.29, 0.70)]
    b = [Token("give", 0, 0.27), Token("a", 0.27, 0.31), Token("cat", 0.31, 0.70)]
    result = FrameROVER().combine([a, b])
    assert (result.text, result.score) == ("give cat", pytest.approx(-(1 / 1.65 + 1 / 2)))
    assert result.scores[0] == pytest.approx(-(1 / 1.05 + 1 / 2))
    assert FrameROVER()([a, b, a]) == "give a cat"
    # the output depends on the place of time 0
    later = [[Token(t.value, t.start + 0.01, t.end + 0.01) for t in h] for h in (a, b)]
    assert FrameROVER()(later) == "give a cat"


def test_any_number_of_sources_can_lose_a_word():
    # frames of the words: [5,6), [6,8), [3,5), [5,6), [6,7). Share of the word: 1/5 in 3 and 4, 2/5 in 5 and 6, 1/5 in 7.
    # The gap of the first source covers 3 and 4 and costs 2 * 0.2 / 1.05.
    # The gap of the third source covers 5, 6 and 7 and costs (0.4 + 0.4 + 0.2) / 1.1
    times = [(0.10, 0.12), (0.12, 0.15), (0.06, 0.10), (0.10, 0.13), (0.12, 0.13)]
    result = FrameROVER().combine([[Token("cat", start, end)] for start, end in times])
    assert (result.text, result.score) == ("", pytest.approx(-(0.4 / 1.05 + 1 / 1.1)))
    # give is [5,10), [6,7) and [4,5). In frame 4, two of three sources have no word: the gap costs 1/3 and give costs 2/3.
    # "a" of the last source is [5,16), with a share of 1/3 in 5 and 6, 2/3 in 7 to 9 and 14 to 15, and 1 in 10 to 13
    sources = [[Token("give", start, end), Token("a", end, last)] for start, end, last in (
        (0.10, 0.19, 0.32), (0.11, 0.14, 0.29), (0.08, 0.10, 0.33))]
    result = FrameROVER().combine(sources)
    assert (result.text, result.score) == ("a", pytest.approx(-(1 / 3 + (11 - 8) / 1.5)))


def test_the_output_can_hold_a_word_two_times():
    # frames: a [5,6), b [4,8), c [6,8). Share of the word: 1/3 in 4, 2/3 in 5, 6 and 7
    a, b, c = [Token("cat", 0.10, 0.13)], [Token("cat", 0.09, 0.16)], [Token("cat", 0.11, 0.15)]
    result = FrameROVER().combine([a, b, c])
    two_words = 1 / 3 + 1 / 3 + (2 - 4 / 3) / 1.05  # the gap in 4, then a, then c
    one_word = (4 - 7 / 3) / 1.15
    assert (round(two_words, 3), round(one_word, 3)) == (1.302, 1.449)
    assert (result.text, result.score, result.scores[1]) == ("cat cat", pytest.approx(-two_words), pytest.approx(-one_word))
    # with boundaries that differ by about 10 ms
    near = [[Token("w1", start, end), Token("w5", then, 0.74)] for start, end, then in (
        (0.10, 0.13, 0.56), (0.11, 0.13, 0.54), (0.09, 0.14, 0.51))]
    assert FrameROVER()(near) == "w1 w1 w5"


def test_a_time_goes_to_the_nearest_frame():
    # 0.199 / 0.02 = 9.95 and 0.201 / 0.02 = 10.05: both are frame 10, so "red" and "car" join. Rounded down, they are 9 and 10
    sources = [[Token(x, 0, middle), Token(y, middle, 0.4)] for x, y, middle in (
        ("bed", "car", 0.199), ("red", "far", 0.201), ("red", "bar", 0.201), ("led", "car", 0.199))]
    assert FrameROVER()(sources) == "red car"


def test_hybrid_select_cannot_use_the_frame_vote():
    class MyFrames(FrameROVER):
        pass

    for rover in (FrameROVER(), MyFrames(), MajoritySelect(), HybridSelect(), IntervalVote(), DOVER(), DOVERLap()):
        with pytest.raises(TypeError, match=f"{type(rover).__name__} gives no network to read the agreement from"):
            HybridSelect(rover=rover)


def test_hybrid_select_takes_a_subclass_of_rover():
    class MyVote(ROVER):
        pass

    # the first slot is 2 of 3 for "a", the second 3 of 3: a mean agreement of 5/6
    chosen = HybridSelect(rover=MyVote()).combine(["a b", "a b", "x b"])
    assert (chosen.text, chosen.score) == ("a b", pytest.approx(5 / 6))


def test_the_starts_of_the_output_can_decrease():
    sources = [
        [Token("d", 0, 0.06), Token("c", 0.06, 0.10), Token("d", 0.10, 0.22)],
        [Token("c", 0, 0.12), Token("a", 0.12, 0.22), Token("d", 0.22, 0.34)],
        [Token("b", 0, 0.12), Token("a", 0.12, 0.20), Token("c", 0.20, 0.32)],
    ]
    # frames of 0.1 s: d [0,1), c [1,2), d [2,3) in the first source, and a [1,2) in the two others
    assert [(t.value, t.start) for t in FrameROVER(frame=0.1).combine(sources).tokens] == [("d", 0), ("a", 0.12), ("d", 0.10)]


def test_a_tie_holds_when_the_float_sums_differ():
    # weights 3, 1, 3 of 7. b [0,3) of the last source: (3 - 10/7) / 1.1 = 10/7.
    # b [0,1) of source 1, c [1,2) and the gap [2,3) of source 0: 3/7 + 4/7 + 3/7 = 10/7. The earlier source wins
    sources = [source(("c", 1, 2)), source(("b", 0, 1)), source(("b", 0, 3))]
    assert FrameROVER().combine(sources, weights=[3, 1, 3]).text == "b c"


def test_a_small_difference_is_not_a_tie():
    # the costs differ by 1 part in 100,000, and the first source loses
    assert FrameROVER().combine([source(("x", 0, 4)), source(("y", 0, 4))], weights=[100_000, 100_001]).text == "y"


def test_the_detokenizer_and_the_name_of_the_output():
    result = FrameROVER(detokenizer="-".join).combine([A, B, C])
    assert (result.text, result.hypothesis.source) == ("the-cat", "vote")


@pytest.mark.parametrize("kwargs", [
    {"alpha": -0.1}, {"alpha": 1.1}, {"alpha": float("nan")}, {"frame": 0}, {"frame": -1}, {"frame": float("inf")},
    {"frame": "0.1"},
])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        FrameROVER(**kwargs)


def test_bad_sources():
    with pytest.raises(ValueError, match=r"source 1, token 0 \('a'\) has no times"):
        FrameROVER()([A, "a b"])
    with pytest.raises(ValueError, match=r"source 0, token 1 \('b'\) has no times"):
        FrameROVER()([[Token("a", 0, 1), Token("b", 1)]])
    with pytest.raises(ValueError, match=r"source 0, token 0 \('a'\) ends before it starts"):
        FrameROVER()([[Token("a", 2, 1)]])
    with pytest.raises(ValueError, match=r"source 0, token 1 \('b'\) starts before the token in front of it"):
        FrameROVER()([[Token("a", 2, 3), Token("b", 1, 2)]])
    with pytest.raises(ValueError, match="no source to choose from"):
        FrameROVER()([])


# --- the search against the enumeration of every path, with exact fractions -----------------------


def frame_words(words, first, last):
    """The word of each frame of one source, None in a gap."""
    return [next((w for w, start, end in words if start <= t < end), None) for t in range(first, last)]


def every_path(words_of, first, last):
    """Every path from `first` to `last` over the words, the gaps of each source and the stretches between neighbouring boundaries."""
    bounds = sorted({b for words in words_of for _, start, end in words for b in (start, end)})
    arcs = {(None, a, b) for a, b in zip(bounds, bounds[1:])}
    for words in words_of:
        arcs |= set(words)
        edges = [first] + [x for _, start, end in words for x in (start, end)] + [last]
        arcs |= {(None, a, b) for a, b in zip(edges[::2], edges[1::2]) if a < b}
    paths, open_paths = [], [((), first)]
    while open_paths:
        path, at = open_paths.pop()
        if at == last:
            paths.append(path)
        open_paths += [((*path, arc), arc[2]) for arc in arcs if arc[1] == at]
    return paths


def equation_5(path, frames, weights, first, alpha):
    cost = Fraction(0)
    for word, start, end in path:
        wrong = sum(
            1 - Fraction(sum(w for w, words in zip(weights, frames) if words[t - first] == word), sum(weights)) for t in range(start, end)
        )
        cost += wrong / (1 + alpha * (end - start - 1))
    return cost


def small_case(rng):
    words_of = []
    for _ in range(rng.randint(1, 4)):
        words, t = [], 0
        for _ in range(rng.randint(0, 4)):
            start = t + rng.choice([0, 0, 0, 1, 2])
            t = start + rng.randint(1, 4)
            words.append((rng.choice("abc"), start, t))
        words_of.append(words)
    return words_of, [rng.randint(1, 3) for _ in words_of]


@pytest.mark.parametrize("cases", [80, pytest.param(300, marks=pytest.mark.slow)])
def test_the_search_finds_the_cheapest_of_all_paths(cases):
    rng = random.Random(0)
    unique = 0
    for _ in range(cases):
        words_of, weights = small_case(rng)
        alpha = Fraction(rng.choice([0, 1, 2, 10, 20]), 20)
        result = FrameROVER(alpha=float(alpha)).combine([source(*words) for words in words_of], weights)
        times = [x for words in words_of for _, start, end in words for x in (start, end)]
        if not times:
            assert result.text == "" and result.score == 0
            continue
        first, last = min(times), max(times)
        frames = [frame_words(words, first, last) for words in words_of]
        costs = {path: equation_5(path, frames, weights, first, alpha) for path in every_path(words_of, first, last)}
        cheapest = min(costs.values())
        assert result.score == pytest.approx(-float(cheapest), abs=1e-9)
        texts = {" ".join(w for w, _, _ in path if w is not None) for path, cost in costs.items() if cost == cheapest}
        assert result.text in texts
        unique += len(texts) == 1
        assert result.score >= max(result.scores) - 1e-9
    assert unique > cases / 2  # in most cases the text itself is checked


# --- the package and the command line -------------------------------------------------------------


def test_the_command_line_reads_ctm(tmp_path, capsys):
    paths = []
    for name, h in zip("abc", (A, B, C)):
        paths.append(str(tmp_path / f"{name}.ctm"))
        (tmp_path / f"{name}.ctm").write_text("".join(f"m1 1 {t.start:.2f} {t.end - t.start:.2f} {t.value}\n" for t in h.tokens))
    out = str(tmp_path / "out.ctm")
    assert main(["combine", "--class", "FrameROVER", "--param", "frame=0.05", "--format", "ctm", "--output", out, *paths]) == 0
    assert [t.value for t in read_ctm(out)["m1", "1"].tokens] == ["the", "cat"]
    assert main(["combine", "--class", "FrameROVER", "--format", "ctm", "--weights", "1,1,3", *paths]) == 0
    assert capsys.readouterr().out == "m1 1 0.000 0.080 the\nm1 1 0.080 0.120 hat\n"


# The symmetric errors of the thesis (hoffmeister2011, section 4.2.2, pp. 55 and 56)

LONG = source(("a", 0, 2))
HALVES = source(("b", 0, 1), ("c", 1, 2))


@pytest.mark.parametrize("options, long, halves", [
    # Figure 4.1 a (p. 55), normalised by the output: "a" against "b c" costs 1, and "b c" against "a" costs 2
    ({"error": "path", "gamma": 1}, 1, 2),
    # Figure 4.1 b, normalised by the source: the costs change places
    ({"error": "path", "gamma": 0}, 2, 1),
    # the mean of the two is symmetric
    ({"error": "path"}, 1.5, 1.5),
    # Eq. 4.4: each of the two pairs has 2 different frames, divided by the length 1 of the shorter arc
    ({"error": "arc"}, 4, 4),
])
def test_the_bias_of_figure_4_1(options, long, halves):
    # each source has the weight 1/2, and costs nothing against itself
    assert FrameROVER(**options).combine([LONG, HALVES]).scores == pytest.approx((-long / 2, -halves / 2))


def test_the_worked_example_with_the_path_error():
    # Against A, B and C, with the output A = the [0,4) cat [4,10).
    # by the output: the: (4 - 8/3)/4 = 1/3. cat: (6 - 4)/6 = 1/3.
    # by the sources: A 0. B: a 1, cat (7 - 6)/7 = 1/7. C: the 0, hat 1. The mean is (8/7 + 1)/3 = 5/7.
    result = FrameROVER(error="path").combine([A, B, C])
    assert result.text == "the cat"
    assert result.score == pytest.approx(-(2 / 3 + 5 / 7) / 2)
    assert result.scores[0] == pytest.approx(result.score)


def test_the_worked_example_with_the_arc_error():
    # Only the arcs that overlap count. the: A 0; B: a 4/3, cat 10/4; C 0. cat: A 0; B: cat (7 - 6)/6; C: hat 6/6.
    assert FrameROVER(error="arc").combine([A, B, C]).scores[0] == pytest.approx(-(4 / 3 + 5 / 2 + 1 / 6 + 1) / 3)


def test_gamma_sets_the_bias_to_deletions():
    # Two words of 2 frames against a gap of 4 frames, with 1/2 for each.
    # hyp: the words cost 2 * 1 / 1.05 = 1.90, and the gap costs 2 / 1.15 = 1.74.
    # path: by the output, the words cost 1 and the gap 1/2. By the sources, the words cost 1/2 and the gap 1.
    # So the words cost less for gamma below 1/2, and the gap for gamma above it.
    sources = [source(("x", 0, 2), ("y", 2, 4), ("end", 4, 8)), source(("end", 4, 8))]
    assert FrameROVER()(sources) == "end"
    assert FrameROVER(error="path", gamma=0.4)(sources) == "x y end"
    assert FrameROVER(error="path", gamma=0.6)(sources) == "end"


def oracle(path, sources, weights, error, gamma):
    """The expected error of a path of `(word, start, end)` arcs from the definitions, with exact fractions."""
    def frames(arc):
        return {(t, arc[0]) for t in range(arc[1], arc[2])}

    def wrong(arcs, others):
        there = set().union(*map(frames, others))
        return sum(Fraction(len(frames(arc) - there), arc[2] - arc[1]) for arc in arcs)

    cost = Fraction(0)
    for source_arcs, weight in zip(sources, weights):
        if error == "path":
            value = gamma * wrong(path, source_arcs) + (1 - gamma) * wrong(source_arcs, path)
        else:
            value = sum(
                Fraction(max(a[2], b[2]) - min(a[1], b[1]) - len(frames(a) & frames(b)), min(a[2] - a[1], b[2] - b[1]))
                for a in path for b in source_arcs if a[1] < b[2] and b[1] < a[2]
            )
        cost += Fraction(weight, sum(weights)) * value
    return cost


def paths_from(start, end, arcs):
    if start == end:
        yield []
    for arc in arcs:
        if arc[1] == start:
            for rest in paths_from(arc[2], end, arcs):
                yield [arc, *rest]


@pytest.mark.parametrize("error, gamma", [("path", Fraction(1, 2)), ("path", Fraction(1, 5)), ("arc", None)])
def test_the_best_path_is_the_best_of_all_paths(error, gamma):
    rng = random.Random(4)
    for _ in range(40):
        end = 8
        sources = []
        for _ in range(rng.randint(1, 3)):
            cuts = [0, *sorted(rng.sample(range(1, end), 3)), end]
            words = [rng.choice(["x", "y", None]) for _ in cuts[1:]]
            words[0] = words[-1] = "z"
            sources.append([(w, a, b) for w, a, b in zip(words, cuts, cuts[1:])])
        for arcs in sources:  # one gap is one arc
            k = 1
            while k < len(arcs):
                if arcs[k][0] is None and arcs[k - 1][0] is None:
                    arcs[k - 1:k + 1] = [(None, arcs[k - 1][1], arcs[k][2])]
                else:
                    k += 1
        weights = [rng.randint(1, 3) for _ in sources]
        bounds = sorted({t for arcs in sources for arc in arcs for t in arc[1:]})
        arcs = {arc for s in sources for arc in s} | {(None, a, b) for a, b in zip(bounds, bounds[1:])}
        best = min(oracle(path, sources, weights, error, gamma) for path in paths_from(0, end, arcs))
        options = {} if gamma is None else {"gamma": float(gamma)}
        result = FrameROVER(error=error, **options).combine(
            [source(*(arc for arc in s if arc[0] is not None)) for s in sources], weights
        )
        assert result.score == pytest.approx(-float(best), abs=1e-9)
        assert result.scores == pytest.approx([-float(oracle(s, sources, weights, error, gamma)) for s in sources], abs=1e-9)


def test_the_options_of_the_error():
    assert FrameROVER(error="hyp").combine([A, B, C]).scores == FrameROVER().combine([A, B, C]).scores
    assert FrameROVER(error="path")([[], []]) == ""
    with pytest.raises(ValueError, match="unknown error 'ref'; allowed: hyp, path, arc"):
        FrameROVER(error="ref")
    with pytest.raises(ValueError, match=r"gamma must be a number in \[0, 1\], got 2"):
        FrameROVER(error="path", gamma=2)
    with pytest.raises(TypeError, match="alpha needs error='hyp'"):
        FrameROVER(alpha=0.1, error="path")
    with pytest.raises(TypeError, match="gamma needs error='path'"):
        FrameROVER(gamma=0.1)
