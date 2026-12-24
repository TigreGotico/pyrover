from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

import hook_cases
from helpers import assert_prints_its_comments, docs_section, fenced
from pyrover import ROVER, Abstain, ArpaLM, LMNetworkROVER, LMROVER, LMSearchROVER, ProgressiveAligner, describe
from pyrover.reliability import ReliabilityVoter
from pyrover.splitmerge import SplitMergeCost
from pyrover.voting import ConfidenceVoter, FrequencyVoter, MinRiskVoter
from pyrover.rover import ROVER as RoverClass

ROOT = Path(__file__).resolve().parent.parent

# --- ARPA models -------------------------------------------------------------------------------

BIGRAM = """\
\\data\\
ngram 1=6
ngram 2=5

\\1-grams:
-99 <s> -0.3
-99 </s>
-1.0 the -0.2
-1.2 cat -0.4
-1.5 sat
-1.8 mat -0.1

\\2-grams:
-0.5 <s> the
-0.4 the cat
-0.6 cat sat
-0.3 sat </s>
-0.7 the mat

\\end\\
"""

WITH_UNK = BIGRAM.replace("ngram 1=6", "ngram 1=7").replace("-1.8 mat -0.1", "-1.8 mat -0.1\n-2.0 <unk>")

TRIGRAM = """\
\\data\\
ngram 1=4
ngram 2=3
ngram 3=2

\\1-grams:
-99 <s> -0.3
-1.0 </s>
-1.0 a -0.2
-1.2 b

\\2-grams:
-0.4 <s> a -0.1
-0.5 a b -0.15
-0.3 b </s>

\\3-grams:
-0.2 <s> a b
-0.1 a b </s>

\\end\\
"""


def parse(text, **kwargs):
    return ArpaLM.parse(text.splitlines(), **kwargs)


def test_arpa_order_and_markers():
    lm = parse(BIGRAM)
    assert (lm.order, lm.bos, lm.eos) == (2, "<s>", "</s>")
    assert parse(TRIGRAM).order == 3


def test_arpa_listed_bigram_is_its_listed_value():
    lm = parse(BIGRAM)
    assert lm.logprob(("<s>",), "the") == -0.5  # listed
    assert lm.logprob(("the",), "cat") == -0.4
    assert lm.logprob(("sat",), "</s>") == -0.3


def test_arpa_backoff_adds_the_weight_of_the_context_to_the_unigram():
    # (the, sat) is not listed: bow(the) + P(sat) = -0.2 + -1.5
    assert parse(BIGRAM).logprob(("the",), "sat") == pytest.approx(-1.7)


def test_arpa_backoff_from_a_context_that_has_no_weight_uses_zero():
    lm = parse(BIGRAM)
    assert lm.logprob(("sat",), "the") == pytest.approx(-1.0)  # sat has no bow: 0 + P(the)
    assert lm.logprob(("dog",), "cat") == pytest.approx(-1.2)  # dog is not a unigram: 0 + P(cat)


def test_arpa_unknown_word_without_unk_takes_the_constructor_value():
    lm = parse(BIGRAM)
    assert lm.logprob(("the",), "dog") == pytest.approx(-0.2 - 99.0)  # bow(the) + -99
    assert parse(BIGRAM, unk_logprob=-50.0).logprob(("sat",), "dog") == pytest.approx(-50.0)


def test_arpa_unknown_word_with_unk_takes_the_value_of_unk():
    lm = parse(WITH_UNK, unk_logprob=-50.0)
    assert lm.logprob(("the",), "dog") == pytest.approx(-0.2 - 2.0)
    assert lm.logprob(("sat",), "dog") == pytest.approx(-2.0)


def test_arpa_trigram_listed_and_backed_off():
    lm = parse(TRIGRAM)
    assert lm.logprob(("<s>", "a"), "b") == -0.2  # listed
    assert lm.logprob(("a", "b"), "</s>") == -0.1
    assert lm.logprob(("<s>",), "a") == -0.4  # a short context at the start
    # (a, b, a) not listed: bow(a b) + [ (b, a) not listed: bow(b) = 0 + P(a) ] = -0.15 + -1.0
    assert lm.logprob(("a", "b"), "a") == pytest.approx(-1.15)


def test_arpa_fields_split_on_any_white_space():
    lm = parse(BIGRAM.replace("-0.4 the cat", "-0.4\tthe   cat"))
    assert lm.logprob(("the",), "cat") == -0.4


def test_arpa_count_mismatch_raises():
    with pytest.raises(ValueError, match="ngram 2=6"):
        parse(BIGRAM.replace("ngram 2=5", "ngram 2=6"))
    with pytest.raises(ValueError, match="ngram 1"):
        parse(BIGRAM.replace("-1.8 mat -0.1\n", ""))  # a truncated file


def line_of(text, needle):
    return [i for i, line in enumerate(text.splitlines(), 1) if needle in line][0]


@pytest.mark.parametrize(
    "old, new",
    [
        ("-0.4 the cat", "-0.4 the"),  # too few words
        ("-0.4 the cat", "-0.4 the cat cat"),  # a word where the weight should be: not a number
        ("-0.4 the cat", "x the cat"),  # the probability is not a number
        ("-1.2 cat -0.4", "-1.2 cat bad"),
    ],
)
def test_arpa_malformed_line_raises_with_its_number(old, new):
    text = BIGRAM.replace(old, new)
    n = line_of(text, new)
    with pytest.raises(ValueError, match=f"line {n}\\b"):
        parse(text)


def test_arpa_entry_outside_a_section_and_a_missing_header_raise():
    with pytest.raises(ValueError, match="line 2: expected"):
        parse("\\data\\\n-0.5 the\n" + BIGRAM)
    with pytest.raises(ValueError):
        parse("")


def test_arpa_read_a_file(tmp_path):
    path = tmp_path / "m.arpa"
    path.write_text(BIGRAM, encoding="utf-8")
    assert ArpaLM.read(path).logprob(("the",), "cat") == -0.4


def test_describe_of_an_arpa_model_does_not_list_its_tables():
    settings = describe(parse(BIGRAM))["settings"]
    assert settings == {"order": 2, "bos": "<s>", "eos": "</s>", "unk_logprob": -99.0}


# --- hand language models ---------------------------------------------------------------------


class TableLM:
    """Log10 probabilities of (context + value) from a dict; `default` for every other n-gram."""

    bos, eos = "<s>", "</s>"

    def __init__(self, order, table, default=-3.0):
        self.order, self.table, self.default, self.calls = order, table, default, 0

    def logprob(self, context, value):
        self.calls += 1
        return self.table.get((*context, value), self.default)


def random_lm(rng, order):
    """A full table over 'abcd': every context of 0 to order-1 words, `<s>` first."""
    table = {}
    values = [*"abcd", "</s>"]
    for n in range(order):
        for body in itertools.product("abcd", repeat=max(n - 1, 0)):
            for ctx in ([("<s>", *body)] if n else [()]) + ([body] if n > 1 else []):
                for v in values:
                    table[(*ctx, v)] = -rng.uniform(0.05, 3.0)
    return TableLM(order, table)


# the figure 2 case of Schwenk and Gauvain 2000, with invented words: three ties and one minority word
FIGURE = [
    "I want do no loan this evening",
    "I want do no home this evening",
    "I want do loan this evening",
    "I want to go loan this evening",
    "I want to go home this evening",
    "I want to home his evening",
]
BIGRAMS = {
    ("<s>", "I"): -0.1, ("I", "want"): -0.1, ("want", "to"): -0.2, ("want", "do"): -1.0,
    ("to", "go"): -0.2, ("to", "home"): -1.5, ("do", "no"): -0.4, ("do", "loan"): -2.0,
    ("go", "home"): -0.2, ("go", "loan"): -2.0, ("no", "home"): -2.0, ("no", "loan"): -0.5,
    ("home", "this"): -0.3, ("loan", "this"): -0.3, ("home", "his"): -0.1, ("loan", "his"): -0.1,
    ("this", "evening"): -0.5, ("his", "evening"): -0.2, ("evening", "</s>"): -0.1,
}


def figure_lm():
    return TableLM(2, BIGRAMS)


def test_figure_case_vote_has_three_ties_and_a_minority():
    result = ROVER().combine(FIGURE)
    assert result.text == "I want do no loan this evening"
    assert [d.index for d in result.decisions if "tie" in d.flags] == [2, 3, 4]
    assert result.decisions[5].candidates[1].key == "his"


def test_lmrover_chooses_among_the_tied_words_only():
    # best path by hand: -(0.1 + 0.1 + 0.2 + 0.2 + 0.2 + 0.3 + 0.5 + 0.1) = -1.7;
    # "do no loan this" costs 3.0, "to home this" (null) 2.8, "his" is not tied so it is not an option
    result = LMROVER(figure_lm()).combine(FIGURE)
    assert result.text == "I want to go home this evening"
    flags = [sorted(d.flags) for d in result.decisions]
    assert flags == [[], [], ["lm_choice", "tie"], ["lm_choice", "tie"], ["lm_choice", "tie"], [], []]


def test_untied_slots_keep_the_vote_winner_and_candidates_keep_the_vote_rank():
    plain = ROVER().combine(FIGURE)
    result = LMROVER(figure_lm()).combine(FIGURE)
    for a, b in zip(plain.decisions, result.decisions):
        assert [c.key for c in a.candidates] == [c.key for c in b.candidates]
        assert (a.score, a.margin, a.cells) == (b.score, b.margin, b.cells)
        if "tie" not in a.flags:
            assert a.key == b.key and a.tokens == b.tokens
    chosen = result.decisions[3]
    assert chosen.key == "go" and chosen.score == chosen.candidates[2].score  # the third of the rank


def test_the_network_search_picks_a_minority_word_that_lmrover_does_not_pick():
    # "his" is the minority word of slot 5; with it the path costs 1.2 against 1.7
    result = LMNetworkROVER(figure_lm()).combine(FIGURE)
    assert result.text == "I want to go home his evening"
    assert "lm_choice" in result.decisions[5].flags and "tie" not in result.decisions[5].flags
    assert LMROVER(figure_lm()).combine(FIGURE).decisions[5].key == "this"


SEARCH = ["a x", "a x", "a y"]
SEARCH_LM = {("<s>", "a"): -1.0, ("a", "x"): -1.3, ("a", "y"): -0.5, ("x", "</s>"): -0.2, ("y", "</s>"): -0.2}


def search_text(weight):
    return LMSearchROVER(TableLM(2, SEARCH_LM), lm_weight=weight).combine(SEARCH).text


def test_the_search_with_weight_zero_is_the_vote_and_with_a_large_weight_is_the_network_search():
    assert ROVER()(SEARCH) == "a x"
    assert search_text(0.0) == "a x"
    assert search_text(100.0) == LMNetworkROVER(TableLM(2, SEARCH_LM)).combine(SEARCH).text == "a y"


def test_the_search_in_between_by_hand():
    # x: w * (-1.0 - 1.3 - 0.2) + log10(2/3);  y: w * (-1.0 - 0.5 - 0.2) + log10(1/3)
    # w = 0.3: x -0.92609, y -0.98712 -> x;  w = 0.5: x -1.42609, y -1.32712 -> y; they are equal at w = 0.3763
    assert search_text(0.3) == "a x"
    assert search_text(0.5) == "a y"
    assert search_text(0.37) == "a x" and search_text(0.38) == "a y"


def test_the_search_with_vote_scores_raises_on_a_score_of_zero_or_less():
    with pytest.raises(ValueError, match="LMSearchROVER needs a vote score above 0"):
        LMSearchROVER(TableLM(2, SEARCH_LM), voter=MinRiskVoter()).combine(SEARCH)
    LMROVER(TableLM(2, SEARCH_LM), voter=MinRiskVoter()).combine(SEARCH)  # fine without the vote scores
    LMNetworkROVER(TableLM(2, SEARCH_LM), voter=MinRiskVoter()).combine(SEARCH)


NULLS = {("<s>", "a"): -0.5, ("a", "b"): -1.5, ("b", "</s>"): -0.5, ("a", "</s>"): -1.0}


def test_null_penalty_moves_the_choice_from_the_null_to_the_word():
    # ["a b", "a"]: slot 2 ties between b and the null.
    # null: -0.5 - 1.0 - penalty = -1.5 - penalty;  b: -0.5 - 1.5 - 0.5 = -2.5
    # penalty 0: null (-1.5);  penalty 2: null -3.5, so b
    zero = LMROVER(TableLM(2, NULLS), null_penalty=0.0).combine(["a b", "a"])
    two = LMROVER(TableLM(2, NULLS), null_penalty=2.0).combine(["a b", "a"])
    assert (zero.text, two.text) == ("a", "a b")


# --- the search ---------------------------------------------------------------------------------


CLASSES = (LMROVER, LMNetworkROVER, LMSearchROVER)


def build(cls, lm, weight, **kwargs):
    return cls(lm, lm_weight=weight, **kwargs) if cls is LMSearchROVER else cls(lm, **kwargs)


def options_of(decision, cls):
    if cls is not LMROVER:
        return decision.candidates
    top = decision.candidates[0].score
    return [c for c in decision.candidates if c.score == top]


def path_score(lm, keys, scores, cls, pen, weight):
    """The score of a path by the definition: sum of log10 P of the values, P(eos), minus the null penalties."""
    history = [lm.bos]
    total = 0.0
    for key in keys:
        if key is None:
            total -= pen
            continue
        for v in key if isinstance(key, tuple) else (key,):
            context = tuple(history[max(0, len(history) - (lm.order - 1)):]) if lm.order > 1 else ()
            total += lm.logprob(context, v)
            history.append(v)
    context = tuple(history[max(0, len(history) - (lm.order - 1)):]) if lm.order > 1 else ()
    total += lm.logprob(context, lm.eos)
    if cls is LMSearchROVER:
        return weight * total + sum(math.log10(s) for s in scores)
    return total


def brute_best(lm, result, cls, pen, weight):
    best = -math.inf
    for choice in itertools.product(*[options_of(d, cls) for d in result.decisions]):
        best = max(best, path_score(lm, [c.key for c in choice], [c.score for c in choice], cls, pen, weight))
    return best


def random_network_case(rng, limit=4000):
    while True:
        sources = [
            " ".join(rng.choice("abc") for _ in range(rng.randint(0, 5))) for _ in range(rng.randint(2, 4))
        ]
        result = ROVER().combine(sources)
        size = math.prod(len(d.candidates) for d in result.decisions)
        if size <= limit and result.decisions:
            return sources, result


def test_viterbi_equals_brute_force_on_300_random_networks_for_every_class():
    rng = random.Random(11)
    checked = 0
    for i in range(300):
        sources, result = random_network_case(rng)
        lm = random_lm(rng, 2 + i % 2)
        pen, weight = rng.choice([0.0, 0.5, 2.0]), rng.choice([0.5, 3.0])
        for cls in CLASSES:
            engine = build(cls, lm, weight, null_penalty=pen)
            got = engine.combine(sources)
            keys = [d.key for d in got.decisions]
            scores = [next(c.score for c in d.candidates if c.key == d.key) for d in got.decisions]
            assert path_score(lm, keys, scores, cls, pen, weight) == pytest.approx(
                brute_best(lm, result, cls, pen, weight), abs=1e-9
            ), (sources, cls)
            assert all(k in [c.key for c in options_of(d, cls)] for k, d in zip(keys, result.decisions))
            checked += 1
    assert checked == 900


def test_beam_one_is_the_greedy_path_on_50_cases():
    rng = random.Random(5)
    for i in range(50):
        sources, result = random_network_case(rng)
        lm = random_lm(rng, 2 + i % 2)
        cls = CLASSES[i % 3]
        pen, weight = rng.choice([0.0, 0.5, 2.0]), rng.choice([0.5, 3.0])
        history = [lm.bos]
        greedy = []
        for d in result.decisions:
            best = None
            for c in options_of(d, cls):
                context = tuple(history[max(0, len(history) - (lm.order - 1)):])
                vals = () if c.key is None else (c.key,)
                step = -pen
                h = list(history)
                if vals:
                    step = 0.0
                    for v in vals:
                        step += lm.logprob(tuple(h[max(0, len(h) - (lm.order - 1)):]), v)
                        h.append(v)
                if cls is LMSearchROVER:
                    step = weight * step + math.log10(c.score)
                if best is None or step > best[0]:
                    best = step, c, h
            greedy.append(best[1].key)
            history = best[2] if best[1].key is not None else history
        got = build(cls, lm, weight, null_penalty=pen, beam=1).combine(sources)
        assert [d.key for d in got.decisions] == greedy, (sources, cls)


def test_a_wide_beam_is_the_exact_search():
    rng = random.Random(9)
    for i in range(40):
        sources, _ = random_network_case(rng)
        lm = random_lm(rng, 2)
        assert (
            LMNetworkROVER(lm, beam=1000).combine(sources).text == LMNetworkROVER(lm).combine(sources).text
        )


def test_a_path_replaces_another_only_when_its_score_is_strictly_higher():
    # every n-gram has log probability 0: all paths tie, so the vote winners stay (options in vote rank)
    result = LMNetworkROVER(TableLM(2, {}, default=0.0)).combine(FIGURE)
    assert result.text == ROVER().combine(FIGURE).text
    assert not any("lm_choice" in d.flags for d in result.decisions)


def test_a_network_with_one_option_in_every_slot_never_calls_the_model():
    lm = TableLM(2, BIGRAMS)
    assert LMNetworkROVER(lm).combine(["I want", "I want"]).text == "I want"
    assert lm.calls == 0
    LMROVER(lm).combine(FIGURE)
    assert lm.calls > 0


def test_values_of_a_tuple_key_are_scored_in_order():
    seen = []

    class Recording(TableLM):
        def logprob(self, context, value):
            seen.append((context, value))
            return super().logprob(context, value)

    # the slot holds the word "xy" and the pair ("x", "y"); the model prefers the pair
    table = {("<s>", "x"): -0.1, ("x", "y"): -0.1, ("y", "</s>"): -0.1, ("<s>", "xy"): -2.0, ("xy", "</s>"): -2.0}
    aligner = ProgressiveAligner(cost=SplitMergeCost(0.25), boundary="unit")
    result = LMROVER(Recording(2, table), aligner=aligner).combine(["xy", "x y"])
    assert [t.value for t in result.tokens] == ["x", "y"]
    assert (("<s>",), "x") in seen and (("x",), "y") in seen and (("y",), "</s>") in seen


@pytest.mark.parametrize(
    "kwargs",
    [
        {"null_penalty": float("nan")},
        {"null_penalty": math.inf},
        {"null_penalty": True},
        {"beam": 0},
        {"beam": 1.5},
        {"beam": True},
    ],
)
def test_bad_options_raise(kwargs):
    for cls in CLASSES:
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            cls(TableLM(2, {}), **kwargs)


@pytest.mark.parametrize("weight", [float("nan"), -math.inf, True])
def test_a_bad_lm_weight_raises(weight):
    with pytest.raises(ValueError, match="lm_weight"):
        LMSearchROVER(TableLM(2, {}), lm_weight=weight)


def test_good_options_and_voters_are_accepted():
    LMSearchROVER(TableLM(2, {}), beam=None, null_penalty=-1.0, lm_weight=0.0)
    for cls in (LMROVER, LMNetworkROVER):
        with pytest.raises(TypeError, match="lm_weight"):
            cls(TableLM(2, {}), lm_weight=1.0)
    result = LMROVER(figure_lm(), voter=ConfidenceVoter(alpha=1.0)).combine(FIGURE)
    assert result.text == "I want to go home this evening"


def test_lm_choice_flag_is_dropped_when_a_policy_replaces_the_decision():
    result = LMROVER(figure_lm(), policies=[Abstain()]).combine(FIGURE)
    for d in result.decisions[2:5]:
        assert "abstained" in d.flags and "lm_choice" not in d.flags


def test_the_example_of_the_docs_runs_as_written():
    assert_prints_its_comments(fenced(docs_section("algorithms/LMROVER.md", "Example"))[0])
    page = docs_section("algorithms/LMROVER.md", "A longer example")
    namespace = {}
    exec(page.split("```python\n")[1].split("```")[0], namespace)
    lm = namespace["lm"]
    assert namespace["sources"] == ["I want do go", "I want to go"]
    assert ROVER()(namespace["sources"]) == "I want do go"
    assert LMROVER(lm)(namespace["sources"]) == "I want to go"
    # by hand: -0.2 - 0.2 - 0.3 - 0.4 - 0.3 = -1.4 and -0.2 - 0.2 - 1.2 - 1.5 - 0.3 = -3.4
    def total(words):
        context, sum_ = ("<s>",), 0.0
        for w in [*words, "</s>"]:
            sum_ += lm.logprob(context, w)
            context = (w,)
        return sum_

    assert total(["I", "want", "to", "go"]) == pytest.approx(-1.4)
    assert total(["I", "want", "do", "go"]) == pytest.approx(-3.4)




def test_the_hook_default_is_the_vote_winner_and_a_subclass_can_choose():
    class Last(RoverClass):
        def _choose(self, ranked_by_slot, network):
            return [r[-1] for r in ranked_by_slot]

    class LastWithLM(LMROVER):
        _choose = Last._choose

    assert Last()(FIGURE) == "I want to go home his evening"
    # the vote ranks b first (2 of 3), and the class takes a
    assert [d.flags for d in Last().combine(["b", "b", "a"]).decisions] == [{"class_choice"}]
    assert [d.flags for d in LastWithLM(ArpaLM.parse(BIGRAM.splitlines())).combine(["b", "b", "a"]).decisions] == [{"lm_choice"}]


# --- the hook leaves the other classes alone ---------------------------------------------------


def test_hook_gives_the_output_of_origin_dev_on_200_cases():
    stored = json.loads((ROOT / "tests" / "data" / "hook_origin_dev.json").read_text())
    assert sorted(stored) == sorted(hook_cases.NAMES)
    for name in hook_cases.NAMES:
        assert len(stored[name]) == 200
        for i in range(200):
            result = hook_cases.run(name, hook_cases.make_case(i))
            assert result.pop("lost_words") == []  # the stored records have no such field, and no policy runs
            if name == "ConfusionNetworkCombination":  # the stored records have the source weight as the support
                for candidate in (c for d in result["decisions"] for c in d["candidates"]):
                    candidate["vote_weight"] = candidate["weight"]
            record = json.dumps(result, sort_keys=True)
            assert hashlib.sha256(record.encode()).hexdigest()[:16] == stored[name][i], (name, i)


def test_lmrover_never_changes_a_slot_without_a_tie_on_500_random_cases():
    rng = random.Random(3)
    untied = 0
    for i in range(500):
        sources = [
            " ".join(rng.choice("abcd") for _ in range(rng.randint(0, 9))) for _ in range(rng.randint(2, 5))
        ]
        lm = random_lm(rng, 2)
        plain = ROVER().combine(sources)
        got = LMROVER(lm).combine(sources)
        assert len(plain.decisions) == len(got.decisions)
        for a, b in zip(plain.decisions, got.decisions):
            assert a.flags - {"lm_choice"} == b.flags - {"lm_choice"}
            if "tie" not in a.flags:
                assert (a.key, a.tokens, a.flags) == (b.key, b.tokens, b.flags)
                untied += 1
            else:
                assert b.key in [c.key for c in a.candidates if c.score == a.candidates[0].score]
            assert ("lm_choice" in b.flags) == (b.key != a.key)
    assert untied > 500


SCRIPT = """
import random, sys
sys.path.insert(0, %r)
from test_lm import FIGURE, figure_lm, random_lm
from pyrover import LMNetworkROVER, LMROVER, LMSearchROVER
for cls, kwargs in ((LMROVER, {}), (LMNetworkROVER, {}), (LMSearchROVER, {"lm_weight": 0.7})):
    for beam in (None, 1):
        r = cls(figure_lm(), beam=beam, null_penalty=0.3, **kwargs).combine(FIGURE)
        print(r.text, [(d.key, d.score, sorted(d.flags)) for d in r.decisions])
rng = random.Random(2)
for _ in range(30):
    src = [" ".join(rng.choice("abc") for _ in range(rng.randint(0, 8))) for _ in range(4)]
    print(LMNetworkROVER(random_lm(rng, 3)).combine(src).text)
"""


def test_output_does_not_depend_on_the_hash_seed():
    outputs = []
    for seed in (0, 1):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
        run = subprocess.run(
            [sys.executable, "-c", SCRIPT % str(Path(__file__).parent)],
            capture_output=True, text=True, env=env, cwd=ROOT, check=True,
        )
        outputs.append(run.stdout)
    assert outputs[0] == outputs[1] and len(outputs[0].splitlines()) == 36


# the example model of the CMUSphinx page on the ARPA format
SPHINX = r"""\data\
ngram 1=7
ngram 2=7

\1-grams:
-1.0000 <unk> -0.2553
-98.9366 <s> -0.3064
-1.0000 </s> 0.0000
-0.6990 wood -0.2553
-0.6990 cindy -0.2553
-0.6990 pittsburgh -0.2553
-0.6990 jean -0.1973

\2-grams:
-0.2553 <unk> wood
-0.2553 <s> <unk>
-0.2553 wood pittsburgh
-0.2553 cindy jean
-0.2553 pittsburgh cindy
-0.5563 jean </s>
-0.5563 jean wood

\end\
"""


def test_arpa_a_word_that_is_not_listed_is_unk_in_the_history_too():
    lm = parse(SPHINX)
    assert lm.logprob(("oak",), "wood") == pytest.approx(-0.2553)  # the bigram "<unk> wood"
    assert lm.logprob(("<s>",), "oak") == pytest.approx(-0.2553)  # the bigram "<s> <unk>"
    assert lm.logprob(("oak",), "jean") == pytest.approx(-0.2553 - 0.6990)  # the back-off weight of <unk>
    assert lm.logprob(("oak",), "elm") == pytest.approx(-0.2553 - 1.0)


def test_arpa_a_history_that_is_not_listed_has_weight_0_without_unk():
    assert parse(BIGRAM).logprob(("dog",), "sat") == parse(BIGRAM).logprob((), "sat")


@pytest.mark.parametrize("number", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("line", ["{} cat -0.4", "-1.2 cat {}"])
def test_arpa_a_number_that_is_not_finite_raises(number, line):
    with pytest.raises(ValueError, match=r"line 9: '-?(nan|inf)' is not a finite number"):
        parse(BIGRAM.replace("-1.2 cat -0.4", line.format(number)))


def test_arpa_a_line_with_too_many_fields_raises():
    with pytest.raises(ValueError, match="line 14: 2-gram needs 3 or 4 fields, got 5"):
        parse(BIGRAM.replace("-0.5 <s> the", "-0.5 <s> the cat -0.1"))


def test_arpa_a_section_that_the_header_does_not_list_raises():
    with pytest.raises(ValueError, match="3-grams: is not in"):
        parse(BIGRAM.replace("\\end\\", "\\3-grams:\n-0.1 the cat sat\n\n\\end\\"))


def test_arpa_text_after_the_end_marker_is_not_read():
    assert parse(BIGRAM + "any text here\n").logprob(("the",), "cat") == -0.4


def test_arpa_the_header_needs_its_marker():
    with pytest.raises(ValueError, match="no .*data.* section"):
        parse(BIGRAM.replace("\\data\\\n", ""))


def test_the_fields_of_a_decision_that_the_model_changed():
    # "y" is in 1 of 3 sources; the model prefers it
    decision = LMNetworkROVER(TableLM(2, SEARCH_LM)).combine(SEARCH).decisions[1]
    assert (decision.key, decision.flags) == ("y", {"lm_choice"})
    assert (decision.score, decision.agreement, decision.margin) == pytest.approx((1 / 3, 1 / 3, -1 / 3))
    assert [c.key for c in decision.candidates] == ["x", "y"]


def test_a_unigram_model_through_lmrover():
    lm = parse("\\data\\\nngram 1=4\n\\1-grams:\n-99 <s>\n-1.0 </s>\n-2.0 x\n-0.5 y\n\\end\\\n")
    assert LMROVER(lm)(["x x", "y y"]) == "y y"


def test_the_context_never_holds_more_than_order_minus_1_values():
    for order in (1, 2, 3):
        seen = set()

        class Spy:
            bos, eos = "<s>", "</s>"

            def logprob(self, context, value):
                seen.add(len(context))
                return -1.0

        spy = Spy()
        spy.order = order
        LMROVER(spy)(["x x x", "y y y"])
        assert max(seen) == order - 1


def test_equal_final_scores_go_to_the_first_candidate_of_the_vote():
    lm = TableLM(2, {("<s>", "x"): -1.0, ("<s>", "y"): -0.5, ("x", "</s>"): -0.5, ("y", "</s>"): -1.0})
    assert LMROVER(lm)(["x", "y"]) == "x"
    assert LMROVER(lm)(["y", "x"]) == "y"


def test_the_search_refuses_a_vote_score_of_exactly_zero():
    class Zero(FrequencyVoter):
        def score(self, candidates, slot, network):
            super().score(candidates, slot, network)
            if len(candidates) > 1:  # never the only or the first candidate of a slot
                candidates[-1].score = 0.0

    with pytest.raises(ValueError, match="above 0"):
        LMSearchROVER(TableLM(2, SEARCH_LM), voter=Zero())(SEARCH)


@pytest.mark.parametrize("y, text", [(-0.6, "a y"), (-0.75, "a x")])
def test_the_default_lm_weight_is_1(y, text):
    # x: w * -2.2 + log10(2/3);  y: w * (-1.2 + y) + log10(1/3); they are equal at w = log10(2) / (-1.0 - y):
    # 0.75 for y = -0.6, so 1.0 gives y and 0.5 does not; 1.2 for y = -0.75, so 1.0 gives x
    lm = TableLM(2, {("<s>", "a"): -1.0, ("a", "x"): -1.0, ("a", "y"): y, ("x", "</s>"): -0.2, ("y", "</s>"): -0.2})
    assert LMSearchROVER(lm)(SEARCH) == text


def test_arpa_text_before_the_header_is_ignored():
    preamble = "Language model built by X\n-0.5 the\n\\end\\\n\\1-grams:\n"
    lm = parse(preamble + BIGRAM)
    assert (lm.order, lm.logprob(("the",), "cat")) == (2, -0.4)


@pytest.mark.parametrize("header", ["ngram 1= 6", "ngram  1=         6", "ngram 1 = 6"])
def test_arpa_a_header_count_with_spaces_is_read(header):
    assert parse(BIGRAM.replace("ngram 1=6", header)).logprob(("the",), "cat") == -0.4


@pytest.mark.parametrize("data", [b"\xef\xbb\xbf", b"\xef\xbb\xbftitle\r\n"])
def test_arpa_read_a_file_with_a_bom(tmp_path, data):
    path = tmp_path / "m.arpa"
    path.write_bytes(data + BIGRAM.encode())
    assert ArpaLM.read(path).logprob(("the",), "cat") == -0.4


def test_arpa_an_encoding_error_names_the_file_and_the_line(tmp_path):
    path = tmp_path / "m.arpa"
    path.write_bytes(b"\\data\\\nngram 1=1\ncaf\xe9\n")
    with pytest.raises(ValueError) as error:
        ArpaLM.read(path)
    assert str(error.value).startswith(f"{path}, line 3: not valid utf-8: ")


def test_search_refuses_posteriors_that_underflowed():
    # 66 sources say a, 65 say b, and their posteriors are below the normal floats: log10 cannot weigh them
    voter = ReliabilityVoter([1e-6] * 130 + [1.1e-6])
    lm = parse("\\data\\\nngram 1=4\n\n\\1-grams:\n-99 <s>\n-1 </s>\n-1 a\n-3 b\n\n\\end\\\n")
    with pytest.raises(ValueError, match="above 0"):
        LMSearchROVER(lm, voter=voter)(["a"] * 66 + ["b"] * 65)


def test_arpa_a_preamble_line_with_the_word_data_is_not_the_header():
    assert parse("training data\nbuilt by X\n" + BIGRAM).logprob(("the",), "cat") == -0.4


def test_arpa_a_second_data_line_before_the_counts_is_read():
    assert parse("\\data\\\n" + BIGRAM).logprob(("the",), "cat") == -0.4
