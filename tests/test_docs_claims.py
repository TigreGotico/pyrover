"""Lists and tables of the docs against the code and the result files."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest
from helpers import public_objects, slow

import pyrover
from pyrover import tune
from pyrover.diagnostics import contested
from pyrover.voting import FrequencyVoter

ROOT = Path(__file__).resolve().parents[1]


def read(page):
    return (ROOT / "docs" / page).read_text()


def bench(name):
    sys.path.insert(0, str(ROOT / "bench"))  # bench scripts import one another by name
    try:
        spec = importlib.util.spec_from_file_location(f"bench_{name}", ROOT / "bench" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return module


def names(text):
    """The class names of the backticked items of `text`, without arguments."""
    return {name for name in re.findall(r"`(\w+)(?:\([^`]*\))?`", text)}


# --- contract.md: the classes that take or refuse voter= ----------------------------------------

ARGUMENTS = {
    "ClassAwareROVER": ({"digit": str.isdigit},),
    "WeightedROVER": ([1, 1],),
    "SystemWeightedConfidenceROVER": ([1, 1], 0.5, 0.5),
    "AcousticROVER": (lambda candidate: {},),
    "LMROVER": (pyrover.ArpaLM({("a",): -1.0}, {}, 1),),
    "LMNetworkROVER": (pyrover.ArpaLM({("a",): -1.0}, {}, 1),),
    "LMSearchROVER": (pyrover.ArpaLM({("a",): -1.0}, {}, 1),),
    "SequenceMajorityVoting": (lambda text: [1.0],),
    "SequenceMaximumSimilarity": (lambda text: [1.0],),
    "RASA": (lambda text: [1.0],),
    "HRRASA": (lambda text: [1.0],),
}


def listed(start, end):
    text = read("contract.md")
    return names(text.split(start, 1)[1].split(end, 1)[0])


def test_the_voter_lists_of_the_contract():
    takes = listed("**Classes that take `voter=`.**", ". `CrowdKitROVER` and")
    refuses = listed("**Classes that refuse `voter=`.**", "raise `TypeError(")
    for name in sorted({*pyrover.catalogue(), "StackedROVER"}):
        cls, args = public_objects()[name], ARGUMENTS.get(name, ())
        voter = FrequencyVoter()
        if name in takes:
            assert cls(*args, voter=voter).voter is voter, name
            continue
        with pytest.raises(TypeError) as error:
            cls(*args, voter=voter)
        if name in refuses:
            assert str(error.value) == f"{name} sets its own voter; use ROVER(voter=...) for another voter"
        else:
            assert "unexpected keyword argument 'voter'" in str(error.value), name
    assert takes | refuses <= {*pyrover.catalogue(), "StackedROVER"}
    assert not takes & refuses


def test_the_voter_table_of_the_contract_names_the_classes_that_use_each_voter():
    table = read("contract.md").split("### Public voters", 1)[1].split("#### What a voter needs", 1)[0]
    rows = [line.strip("|").split(" | ") for line in table.splitlines() if line.startswith("| `")]
    users = {row[0].strip(" `"): names(row[-1]) - {"mbr"} for row in rows}
    found = {name: set() for name in users}
    for name in set(pyrover.catalogue()) - {"LVROVER"}:  # LVROVER has a voter and does not call it
        variants = ({"mbr": 0}, {"mbr": 0.5}) if name in ("CrowdKitROVER", "SplitMergeROVER") else ({},)
        for kwargs in variants:
            voter = getattr(public_objects()[name](*ARGUMENTS.get(name, ()), **kwargs), "voter", None)
            if voter is not None:
                found[next(c.__name__ for c in type(voter).__mro__ if c.__name__ in users)].add(name)
    assert users == found


# --- sentences about behaviour ------------------------------------------------------------------


def test_the_number_of_values_decides_if_a_positional_parameter_raises():
    items = [tune.Item([text] * 3 + ["x"], text, text) for text in "ab"]
    make = lambda: pyrover.ROVER(weights=[1, 1, 1, 2])
    assert len(tune.select(make, items, ks=(4,)).final.sources) == 4
    with pytest.raises(ValueError, match="4 weights for 3 sources"):
        tune.select(make, items)
    assert "Python raises `ValueError` only when the number of values differs from the number of sources in a vote." in read("tune.md")


@pytest.mark.parametrize("smoothing, items, references, sources", [
    (0, ["aab", "aab", "bab", "bbb"] + ["aaa"] * 4, "bbbbaaaa", "bba"),
    (1, ["aa", "bb", "bb", "bb", "ba", "bb", "ba", "ba"], "aabbabba", "ab"),
    (1, ["ab", "aa", "ab", "aa", "ab", "bb", "aa", "aa"], "baaabbab", "ba"),
])
def test_the_merge_order_decides_equal_scores(smoothing, items, references, sources):
    keys = {}
    for order in ("accuracy", "given"):
        rover = pyrover.NaiveBayesROVER(smoothing=smoothing, order=order, tokenizer=list, detokenizer="".join)
        decision = rover.fit(list(map(list, items)), list(references)).combine(list(sources)).decisions[0]
        first, second = decision.candidates
        assert first.score == second.score and math.isfinite(first.score) == bool(smoothing)
        keys[order] = decision.key
    best = rover.accuracies.index(max(rover.accuracies))
    assert keys == {"accuracy": sources[best], "given": sources[0]} and sources[best] != sources[0]
    assert ("When the highest scores are equal, the merge order decides, with any `smoothing`. "
            "By default, the most accurate source is first in that order.") in read("algorithms/NaiveBayesROVER.md")


def test_equal_products_can_give_scores_that_differ():
    rover = pyrover.NaiveBayesROVER(smoothing=0, tokenizer=list, detokenizer="".join)
    decision = rover.fit(list(map(list, ["aa", "ba", "aa", "ba"])), list("babb")).combine(list("ba")).decisions[0]
    first, second = (c.score for c in decision.candidates)  # both products are 1/4
    assert first != second and first == pytest.approx(second, abs=1e-12) == math.log(1 / 4)
    assert "two equal products can give scores that differ in the last digit" in read("algorithms/NaiveBayesROVER.md")


@pytest.mark.parametrize("name", ["NBestROVER", "MBRDecoding"])
def test_a_hypothesis_with_a_posterior_of_0_is_dropped(name):
    lists = [pyrover.NBestList(["a b", "a not"], [[0.0], [-1e9]]), pyrover.NBestList(["a b", "a c"], [[0.0], [0.0]])]
    result = getattr(pyrover, name)(policies=[pyrover.Protect({"n": {"not"}})]).combine(lists)
    assert [[t.value for t in h.tokens] for h in result.dropped] == [["a", "not"]]
    assert len(result.network.sources) == 3 and result.lost_words == ((3, "not"),)
    row = next(line for line in read("contract.md").splitlines() if line.endswith("| the hypotheses with the weight 0 (the posterior times the weight of the list) |"))
    assert f"`{name}`" in row


def test_the_wins_by_name_of_votes_that_put_the_nearest_text_first():
    good, bad = ["the cat sat", "the cat sat", "the cat sit"], ["zzz qqq ccc"]
    vote, wins = pyrover.ISRIVote(nearest=4), dict.fromkeys("abcd", 0)
    plain = [0] * 4
    results = []
    for texts in (bad + good, good + bad):
        hyps = [pyrover.Hypothesis([pyrover.Token(w) for w in text.split()], source=name) for name, text in zip("abcd", texts)]
        results.append(vote.combine(hyps))
        contest = contested(results[-1:])
        for name, won in zip(contest.names, contest.wins):
            wins[name] += won
        plain = [a + b for a, b in zip(plain, contested([pyrover.ISRIVote().combine(hyps)]).wins)]
    assert results[0].network.sources[0].source == "b"  # the nearest text
    assert list(wins.values()) == plain
    with pytest.raises(ValueError, match="the same sources in the same order"):
        contested(results)
    text = read("diagnostics.md")
    assert "So index 0 is the nearest text, and not the first text of the caller." in text
    assert "Then add the numbers of these calls by name: `names[i]` is the source of `wins[i]` and `sole_wins[i]`." in text


def test_the_indexes_of_n_best_lists_count_hypotheses():
    lists = [["a b c", "a x c"], ["a y c", "a b c"]]
    for name in ("ConsensusMT", "MultiSkeletonMT"):
        assert len(getattr(pyrover, name)().combine_nbest(lists).network.sources) == 4
    named = [pyrover.NBestList(texts, [[0.0], [0.0]], source=f"asr{i}") for i, texts in enumerate(lists, 1)]
    keep = pyrover.Abstain(outcome="keep_anchor", anchor="asr1#1")
    assert [h.source for h in pyrover.NBestROVER(policies=[keep]).combine(named).network.sources] == ["asr1#1", "asr1#2", "asr2#1", "asr2#2"]
    with pytest.raises(ValueError, match="names 0 sources"):
        pyrover.NBestROVER(policies=[pyrover.Abstain(outcome="keep_anchor", anchor="asr1")]).combine(named)
    assert "(`NBestROVER`, `MBRDecoding`, and `combine_nbest` of `ConsensusMT` and `MultiSkeletonMT`), an index counts hypotheses" in read("diagnostics.md")


def test_the_number_of_an_n_best_hypothesis_is_its_position_and_not_its_score():
    best_last = pyrover.NBestList(["we can not go", "we can go"], [[-5.0], [0.0]], source="asr1")
    keep = pyrover.Abstain(min_margin=1, outcome="keep_anchor", anchor="asr1#1")
    for cls in (pyrover.NBestROVER, pyrover.MBRDecoding):
        result = cls().combine([best_last])
        assert [h.source for h in result.network.sources] == ["asr1#1", "asr1#2"] and result.text == "we can go"
        assert cls(policies=[keep]).combine([best_last]).text == "we can not go"
    assert ("the name of its `NBestList` and its position in that list, from 1, for example `asr1#1`. "
            "The scores do not change the number") in read("policies.md")


@pytest.mark.parametrize("cls", [pyrover.ConsensusMT, pyrover.MultiSkeletonMT])
def test_combine_nbest_gives_no_names(cls):
    first, second = [["a b", "a c"], ["a d"]], [["a b"], ["a c", "a d"]]
    result = cls().combine_nbest(first)
    assert [h.source for h in result.network.sources] == [""] * 3 and result.dropped == ()
    with pytest.raises(TypeError):
        cls().combine_nbest([pyrover.NBestList(["a b"], [[0.0]], source="asr1")])
    assert contested([result, cls().combine_nbest(second)]).contested == 2  # index 1 is of list 1, then of list 2

    def named(lists):
        return [[pyrover.Hypothesis.of(text, source=f"asr{i}#{n}") for n, text in enumerate(texts, 1)] for i, texts in enumerate(lists, 1)]

    with pytest.raises(ValueError, match="the same sources in the same order"):
        contested([cls().combine_nbest(named(lists)) for lists in (first, second)])
    by_name, by_index = (cls(policies=[pyrover.Abstain(outcome="keep_anchor", anchor=a)]).combine_nbest(named(first)) for a in ("asr2#1", 2))
    assert by_name.network.sources[2].source == "asr2#1" and by_name.text == by_index.text
    assert "The method gives no names. An index counts the hypotheses of all lists, one list after the other, from 0." in read("policies.md")
    assert "**With `combine_nbest` of `ConsensusMT` and `MultiSkeletonMT`, give each hypothesis its own `source`**" in read("diagnostics.md")


def test_two_of_five_sources_with_one_mistake_win():
    assert pyrover.ROVER()(["the bat", "the bat", "the cat", "the hat", "the mat"]) == "the bat"
    assert [pyrover.ROVER()(texts) for texts in (["cat", "cat", "bat", "bat"], ["bat", "bat", "cat", "cat"])] == ["cat", "bat"]
    assert "So two of five equal sources can be enough, when the other three differ from one another." in read("diagnostics.md")


def test_when_a_decision_gets_critical_override():
    def flags(texts, policies, **kwargs):
        return pyrover.ROVER(policies=policies, **kwargs).combine(texts).decisions[1].flags

    protect = [pyrover.Protect({"negation": {"not"}}, anchor=a) for a in (0, 1)]
    final = pyrover.Abstain(outcome="keep_anchor", anchor=0)
    texts = ["do not go", "do now go"]
    assert "critical_override" in flags(texts, [protect[1]])
    assert "critical_override" not in flags(texts, [final, protect[1]]) and "critical_disagreement" in flags(texts, [final, protect[1]])
    # Blend changes the decision of the vote from "may" to "not", without a final flag
    blend = pyrover.Blend(lambda decision, network: {c.key: 10.0 * (c.key == "not") for c in decision.candidates})
    found = [flags(["we not go", "we may go"], [blend, p], weights=[1, 1.5]) for p in protect]
    assert all("scorer_override" in f for f in found) and ["critical_override" in f for f in found] == [False, True]
    assert "no earlier policy made it [final](policies.md#policy-order), the [reference cell](policies.md#the-reference-cell) exists and has another key than the decision" in read("contract.md")
    assert "no earlier policy made it [final](#policy-order), the [reference cell](#the-reference-cell) exists, and the key of that cell differs from the key of the decision." in read("policies.md")


def test_a_word_that_the_convention_table_takes_out_needs_one_source():
    rover = pyrover.SplitMergeROVER(convention={"nay": "no"}, policies=[pyrover.Protect({"negation": {"nay"}})])
    decision = rover.combine(["we nay go", "we no go"]).decisions[1]
    assert len(decision.candidates) == 1 and "critical_disagreement" in decision.flags
    assert "- a protected word that one or more sources wrote and that the `convention` table" in read("contract.md")


@pytest.mark.parametrize("action, flag", [("keep_anchor", "kept_anchor"), ("abstain", "abstained")])
def test_an_action_of_protect_leaves_a_final_decision(action, flag):
    def decide(*policies):
        return pyrover.ROVER(policies=policies).combine(["now", "not"]).decisions[0]

    protect = pyrover.Protect({"negation": {"not"}}, action, anchor=1)
    assert flag in decide(protect).flags
    first = pyrover.Abstain(outcome="null" if action == "keep_anchor" else "keep_anchor")
    before, after = decide(first), decide(first, protect)
    assert after.key == before.key and after.flags == before.flags | {"critical_disagreement"}
    assert "| Action | On a critical disagreement, when no earlier policy made the decision [final](#policy-order) |" in read("policies.md")


def test_a_key_that_makes_a_protected_word_equal_to_no_word():
    def key(content):
        words = tuple(w for w in (content if isinstance(content, tuple) else (content,)) if w not in ("um", "er", "uh"))
        return words or None

    def second(*texts, gaps=None):
        rover = pyrover.ROVER(aligner=pyrover.ProgressiveAligner(key=key), policies=[pyrover.Protect({"filler": {"um", "er"}})], gaps=gaps)
        result = rover.combine(texts)
        decision = result.decisions[1]
        assert [c.key for c in decision.candidates] == [None]
        return decision.flags, result.lost_words

    assert second("a um b", "a b")[0] == second("a um b", "a uh b")[0] == {"critical_disagreement"}
    assert second("a um b", "a er b") == (set(), ((0, "um"), (1, "er"))) and second("a uh b", "a uh b") == (set(), ())
    flags, lost = second("a um b", "a b", gaps=pyrover.MemberGaps(min_len=1))
    assert "member_gap" in flags and "critical_disagreement" not in flags and lost == ((0, "um"),)
    text, silent = read("policies.md"), "and another source has no word there and is not silent in a [member gap](gaps.md)"
    assert f"for the protected word of one source, {silent}. This decision has a critical disagreement too." in text
    assert f"for the protected word of one source, {silent};" in read("contract.md")
    assert "Without a `convention` table, there is no flag when all of these words are protected, or none is." in text
    # the null candidate of the first source holds its protected word
    rover = pyrover.ROVER(aligner=pyrover.ProgressiveAligner(key=key), policies=[pyrover.Protect({"filler": {"um"}})])
    decision = rover.combine(["um", "a"]).decisions[0]
    assert [c.key is None for c in decision.candidates] == [True, False] and "critical_disagreement" in decision.flags
    assert "The null candidate has none, unless a [custom key](#other-cases-of-critical-disagreement) gives `None` for a word." in text


# --- robustness.md: the classes that the fuzz does not run --------------------------------------


def test_the_classes_that_the_fuzz_does_not_run():
    fuzz = bench("fuzz")
    sentence = read("robustness.md").split("the catalogue classes that it does not run:", 1)[1].split(". `tests/", 1)[0]
    assert names(sentence) == set(pyrover.catalogue()) - set(fuzz.CLASSES) - set(fuzz.FIT_CLASSES)


# --- the anchor tables against docs/data/anchors.json (bench/anchor_tables.py) ------------------


def anchors():
    return json.loads(read("data/anchors.json"))


def exact(excess):
    return f"{sum(e <= 0 for e in excess)} of {len(excess)}"


@pytest.mark.parametrize("inputs", [2, slow(8)])
def test_the_anchor_file_holds_what_the_code_gives(inputs):
    """The first inputs of each table, computed again; at most 3 for `gap_60`, whose `CharCost` inputs take long."""
    script, data = bench("anchor_tables"), anchors()

    def check(fresh, stored):
        if isinstance(fresh, dict):
            assert fresh.keys() == stored.keys()
            for key in fresh:
                check(fresh[key], stored[key])
        else:
            assert fresh == stored[: len(fresh)]

    for key, (make, _) in script.TABLES.items():
        check(make(min(inputs, 3) if key == "gap_60" else inputs), data[key])


def test_the_anchor_tables_of_performance():
    data, page = anchors(), read("performance.md")
    size = data["alphabet_size"]
    for anchor, excess in size["4_letters"].items():
        label = f'`"auto"` (n = {size["auto_sizes_4"][0]})' if anchor == "auto" else anchor
        assert f"| {label} | {sum(e <= 0 for e in excess)} |\n" in page
    optimal = sum(e <= 0 for e in size["26_letters_auto"])
    assert f'`anchor="auto"` (n = {size["auto_sizes_26"][0]}) gives {optimal} of 100' in page
    assert len(size["auto_sizes_4"]) == len(size["auto_sizes_26"]) == 1
    gap, four = data["gap_200"]["letters"]["ZeroOne"], data["four_sources"]["letters"]["ZeroOne"]
    assert f"| {exact(gap)} | {max(gap):.0f} edits |" in page
    assert f"| {exact(four)} | {max(four):.0f} edit |" in page
    assert f"the second row is {exact(data['four_sources']['words']['ZeroOne'])}" in page


def test_the_anchor_table_of_costs():
    data, page = anchors()["gap_60"], read("costs.md")
    for name, label in (("letters", "26 letters"), ("words", "300 words")):
        assert f"| {label} | {exact(data[name]['ZeroOne'])} | {exact(data[name]['CharCost'])} |" in page
    worst = {(n, c): float(max(data[n][c])) for n in data for c in data[n]}
    assert (f"is {worst['letters', 'ZeroOne']} for `ZeroOne` and {worst['letters', 'CharCost']} for `CharCost` "
            f"with letters, and {worst['words', 'ZeroOne']} and {worst['words', 'CharCost']} with words") in page


# --- costs.md: WER of CharCost against ZeroOne (bench/costs.py, docs/data/costs.json) -----------


def test_the_wer_table_of_costs():
    """The table comes from the result file; the first 15 cases of each row are computed again."""
    script, page = bench("costs"), read("costs.md")
    stored = json.loads(read("data/costs.json"))
    for fresh, row in zip(script.wer_cases(15), stored, strict=True):
        assert (fresh["variant"], fresh["rate"]) == (row["variant"], row["rate"])
        assert fresh["errors"] == {name: errors[:15] for name, errors in row["errors"].items()}
    labels = {"simulator": "`pyrover.sim`, random substitutions", "close spellings": "One-letter substitutions"}
    assert len(stored) == 4
    for variant, rate, zero, char, char_better, zero_better, interval in script.wer_table(stored):
        assert (
            f"| {labels[variant]} | {rate * 100:.0f} % | {zero:.4f} | {char:.4f} | {char_better} | {zero_better} "
            f"| {interval.delta:+.4f} [{interval.low:+.4f}, {interval.high:+.4f}] |"
        ) in page


def test_each_class_with_no_measurement_says_so_in_one_form():
    names = ("AcousticROVER", "BAYCOM")
    for name in names:
        page = (ROOT / "docs" / "algorithms" / f"{name}.md").read_text(encoding="utf-8")
        assert "No measurement of this class exists." in page, name
