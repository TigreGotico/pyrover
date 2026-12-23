"""Tests of bench/simulations.py: each choice of the design, on few items."""
from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest

from helpers import bench
from pyrover import Hypothesis, Token

sim = bench("simulations")


def test_the_seeds_of_development_and_test_are_twenty_and_apart():
    earlier = {*range(5), *range(100, 120)}
    assert sim.TEST_SEEDS == range(3000, 3020) and len(sim.DEV_SEEDS) == 20
    assert all(s >= 9000 for s in (*sim.DRY_TEST_SEEDS, *sim.DRY_DEV_SEEDS))
    sets = [set(sim.TEST_SEEDS), set(sim.DEV_SEEDS), set(sim.DRY_TEST_SEEDS) | set(sim.DRY_DEV_SEEDS), earlier]
    assert sum(map(len, sets)) == len(set().union(*sets))
    assert not set(sim.DRY_TEST_SEEDS) & set(sim.DRY_DEV_SEEDS)


def test_the_main_comparisons_are_those_of_the_plan():
    assert sim.MAIN == {
        "CharVote": ("words/independent", "CharROVER"),
        "WeightedCharVote": ("words/independent", "CharVote"),
        "IntervalVote": ("intervals", "best source"),
        "SCTKROVER": ("confidence/equal", "AvgConfidenceROVER"),
        "ConfidenceSelect": ("confidence/equal", "best source"),
        "MaxPosteriorCombination": ("posterior/equal/0.5", "ConfusionNetworkCombination"),
    }
    assert sim.CORRELATION == 0.2 and sim.SHARES == (0.5, 0.0, 1.0)


def test_a_tie_goes_to_the_first():
    assert sim.first_lowest([3, 2, 2]) == 1


def test_a_word_item_is_one_word_of_a_line():
    refs, sources = sim.word_items(1, "independent", 3)
    assert all(" " not in w for w in refs)
    assert len(refs) == len(sources) and all(len(s) == 4 for s in sources)
    assert 15 <= len(refs) <= 24  # 3 lines of 5 to 8 words


def tokens(*pairs):
    return tuple(Token(v, conf=c) for v, c in pairs)


@pytest.mark.parametrize("share, other", [(1.0, "w2"), (0.0, None)])
def test_the_other_word_of_a_wrong_bin_is_the_right_one_at_the_share(share, other):
    network = sim.bins(["w1", "w2", "w3"], tokens(("w1", 0.9), ("w7", 0.25), ("w3", 0.8)), share, random.Random(0), "s")
    first, second, third = (dict(b.entries) for b in network.bins)
    # 0.5 + c / 2 for the word of the source, the rest for the other word
    assert second["w7"] == 0.625 and len(second) == 2 and sum(second.values()) == pytest.approx(1)
    if other:
        assert second[other] == 0.375
    else:
        assert "w2" not in second
    assert first["w1"] == pytest.approx(0.95) and len(first) == 2 and third["w3"] == pytest.approx(0.9)
    # the best word of each bin is the word of the source, also with a confidence below 0.5
    assert [b.entries[0][0] for b in network.bins] == ["w1", "w7", "w3"]


def test_an_inserted_word_has_no_right_word():
    network = sim.bins(["w1"], tokens(("w1", 0.9), ("w7", 0.4)), 1.0, random.Random(0), "s")
    assert "w1" not in dict(network.bins[1].entries)


def test_the_shares_see_the_same_other_words():
    made = [sim.bins(["w1", "w2"], tokens(("w5", 0.3), ("w2", 0.8)), share, random.Random(3), "s") for share in (0.0, 1.0)]
    assert made[0].bins[1].entries == made[1].bins[1].entries


def test_the_sources_for_interval_vote_keep_the_label_names():
    for reference, sources in sim.labellings(5, 3, rename=False):
        for source in sources:
            same = sum(max(0, min(i.end, r.end) - max(i.start, r.start)) for i in source.intervals
                       for r in reference.intervals if i.label == str(r.label))
            # a source confuses 12 % of the stretches and misses 6 %; shuffled names would give about a quarter
            assert same > 0.6 * sum(r.end - r.start for r in reference.intervals)
    renamed = sim.labellings(5, 3, rename=True)[0][1]
    assert renamed[1].intervals[0].label.startswith("s1_")


def test_counts_that_are_not_whole_stop():
    assert sim.total([(2.0, 1.0), (3.0, 0.0)]) == [5, 1]
    with pytest.raises(SystemExit, match="not whole"):
        sim.total([(2.5, 1.0)])


def test_every_choice_sees_the_development_seed_only(monkeypatch):
    """The pair of alpha and null_conf, and the best source, stay when the test seed changes."""
    first = sim.confidence("equal", 9000, 9100, sim.DRY)
    second = sim.confidence("equal", 9001, 9100, sim.DRY)
    assert first["chosen"] == second["chosen"] and first["counts"] != second["counts"]
    seen = []
    made = sim.confidence_items
    monkeypatch.setattr(sim, "confidence_items", lambda scenario, seed, n: seen.append(seed) or made(scenario, seed, n))
    sim.confidence("equal", 9000, 9100, sim.DRY)
    assert seen == [9100, 9000]


def test_the_alpha_grid_reads_confidences():
    assert max(sim.shared.ALPHAS) < 1
    assert len(sim.GRID) == 9


def test_the_seeds_at_an_edge_of_the_grid_are_counted():
    assert sim.at_edge([[0.5, 0.3], [0.2, 0.3], [0.5, 0.5], [0.5, 0.0]]) == {"alpha": 1, "null_conf": 2}


def result(counts):
    return {"counts": counts, "chosen": {"best source": 0}}


def test_the_sign_of_a_main_comparison_is_the_class_minus_the_other():
    runs = {
        "words/independent": [result({"CharVote": [100, 9], "WeightedCharVote": [100, 12], "CharROVER": [100, 5],
                                      "ROVER": [100, 5], "best source": [100, 20]})] * 12,
        "intervals": [result({"DOVER": [50, 4], "IntervalVote": [50, 3], "best source": [50, 10]})] * 12,
    }
    tables, main = sim.summarise(runs)
    assert main["CharVote"]["delta"] == pytest.approx(4) and main["CharVote"]["against"] == "CharROVER()"
    assert main["WeightedCharVote"]["delta"] == pytest.approx(3) and main["WeightedCharVote"]["against"] == "CharVote()"
    assert main["IntervalVote"]["delta"] == pytest.approx(-14) and main["IntervalVote"]["against"] == "best source"
    assert main["IntervalVote"]["groups"] == 12 and main["IntervalVote"]["p"] == pytest.approx(2 / 2 ** 12)
    assert tables["words/independent"]["base"] == "ROVER"


def test_the_stored_numbers_are_compared(monkeypatch):
    sim.check_stored()
    monkeypatch.setattr(sim, "load", lambda name, load=sim.load: changed(name, load(name)))

    def changed(name, data):
        if name == "labels":
            data["stacked"][0]["rate"]["WPDVROVER"] += 0.001
        return data

    with pytest.raises(SystemExit, match="stored numbers of: labels$"):
        sim.check_stored()


def test_one_seed_of_each_cell_runs_and_the_file_says_simulated(tmp_path):
    cells = [("words", "shared"), ("lines", "independent"), ("posterior", "two noise/1.0"), ("intervals", ""),
             ("speakers", ""), ("tags", "")]
    got = sim.execute(tmp_path, tmp_path / "out.json", 1, sim.DRY_TEST_SEEDS[:1], sim.DRY_DEV_SEEDS[:1], sim.DRY, cells)
    assert got["test_seeds"] == [9000] and got["development_seeds"] == [9100]
    assert got["simulated"] is True and got["group_unit"] == "seed"
    assert set(got["tables"]) == {"words/shared", "lines/independent", "posterior/two noise/1.0", "intervals",
                                  "speakers", "tags"}
    assert set(got["tables"]["speakers"]["classes"]) == {"DOVER", "MultiAnchorDOVER", "GlobalMappingDOVER", "best source"}
    assert "MemoryBasedROVER" in got["tables"]["tags"]["classes"]
    assert set(got["main_comparisons"]) == {"IntervalVote"}
    lines = got["tables"]["lines/independent"]["classes"]
    assert "MajoritySelect" not in lines and "CharROVER" in lines


# development and test data of the next tests have different best sources: a choice that sees the test data differs


def test_the_ranks_and_the_best_engine_of_the_word_table_come_from_the_development_seed(monkeypatch):
    def fake(seed, setting, lines):
        word, right = ("dev", 1) if seed == 2 else ("test", 2)
        refs = [word] * 4
        return refs, [[word if k == right else "x" for k in range(4)] for _ in refs]

    fitted = []
    for cls in (sim.WeightedCharVote, sim.WeightedWordVote):
        fit = cls.fit
        monkeypatch.setattr(cls, "fit", lambda self, s, r, fit=fit: fitted.append(set(r)) or fit(self, s, r))
    monkeypatch.setattr(sim, "word_items", fake)
    got = sim.characters("words", "independent", 1, 2, sim.DRY)
    assert fitted == [{"dev"}, {"dev"}]
    assert got["chosen"]["best source"] == 1 and got["counts"]["best source"] == [16, 16]  # "x" for "test"


def fake_nets(seed):
    """Two references of 25 words. One source is right: source 1 of seed 2, source 3 of any other seed."""
    word, right = ("dev", 1) if seed == 2 else ("test", 3)
    refs = [[word] * 25 for _ in range(2)]
    nets = [sim.ROVER().align([Hypothesis(tuple(Token(word if k == right else f"{word}{k}", conf=0.5) for _ in ref))
                               for k in range(5)]) for ref in refs]
    return refs, nets


def test_the_grid_is_tuned_on_the_development_seed(monkeypatch):
    calls = []
    errors = sim.word_errors
    monkeypatch.setattr(sim, "confidence_items", lambda scenario, seed, n: fake_nets(seed))
    monkeypatch.setattr(sim, "word_errors", lambda refs, texts: calls.append((refs[0][0], texts[0])) or errors(refs, texts))
    got = sim.confidence("equal", 1, 2, sim.DRY)
    tuning = len(sim.GRID) * 6  # AvgConfidenceROVER, MaxConfidenceROVER and the 4 methods of SCTKROVER
    dev = [(ref, text) for ref, text in calls if ref == "dev"]
    assert len(dev) == tuning + 5 and all(text.startswith("dev") for _, text in dev)
    assert got["chosen"]["best source"] == 1 and got["counts"]["best source"] == [50, 50]


def test_the_best_source_of_the_posteriors_comes_from_the_development_seed(monkeypatch):
    monkeypatch.setattr(sim, "confidence_items", lambda scenario, seed, n: fake_nets(seed))
    got = sim.posterior("equal/0.5", 1, 2, sim.DRY)
    assert got["chosen"]["best source"] == 1 and got["counts"]["best source"] == [50, 50]


@pytest.mark.parametrize("part", ["intervals", "speakers"])
def test_the_best_source_of_the_intervals_comes_from_the_development_seed(monkeypatch, part):
    def fake(seed, items, rename):
        right = 1 if seed == 2 else 3
        reference = sim.Labelling.of([(0, 10, "a")])
        return [(reference, [reference if k == right else sim.Labelling.of([(0, 4, "a")]) for k in range(5)])]

    monkeypatch.setattr(sim, "labellings", fake)
    got = sim.speakers_study(part, 1, 2, sim.DRY)
    assert got["chosen"]["best source"] == 1 and got["counts"]["best source"] == [10, 6]


def test_the_taggers_are_fitted_and_chosen_on_the_development_seed(monkeypatch):
    def fake(rng, n):
        right = 1 if n == sim.DRY["tags_fit"] + 1 else 2
        size = 200 if right == 1 else 100
        return ["A"] * size, [["A" if k == right else "B"] * size for k in range(3)]

    monkeypatch.setattr(sim.generators, "sample", fake)
    fitted = []
    fit = sim.WPDVROVER.fit
    monkeypatch.setattr(sim.WPDVROVER, "fit", lambda self, h, r: fitted.append(len(r[0])) or fit(self, h, r))
    got = sim.tags(1, 2, sim.DRY | {"tags_fit": sim.DRY["tags_fit"] + 1})
    assert fitted == [200]
    assert got["chosen"]["best source"] == 1 and got["counts"]["best source"] == [100, 100]


def test_the_confidence_sources_share_errors_at_the_correlation_of_the_plan(monkeypatch):
    seen = []
    monkeypatch.setattr(sim.shared, "weight_nets", lambda scenario, c, seed: seen.append(c) or ([], []))
    sim.confidence_items("equal", 9000, 1)
    assert seen == [0.2]


def one_word_nets(seed):
    """Three sources say "a" with confidence 0.2 and one says "b" with 0.9. The reference is "a"."""
    said = [("a", 0.2), ("a", 0.2), ("a", 0.2), ("b", 0.9)]
    net = sim.ROVER().align([Hypothesis((Token(v, conf=c),)) for v, c in [*said, ("a", 0.2)]])
    return [["a"]], [net]


def test_the_two_classes_vote_on_the_posteriors_in_their_own_way(monkeypatch):
    # the sum of "a" is 4 * 0.6 = 2.4; the largest single posterior is that of "b", 0.95
    monkeypatch.setattr(sim, "confidence_items", lambda scenario, seed, n: one_word_nets(seed))
    got = sim.posterior("equal/0.5", 9000, 9100, sim.DRY)["counts"]
    assert got["ConfusionNetworkCombination"][1] == 0 and got["MaxPosteriorCombination"][1] == 1


def made_bins(monkeypatch, variant, seed):
    seen, bins = [], sim.bins

    def spy(reference, tokens, share, rng, source):
        out = bins(reference, tokens, share, rng, source)
        seen.append((share, out.bins[0].entries))
        return out

    monkeypatch.setattr(sim, "confidence_items", lambda scenario, s, n: one_word_nets(s))
    monkeypatch.setattr(sim, "bins", spy)
    sim.posterior(variant, seed, 9100, sim.DRY)
    monkeypatch.setattr(sim, "bins", bins)
    return seen


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_each_posterior_table_takes_its_own_share(monkeypatch, share):
    assert {s for s, _ in made_bins(monkeypatch, f"equal/{share}", 9000)} == {share}


def test_each_seed_has_its_own_random_stream_for_the_other_words(monkeypatch):
    first, again, second = (made_bins(monkeypatch, "equal/0.0", seed) for seed in (9000, 9000, 9001))
    assert first == again != second


def test_no_run_script_imports_from_tests():
    """The scripts of the runs, and what they import from bench/, need the package alone."""
    root = Path(__file__).resolve().parent.parent
    in_tests = {p.stem for p in (root / "tests").glob("*.py")}
    todo = ["public", "crowd_lm", "crowd_lm_data", "tags", "speakers", "simulations", "crowd_labels", "nbest_lists",
            "main_comparisons"]
    done = set()
    while todo:
        name = todo.pop()
        done.add(name)
        source = (root / "bench" / f"{name}.py").read_text()
        assert '"tests"' not in source, name
        for node in ast.walk(ast.parse(source)):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                assert module.split(".")[0] not in in_tests | {"tests", "pytest"}, (name, module)
                if (root / "bench" / f"{module}.py").exists() and module not in done:
                    todo.append(module)
    assert {"generators", "ocr", "shared", "results"} <= done
