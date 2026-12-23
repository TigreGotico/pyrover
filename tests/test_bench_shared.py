"""Tests of bench/shared.py on a small design."""
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

from pyrover import AvgConfidenceROVER, BayesROVER, DawidSkeneROVER, MaxConfidenceROVER, ROVER, WeightedROVER
from pyrover.tokens import Hypothesis, Token

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


shared = load_script("shared")
report_shared = load_script("report_shared")


def test_the_design_constants():
    assert (shared.REFERENCES, shared.LENGTH, shared.VOCABULARY, shared.DEV, shared.SOURCES) == (400, 25, 500, 200, 5)
    assert list(shared.SEEDS) == [0, 1, 2, 3, 4]
    assert shared.CORRELATIONS == (0.0, 0.1, 0.2, 0.3, 0.5)
    assert (shared.DELETION, shared.INSERTION) == (0.02, 0.02)
    assert shared.SUBSTITUTION == {"equal": [0.08] * 5, "one good": [0.04, 0.14, 0.14, 0.14, 0.14]}
    assert shared.SCENARIOS == {
        "equal/all": ("equal", "all"), "one good/all": ("one good", "all"), "one good/weak": ("one good", "weak")}
    assert (shared.ALPHAS, shared.NULL_CONFS, shared.LABELS) == ((0.2, 0.5, 0.8), (0.0, 0.3, 0.5), (3, 10, 100, 500))
    assert (shared.B, shared.ALPHA, shared.SEED, shared.ORDERS) == (2000, 0.025, 0, 10)
    assert shared.CLASSES == ("ROVER", "WeightedROVER", "AvgConfidenceROVER", "MaxConfidenceROVER",
                              "BayesROVER", "DawidSkeneROVER")


def test_references_are_drawn_from_the_seed():
    rng = random.Random(3)
    expected = [[f"w{rng.randrange(500)}" for _ in range(25)] for _ in range(400)]
    assert shared.references(3) == expected
    assert shared.references(3) != shared.references(4)


def test_correlations():
    assert shared.correlations("all", 0.3) == [0.3] * 5
    assert shared.correlations("weak", 0.3) == [0.0, 0.3, 0.3, 0.3, 0.3]


def test_first_lowest_takes_the_first_of_a_tie():
    assert shared.first_lowest(["a", "b", "c"], [5, 2, 2]) == "b"
    assert shared.first_lowest(["a", "b", "c"], [4, 4, 4]) == "a"


def test_wer_is_pooled_errors_over_reference_words():
    assert shared.wer([1, 2, 0, 5]) == 100 * 8 / (4 * 25)


def test_interval_of_a_constant_difference():
    # two references of 25 words: 2 errors against 0 is 2 / 50 in every bootstrap sample
    d = shared.interval([1, 1], [0, 0])
    assert d["delta"] == pytest.approx(4.0) and d["low"] == pytest.approx(4.0) and d["high"] == pytest.approx(4.0)
    assert d["poi"] == 0.0
    assert shared.interval([0, 0], [1, 1])["poi"] == 1.0


def test_sources_have_the_substitution_rate_of_their_set():
    refs = shared.references(0)
    hyps = shared.sources(refs, "one good", "all", 0.0, 0)
    assert len(hyps) == 400 and all(len(h) == 5 for h in hyps)
    words = 400 * 25
    wrong = [sum(shared.errors(r, shared.text(h[k])) for r, h in zip(refs, hyps)) / words for k in range(5)]
    # substitution rate (1 - deletion) * s, plus deletion 0.02, plus insertion 0.02 (about, each is one edit)
    for k, s in enumerate([0.04, 0.14, 0.14, 0.14, 0.14]):
        assert wrong[k] == pytest.approx(0.98 * s + 0.02 + 0.02, abs=0.012)
    assert all(t.conf is not None for h in hyps[:5] for x in h for t in x.tokens)


def test_full_sharing_makes_the_sources_equal():
    refs = shared.references(1)[:20]
    hyps = shared.sources(refs, "equal", "all", 1.0, 1)
    assert all(shared.text(h[0]) == shared.text(h[k]) for h in hyps for k in range(1, 5))
    weak = shared.sources(refs, "equal", "weak", 1.0, 1)
    assert any(shared.text(h[0]) != shared.text(h[1]) for h in weak)
    assert all(shared.text(h[1]) == shared.text(h[k]) for h in weak for k in range(2, 5))


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(shared, "REFERENCES", 40)
    monkeypatch.setattr(shared, "DEV", 20)
    monkeypatch.setattr(shared, "SEEDS", range(2))
    monkeypatch.setattr(shared, "B", 100)
    monkeypatch.setattr(shared, "ORDERS", 3)


def test_a_vote_on_a_shared_network_is_the_vote_of_combine(small):
    refs = shared.references(0)[:15]
    hyps = shared.sources(refs, "one good", "weak", 0.3, 0)
    base = ROVER()
    rovers = [
        ROVER(), AvgConfidenceROVER(0.5, 0.3), MaxConfidenceROVER(0.2, 0.5),
        BayesROVER(labels=100).fit(hyps, [" ".join(r) for r in refs]), DawidSkeneROVER(labels=3).fit(hyps),
    ]
    nets = [base.align(h) for h in hyps]
    for rover in rovers:
        assert [rover.vote(n).text for n in nets] == [rover.combine(h).text for h in hyps]
    # a network voted on by other classes first gives the same text again
    assert [rovers[1].vote(n).text for n in nets] == [rovers[1].combine(h).text for h in hyps]


def handmade(monkeypatch, dev, test, shared_word=None):
    """Three sources and 8 references of 25 words w0 to w24, 4 for development and 4 for test. `dev` and `test`
    map a source to (wrong word, positions): the source writes that word at those positions of each reference."""
    monkeypatch.setattr(shared, "SOURCES", 3)
    monkeypatch.setattr(shared, "REFERENCES", 8)
    monkeypatch.setattr(shared, "DEV", 4)
    monkeypatch.setattr(shared, "SEEDS", range(1))
    monkeypatch.setattr(shared, "B", 100)
    monkeypatch.setattr(shared, "ORDERS", 2)
    ref = [f"w{i}" for i in range(25)]
    monkeypatch.setattr(shared, "references", lambda seed: [ref] * 8)

    def make(refs, source_set, sharing, c, seed):
        out = []
        for part in (dev, test):
            for _ in range(4):
                row = []
                for k in range(3):
                    words = list(ref)
                    word, positions = part[k]
                    for p in positions:
                        words[p] = word
                    if shared_word:
                        words[20] = shared_word
                    row.append(Hypothesis(tuple(Token(w, conf=0.9) for w in words)))
                out.append(row)
        return out

    monkeypatch.setattr(shared, "sources", make)


def test_the_best_source_and_the_settings_come_from_the_development_part(monkeypatch):
    # development errors per reference: source 0 has 1, source 1 has 2, source 2 has 3.
    # test errors per reference: source 0 has 5, source 1 has 0, source 2 has 1.
    handmade(monkeypatch,
             {0: ("a", [0]), 1: ("b", [1, 2]), 2: ("c", [3, 4, 5])},
             {0: ("a", [0, 1, 2, 3, 4]), 1: ("b", []), 2: ("c", [6])})
    run = shared.run_cell("equal", "all", 0.0, 0)
    assert run["chosen"]["best single"] == 0
    assert run["source_errors"] == [[5] * 4, [0] * 4, [1] * 4]
    # the wrong positions of the sources never meet, so every vote is right on the test part
    for name in shared.CLASSES:
        assert run["test_errors"][name] == [0] * 4
    # every setting has 0 errors on the development part: the first value of each list is chosen
    assert run["chosen"]["AvgConfidenceROVER"] == (0.2, 0.0)
    assert run["chosen"]["MaxConfidenceROVER"] == (0.2, 0.0)
    assert run["chosen"]["BayesROVER"] == 3 and run["chosen"]["DawidSkeneROVER"] == 3
    assert run["refs"] == [" ".join(f"w{i}" for i in range(25))] * 4
    assert run["texts"][1][0] == run["refs"][0]
    assert run["order_errors"] == [0, 0]


def test_the_weights_come_from_the_development_part(monkeypatch):
    # development: source 0 is right, sources 1 and 2 are wrong in 24 of 25 words, so their weights are 0.04.
    # test: sources 1 and 2 write the same wrong word at position 0. ROVER has 2 votes for it against 1.
    # WeightedROVER has 1.0 for the right word against 0.08.
    handmade(monkeypatch,
             {0: ("a", []), 1: ("b", range(24)), 2: ("c", range(24))},
             {0: ("a", []), 1: ("z", [0]), 2: ("z", [0])})
    run = shared.run_cell("equal", "all", 0.0, 0)
    assert run["chosen"]["best single"] == 0
    assert run["test_errors"]["ROVER"] == [1] * 4
    assert run["test_errors"]["WeightedROVER"] == [0] * 4


def test_the_pooled_cell_has_the_documented_fields(small):
    cell = shared.run_cell_pooled("one good", "weak", 0.3)
    assert set(cell) == {"best_single", "source_wer", "classes", "order", "joint_error_ratio", "same_output_share"}
    assert set(cell["classes"]) == set(shared.CLASSES)
    assert "vs_rover" not in cell["classes"]["ROVER"]
    for name in shared.CLASSES[1:]:
        assert set(cell["classes"][name]["vs_rover"]) == {"delta", "low", "high", "poi"}
    assert len(cell["best_single"]["source"]) == 2 and len(cell["source_wer"]) == 5
    # best single is the pooled WER of the source that each seed chose on its development part
    assert cell["order"]["lowest"] <= cell["order"]["highest"]
    best = cell["classes"]["ROVER"]["vs_best"]
    assert best["delta"] == pytest.approx(cell["classes"]["ROVER"]["wer"] - cell["best_single"]["wer"])
    assert shared.run_cell_pooled("one good", "weak", 0.3) == cell  # same numbers on a second run


def test_a_cell_with_full_sharing_has_identical_sources(small):
    cell = shared.run_cell_pooled("equal", "all", 1.0)
    assert cell["same_output_share"] == 1.0
    assert len(set(cell["source_wer"])) == 1
    for name in shared.CLASSES:
        assert cell["classes"][name]["wer"] == cell["source_wer"][0]  # the vote cannot beat one source
    assert cell["order"]["lowest"] == cell["order"]["highest"] == cell["source_wer"][0]


def test_sharing_raises_the_joint_error_ratio(small):
    low = shared.run_cell_pooled("equal", "all", 0.0)["joint_error_ratio"]
    high = shared.run_cell_pooled("equal", "all", 0.5)["joint_error_ratio"]
    assert high > 3 and high > 2 * low


def test_the_tables_of_the_docs_page_are_those_of_the_stored_numbers():
    page = (ROOT / "docs" / "shared-errors.md").read_text()
    for name, text in report_shared.tables(report_shared.load()).items():
        assert text in page, name


def test_the_stored_numbers_have_the_design():
    data = json.loads((ROOT / "docs" / "data" / "shared.json").read_text())
    assert data["design"]["correlations"] == list(shared.CORRELATIONS)
    assert set(data["scenarios"]) == set(shared.SCENARIOS)
    for cells in data["scenarios"].values():
        assert list(cells) == [str(c) for c in shared.CORRELATIONS]


def stored():
    return json.loads((ROOT / "docs" / "data" / "shared.json").read_text())["scenarios"]


def test_the_numbers_in_the_text_of_the_page_come_from_the_stored_numbers():
    cells = [cell for scenario in stored().values() for cell in scenario.values()]
    assert len(cells) == 15
    learned = ("WeightedROVER", "BayesROVER", "DawidSkeneROVER")
    biggest = max(abs(cell["classes"][n]["wer"] - cell["classes"]["ROVER"]["wer"]) for cell in cells for n in learned)
    assert f"{biggest:.3f}" == "0.064"
    spread = max(cell["order"]["highest"] - cell["order"]["lowest"] for cell in cells)
    assert f"{spread:.2f}" == "0.15"
    # no cell has the joint error ratio and the share of equal wrong outputs of the real systems
    assert not [c for c in cells if c["joint_error_ratio"] >= 5.3 and 0.52 <= c["same_output_share"] <= 0.75]
    assert max(c["joint_error_ratio"] for c in cells if 0.52 <= c["same_output_share"] <= 0.75) < 2.9
    main = stored()["one good/weak"]
    wins = [main[c]["classes"]["ROVER"]["vs_best"] for c in ("0.0", "0.1", "0.2", "0.3")]
    assert all(w["high"] < 0 for w in wins) and main["0.5"]["classes"]["ROVER"]["vs_best"]["low"] > 0
    # the ratio cannot pass 1 / the larger error rate of the two sources
    assert 1 / (0.02 + 0.98 * 0.08) == pytest.approx(10.2, abs=0.05)
    assert 1 / (0.02 + 0.98 * 0.14) == pytest.approx(6.4, abs=0.05)


def test_the_example_of_the_page_with_the_accuracies_of_fit():
    refs = shared.references(0)
    hyps = shared.sources(refs, "one good", "weak", 0.5, 0)
    fit = BayesROVER().fit(hyps[:200], [" ".join(r) for r in refs[:200]])
    assert [round(p, 3) for p in fit.accuracies] == [0.933, 0.831, 0.834, 0.834, 0.834]
    # source 0 gives A, sources 1 and 2 give B, sources 3 and 4 give two other words: the odds of B against A
    from pyrover.reliability import _posterior

    q, _ = _posterior(list(enumerate([0, 1, 1, 2, 3])), fit.accuracies, 10)
    assert q[1] / q[0] == pytest.approx(15.9, abs=0.05)
    q, _ = _posterior(list(enumerate([0, 1, 2, 3, 4])), fit.accuracies, 10)  # one source of 0.831 against the good one
    assert q[0] > q[1]


def spies(monkeypatch):
    """Subclasses that record the nets they vote on and the arguments of fit."""
    made = {"bayes": [], "ds": [], "avg": [], "max": []}

    def spy(cls, key):
        class Spy(cls):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.nets, self.fits = set(), []
                made[key].append(self)

            def vote(self, network):
                self.nets.add(id(network))
                return super().vote(network)

            def fit(self, *args):
                self.fits.append(args)
                return super().fit(*args)

        return Spy

    monkeypatch.setattr(shared, "BayesROVER", spy(BayesROVER, "bayes"))
    monkeypatch.setattr(shared, "DawidSkeneROVER", spy(DawidSkeneROVER, "ds"))
    monkeypatch.setattr(shared, "AvgConfidenceROVER", spy(AvgConfidenceROVER, "avg"))
    monkeypatch.setattr(shared, "MaxConfidenceROVER", spy(MaxConfidenceROVER, "max"))
    return made


def test_every_choice_is_scored_on_the_development_part_and_the_choice_is_used(small, monkeypatch):
    made = spies(monkeypatch)
    run = shared.run_cell("one good", "weak", 0.5, 0)
    refs = shared.references(0)
    hyps = shared.sources(refs, "one good", "weak", 0.5, 0)
    # the tried settings vote on the same 20 development nets; the one used votes on 20 other nets
    for key, name in (("avg", "AvgConfidenceROVER"), ("max", "MaxConfidenceROVER")):
        *tried, used = made[key]  # nine settings on the development part, then the chosen one
        assert len(tried) == 9 and all(len(r.nets) == 20 for r in tried)
        assert len(used.nets) == 20 and not used.nets & set.union(*(r.nets for r in tried))
        assert (used.voter.alpha, used.voter.null_conf) == tuple(run["chosen"][name])
    (bayes,) = made["bayes"]
    assert len(bayes.nets) == 40 and bayes.labels == run["chosen"]["BayesROVER"]
    assert bayes.fits == [(hyps[:20], [" ".join(r) for r in refs[:20]])]
    assert len(made["ds"]) == 4
    used = [r for r in made["ds"] if len(r.nets) == 40]
    assert len(used) == 1 and used[0].labels == run["chosen"]["DawidSkeneROVER"]
    assert all(r.fits == [(hyps[:20],)] for r in made["ds"])


def test_source_orders_follow_the_documented_permutations(small):
    run = shared.run_cell("one good", "weak", 0.3, 1)
    refs = shared.references(1)[20:40]
    hyps = shared.sources(shared.references(1), "one good", "weak", 0.3, 1)[20:40]
    expected = []
    for o in range(3):
        rng = random.Random(f"1:order:{o}")
        total = 0
        for r, h in zip(refs, hyps):
            perm = list(range(5))
            rng.shuffle(perm)
            total += shared.errors(r, ROVER().combine([h[i] for i in perm]).text)
        expected.append(total)
    assert run["order_errors"] == expected and len(set(expected)) > 1


def test_the_pooled_best_single_source_is_the_one_chosen_on_the_development_part(monkeypatch):
    # position 20 is wrong in the same way in every source: the pairs share an error.
    # Development errors: source 0 has 4, source 1 has 3, source 2 has 2. Test errors: 6, 1 and 2.
    handmade(monkeypatch,
             {0: ("a", [0, 1, 2]), 1: ("b", [3, 4]), 2: ("c", [5])},
             {0: ("a", [0, 1, 2, 3, 4]), 1: ("b", []), 2: ("c", [6])}, shared_word="z")
    cell = shared.run_cell_pooled("equal", "all", 0.0)
    assert cell["best_single"] == {"wer": pytest.approx(8.0), "source": [2]}
    assert cell["source_wer"] == pytest.approx([24.0, 4.0, 8.0])
    assert cell["same_output_share"] == 1.0


def test_overlap_confidence_is_used(small):
    refs = shared.references(0)[:20]
    hyps = shared.sources(refs, "equal", "all", 0.0, 0)
    kept = [t.conf for r, h in zip(refs, hyps) if len(h[0].tokens) == 25
            for t, w in zip(h[0].tokens, r) if t.value == w]
    assert min(kept) < 0.55 and min(kept) >= 0.3  # "informative" would give 0.6 at least


def test_the_fit_of_the_chosen_number_of_labels_is_the_one_that_votes(monkeypatch):
    handmade(monkeypatch, {0: ("a", [0]), 1: ("b", [1]), 2: ("c", [2])}, {0: ("a", [0]), 1: ("b", [1]), 2: ("c", [2])})

    class Fake:
        """Right only with 100 labels."""

        def __init__(self, labels=10):
            self.labels = labels

        def fit(self, hyps):
            return self

        def vote(self, network):
            return ROVER().vote(network) if self.labels == 100 else type("R", (), {"text": ""})()

    monkeypatch.setattr(shared, "DawidSkeneROVER", Fake)
    run = shared.run_cell("equal", "all", 0.0, 0)
    assert run["chosen"]["DawidSkeneROVER"] == 100
    assert run["test_errors"]["DawidSkeneROVER"] == [0] * 4


def test_the_label_counts_on_the_page_come_from_the_stored_numbers():
    chosen = {n: [x for s in stored().values() for c in s.values() for x in c["classes"][n]["chosen"]]
              for n in ("BayesROVER", "DawidSkeneROVER")}
    assert (len(chosen["BayesROVER"]), chosen["BayesROVER"].count(3)) == (75, 75)
    assert (len(chosen["DawidSkeneROVER"]), chosen["DawidSkeneROVER"].count(3)) == (75, 73)
    assert sorted(set(chosen["DawidSkeneROVER"])) == [3, 100, 500]


def test_the_weight_search_makes_a_second_pass():
    # the first weight helps only after the fourth is 0
    def dev_errors(weights, alpha, null_conf):
        return 10 if weights[3] else 5 if weights[0] == 2 else 8

    assert shared.choose_system_weights(dev_errors) == ((2.0, 1.0, 1.0, 0.0, 1.0), 0.2, 0.0)


def test_the_weight_search_chooses_alpha_and_null_conf_again():
    def dev_errors(weights, alpha, null_conf):
        if weights[0] != 2:
            return 10
        return 3 if (alpha, null_conf) == (0.8, 0.5) else 5

    assert shared.choose_system_weights(dev_errors) == ((2.0, 1.0, 1.0, 1.0, 1.0), 0.8, 0.5)


def test_the_weight_study_chooses_on_the_development_references(monkeypatch):
    # One source says x with confidence 0.9, four say y with 0.1. The development reference is x, so the
    # first source needs weight 2. The test reference is y, which unit weights already give.
    words = [("x", 0.9)] + [("y", 0.1)] * 4
    net = ROVER().align([Hypothesis((Token(v, conf=c),)) for v, c in words])
    monkeypatch.setattr(shared, "weight_nets", lambda *cell: ([["x"], ["y"]], [net, net]))
    monkeypatch.setattr(shared, "DEV", 1)
    run = shared.run_weights_seed("equal", 0.0, 0)
    assert run["chosen"] == [[2.0, 1.0, 1.0, 1.0, 1.0], 0.2, 0.0]
    assert (run["test_errors"]["SystemWeightedConfidenceROVER"], run["test_errors"]["unit weights"]) == ([1], [0])
