"""The docs tables of simulated results, their files in docs/data and the bench scripts agree.

The page shows the table of the file, and the script gives a small part of the file again. Every simulation is a script
in bench/. The test files of the classes run agreement, calibration, chars, class-aware, consensus-mt, dover, fuzz,
irover and labels again.
"""
from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "docs" / "img")]

import aligners  # noqa: E402
import cnc  # noqa: E402
import frames  # noqa: E402
import fuzz  # noqa: E402
import g2p  # noqa: E402
import irover  # noqa: E402
import iterative  # noqa: E402
import llm  # noqa: E402
import ocr  # noqa: E402
import report_public  # noqa: E402
import results  # noqa: E402
import shared  # noqa: E402
from helpers import close  # noqa: E402
from plot_results import FIGURES  # noqa: E402

from pyrover import FrameROVER  # noqa: E402

DOCS = ROOT / "docs"
ALGORITHMS = "algorithms/"
PAGES = {
    "agreement": {"*": [ALGORITHMS + "AgreementROVER"]},
    "aligners": {"*": ["aligners"]},
    "calibration": {"*": ["calibration"]},
    "chars": {"CharROVER": [ALGORITHMS + "CharROVER"], "TwoLevelROVER": [ALGORITHMS + "TwoLevelROVER"]},
    "class_aware": {"*": [ALGORITHMS + "ClassAwareROVER"]},
    "cnc": {"*": [ALGORITHMS + "ConfusionNetworkCombination"]},
    "consensus_mt": {"*": [ALGORITHMS + "ConsensusMT"]},
    "dover": {"DOVER": [ALGORITHMS + "DOVER"], "DOVERLap": [ALGORITHMS + "DOVERLap"]},
    "frames": {"*": [ALGORITHMS + "FrameROVER"]},
    "g2p": {"*": ["domains/g2p"]},
    "irover": {"*": [ALGORITHMS + "IROVER"]},
    "iterative": {"*": [ALGORITHMS + "IterativeROVER"]},
    "labels": {
        "weights, error rates": [ALGORITHMS + "LabelROVER"], "weights, differences": [ALGORITHMS + "LabelROVER"],
        "stacked, error rates": [ALGORITHMS + "TagPairROVER", ALGORITHMS + "WPDVROVER"],
        "stacked, differences": [ALGORITHMS + "TagPairROVER", ALGORITHMS + "WPDVROVER"],
    },
    "llm": {"*": ["domains/llm"]},
    "ocr": {"*": ["domains/ocr"]},
}


def page(name: str) -> str:
    return (DOCS / f"{name}.md").read_text(encoding="utf-8")


# ---- the pages show the files -------------------------------------------------------------------------------

@pytest.mark.parametrize("script", PAGES)
def test_the_tables_of_the_page_are_those_of_the_file(script):
    module = importlib.import_module(script)
    for name, text in module.tables(results.load(script.replace("_", "-"))).items():
        pages = PAGES[script].get(name) or PAGES[script]["*"]
        for p in pages:
            assert text in page(p), f"{name} of {p}: run bench/{script}.py and copy the table that it prints"


def test_the_split_and_merge_table_is_that_of_the_file():
    assert report_public.split_merge_table(report_public.load()) in page(ALGORITHMS + "SplitMergeROVER")


def test_the_counts_of_the_split_and_merge_text_come_from_the_file():
    sets = report_public.load()
    dev = [round(x, 9) for r in sets.values() for x in report_public.against_crowdkit(r)[1]]
    counts = sum(x > 0 for x in dev), len(dev), sum(x < 0 for x in dev), dev.count(0)
    assert "it is worse in {} of {} cases, better in {} and equal in {}".format(*counts) in page(ALGORITHMS + "SplitMergeROVER")
    (sizes,) = {tuple(sorted(map(int, r["classes"]["SplitMergeROVER"]["dev_wer_by_k"]))) for r in sets.values()}
    assert f"With {', '.join(map(str, sizes[:-1]))} and {sizes[-1]} sources on six sets" in page(ALGORITHMS + "SplitMergeROVER") and len(sets) == 6


def test_the_rendering_by_hand():
    assert results.table(["A", "B"], "lr", [["x", 1]]) == "| A | B |\n| :--- | ---: |\n| x | 1 |"
    assert results.difference({"delta": 0.01234, "low": -0.005, "high": 0.02}) == "+1.23 [-0.50, +2.00]"
    assert results.difference({"delta": 0.01234, "low": -0.005, "high": 0.02}, 4, 1) == "+0.0123 [-0.0050, +0.0200]"
    # 2 errors in 10 words against 1 in 10 in every group: each bootstrap sample has the difference 0.1
    assert results.against([(10, 2)] * 5, [(10, 1)] * 5, seed=0) == pytest.approx({"delta": 0.1, "low": 0.1, "high": 0.1})


def test_the_cells_of_the_aligner_page_follow_from_the_counts():
    text = page("aligners")
    for setting, data in results.load("aligners").items():
        words = sum(map(sum, data["words"]))
        assert [len(w) for w in data["words"]] == [200] * 5
        for name, x in data["aligners"].items():
            assert all(len(seed) == 200 for key in ("errors", "sum_of_pairs", "changed") for seed in x[key])
            pairs, changed = sum(map(sum, x["sum_of_pairs"])) / 1000, sum(map(sum, x["changed"])) / 3000
            assert f"| `{name}` | {pairs:.2f} | {changed:.4f} | " in text, (setting, name)
            for key, base in (("pooled", "given"), ("against_centroid", "centroid")):
                delta = (sum(map(sum, x["errors"])) - sum(map(sum, data["aligners"][base]["errors"]))) / words
                assert x[key]["delta"] == pytest.approx(delta, abs=1e-12)


def test_the_table_of_the_comparison_with_tercom():
    # for the first three rows, tests/test_ter_tercom.py compares `ter` with every pair of the file in the slow run, and with a part of them by default
    lines = (ROOT / "tests" / "data" / "tercom_golden.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = [json.loads(line) for line in lines]
    rows = re.findall(r"^\| .+ \| ([\d,]+) \| ([\d,]+) \|$", page("ter").split("| Check | Pairs equal | Pairs |")[1], re.M)
    beams = sum(p["beam20"] == p["beam1000"] for p in pairs)
    assert rows == [(f"{len(pairs):,}",) * 2] * 3 + [(f"{beams:,}", f"{len(pairs):,}")]


def test_the_pooled_intervals_of_the_refinement_page_are_those_of_the_aligners():
    text, data = page(ALGORITHMS + "IterativeROVER"), results.load("aligners")["mixed"]
    words = sum(map(sum, data["words"]))
    x = data["aligners"]

    def wer(name):
        return f"{sum(map(sum, x[name]['errors'])) / words:.4f}"

    def pooled(name, key):
        return results.difference(x[name][key], 4, 1)

    first, better = (pooled(n, "pooled").split(" ", 1) for n in ("iterative", "iter_better"))
    assert (f"the pooled WER is {wer('given')} for `given`, {wer('iterative')} for the default iteration (delta {first[0]}, interval {first[1]}) "
            f"and {wer('iter_better')} for `keep=\"better\"` (delta {better[0]}, interval {better[1]}). With a `centroid` base the WER is {wer('iter_centroid')}. "
            f"Against plain `order=\"centroid\"` (WER {wer('centroid')})") in text
    assert (f"(`iterative` {pooled('iterative', 'against_centroid')}, `keep=\"better\"` {pooled('iter_better', 'against_centroid')}, "
            f"centroid base {pooled('iter_centroid', 'against_centroid')})") in text


# ---- the scripts give the files ------------------------------------------------------------------------------

@pytest.mark.parametrize("setting", aligners.SETTINGS)
def test_the_first_items_of_the_aligners(setting):
    channel, names = aligners.SETTINGS[setting]
    data = results.load("aligners")[setting]
    references, sources = aligners.simulate(0, channel)
    assert data["words"][0] == [len(r) for r in references]
    assert list(data["aligners"]) == list(names)
    for name, x in data["aligners"].items():
        found = zip(*aligners.measure(name, references[:6], sources[:6], 0))
        assert [list(c) for c in found] == [x[key][0][:6] for key in ("errors", "sum_of_pairs", "changed")], name


def test_one_interval_of_the_aligners():
    data = results.load("aligners")["mixed"]
    counts = {n: list(zip(data["words"][1], data["aligners"][n]["errors"][1])) for n in ("centroid", "given")}
    assert close(results.against(counts["centroid"], counts["given"], seed=1), data["aligners"]["centroid"]["per_seed"][1])


def test_the_first_cases_of_the_confusion_networks():
    data = results.load("cnc")
    n = 60
    assert [list(c) for c in zip(*cnc.random_cases(n))] == [data["random"][k][:n] for k in ("layout", "text", "weighted_text")]
    assert [len(v) for v in data["random"].values()] == [2000] * 3
    for i, rate in enumerate(cnc.RATES):
        found = zip(*cnc.simulated(rate, range(3)))
        assert [list(c) for c in found] == [rows[i][:3] for rows in data["errors"].values()]


def test_an_equal_layout_gives_an_equal_text():
    cases = results.load("cnc")["random"]
    differ = sum(text and not layout for layout, text in zip(cases["layout"], cases["text"]))
    assert f"where the two slot layouts are equal, the texts are equal: {differ} cases differ." in page(ALGORITHMS + "ConfusionNetworkCombination")


def test_the_intervals_of_the_confusion_networks_follow_from_the_errors():
    data = results.load("cnc")
    assert close(cnc.intervals(data["errors"]), data["against"])


def test_the_seeds_that_the_text_about_character_votes_counts():
    shared, text = results.load("chars")["shared"], page(ALGORITHMS + "CharROVER")
    aligned, left = ([r[name]["word_vs_rover"] for r in shared] for name in ("CharROVER", "ISRIVote"))
    assert all(x["delta"] > 0 for x in aligned) and not any(x["delta"] < 0 for x in left)
    assert f"above that of `ROVER` on every seed, with an interval above 0 on {sum(x['low'] > 0 for x in aligned)} of 5 seeds" in text
    assert f"not below that of `ROVER` on any seed, with an interval above 0 on {sum(x['low'] > 0 for x in left)} of 5 seeds" in text


def test_the_numbers_in_the_text_about_irover():
    text, data = page(ALGORITHMS + "IROVER"), results.load("irover")

    def ends(x, system="ROVER"):
        return [f"{100 * x['against'][system][k]:.2f}" for k in ("delta", "low", "high")]

    def means(name, system):
        return results.mean(irover.wer(x, system) for x in data[name].values())

    x = data["informative"]["1"]
    assert "The difference is {} points, with the 95 % interval {} to {}.".format(*ends(x)) in text
    rates = [f"{c.substitution:.2f}" for c in irover.CHANNELS["unequal noise"]]
    assert f"The substitution rates are {', '.join(rates[:-1])} and {rates[-1]}. The WER is" in text
    x = data["unequal noise"]["3"]
    assert (f"The WER is {irover.wer(x, 'IROVER'):.2f} % for `IROVER` and {irover.wer(x, 'ROVER'):.2f} % for `ROVER()`. "
            "The difference is {} points, with the 95 % interval {} to {}.".format(*ends(x))) in text
    assert f"in every seed, by {means('equal noise', 'ROVER') - means('equal noise', 'IROVER'):.1f} points on average" in text
    gap = means("equal noise", "IROVER") - means("equal noise", "IROVER, no confidence")
    assert f"the mean difference between the two columns of `IROVER` is {gap:.2f} points" in text
    penalty = [f"{means(name, system):.2f} %" for name in ("equal noise", "unequal") for system in ("ROVER, null penalty", "IROVER")]
    assert "The means are {} against {} for the equal sources, and {} against {} for the unequal sources.".format(*penalty) in text
    slots = data["changed slots"]
    ties, changed = sum(n for tie, *_, n in slots if tie), sum(n for *_, n in slots)
    assert f"{ties} of the {changed} changes are ties" in text
    first = data["equal noise"]["21"]["errors"]
    assert (f"`IROVER` changes {changed} decisions of `ROVER()`, and the errors go from {sum(first['ROVER'])} "
            f"to {sum(first['IROVER, no confidence'])}:") in text

    def below(system, *names):
        runs = {seed: x["against"][system] for name in names for seed, x in data[name].items()}
        return [seed for seed, x in runs.items() if x["high"] < 0], [seed for seed, x in runs.items() if x["low"] <= 0 <= x["high"]]

    low, holds = below("ROVER", "equal noise")
    assert holds == ["22"] and f"The interval is below 0 on {len(low)} seeds. On seed 22, it holds 0." in text
    low, holds = below("ROVER, null penalty", "equal noise", "unequal")
    assert low == ["23", "26"] and "below 0 on seeds 23 and 26, where `IROVER` has fewer errors" in text
    assert f"The interval holds 0 on the other {len(holds)} seeds." in text


def test_the_text_about_agreement_and_one_coin():
    pairs = [x["against"]["AgreementROVER minus OneCoinROVER"] for x in results.load("agreement").values()]
    assert max(abs(x["delta"]) for x in pairs) < 0.0011 and all(x["low"] <= 0 <= x["high"] for x in pairs)
    assert "differ by less than 0.11 points in each row, and the interval of their difference contains 0" in page(ALGORITHMS + "AgreementROVER")


def test_the_text_about_agreement_and_one_coin_on_the_public_sets():
    text, sets = page(ALGORITHMS + "AgreementROVER"), results.load("public")["sets"]
    ours, other = ({s: x["classes"][name]["against_rover"] for s, x in sets.items()} for name in ("AgreementROVER", "OneCoinROVER"))
    assert [s for s in sets if ours[s] != other[s]] == ["voxpopuli"]
    x = other["voxpopuli"]
    assert set(ours["voxpopuli"].values()) == {0}
    assert f"its WER is {x['delta']:.2f} points lower than that of `OneCoinROVER`" in text
    assert f"against `ROVER()`, {x['delta']:+.2f} [{x['delta_low']:+.2f}, {x['delta_high']:+.2f}], is thus" in text


def test_the_text_about_doverlap_and_dover():
    runs = [r["against"]["DOVERLap minus DOVER"] for r in results.load("dover")["DOVERLap"]]
    assert all(x["delta"] < 0 for x in runs)
    held = [seed for seed, x in enumerate(runs) if x["low"] <= 0 <= x["high"]]
    assert len(held) == 1
    assert f"a lower rate than DOVER in all seeds, and the interval of seed {held[0]} includes 0" in page(ALGORITHMS + "DOVERLap")


def test_the_text_about_the_two_ranks_of_doverlap():
    ranks = [r["against"]["DOVERLap minus DOVERLap, centroid"] for r in results.load("dover")["DOVERLap"]]
    assert max(abs(x["delta"]) for x in ranks) < 0.005 and all(x["low"] <= 0 <= x["high"] for x in ranks)
    assert f"the closest is seed 1, from {ranks[1]['low']:+.4f} to {ranks[1]['high']:+.4f}" in page(ALGORITHMS + "DOVERLap")


def test_a_half_goes_away_from_0():
    # 1 / 2000 = 0.0005 and 835 / 2000 = 0.4175 are halves, 834 / 2000 = 0.417 is not
    assert [llm.decimals(n, 2000) for n in (1, -1, 835, 834, 2000, 0)] == ["0.001", "-0.001", "0.418", "0.417", "1.000", "0.000"]


def test_the_first_cases_of_the_frame_vote():
    for draw, rows in results.load("frames").items():
        assert [(x["sources"], x["median"], x["noise"]) for x in rows] == [
            (s, m, n) for s in frames.SOURCES for m in frames.MEDIANS for n in frames.NOISE]
        for x in rows:
            assert {len(errors) for errors in x["errors"].values()} == {frames.CASES}
            found = frames.cell(draw, x["sources"], x["median"], x["noise"], cases=2)
            assert found["errors"] == {name: errors[:2] for name, errors in x["errors"].items()}


def test_the_intervals_of_the_frame_vote_follow_from_the_errors():
    for x in results.load("frames")["evaluation"]:
        assert close(frames.intervals(x), x["against"])


def test_the_default_frame_is_the_best_of_the_development_draw():
    assert FrameROVER().frame == frames.best_frame(results.load("frames")["development"])


def test_the_text_about_the_frame_vote():
    data, text = results.load("frames"), page(ALGORITHMS + "FrameROVER")
    rows = {(x["median"], x["noise"]): x["against"] for x in data["evaluation"] if x["sources"] == 3}
    below, above = ({frame: {k for k, x in rows.items() if side(x[frame])} for frame in frames.FRAMES}
                    for side in (lambda d: d["high"] < 0, lambda d: d["low"] > 0))
    counts = len(below["0.02"]), len(rows), len(rows) - len(below["0.02"]) - len(above["0.02"]), len(above["0.02"])
    assert "the interval is below 0 in {} of the {} rows, holds 0 in {} rows, and is above 0 in {} rows.".format(*counts) in text
    assert {k for k in rows if k[1] <= 0.02} - below["0.05"] == {(0.11, 0.02)} and "below 0 in 8 of 9 rows. The exception is 110 ms with 20 ms of noise" in text
    assert not any(noise == 0.05 for keys in below.values() for _, noise in keys)
    assert not any(noise <= 0.01 for _, noise in above["0.02"]) and above["0.02"] == {(m, 0.05) for m in frames.MEDIANS} | {(0.11, 0.02)}
    alone = [min(means, key=means.get) for means in (frames.mean_wer(data["development"], (s,)) for s in (3, 2))]
    assert "the 3 sources alone would give {}, and the 2 sources alone would give {}.".format(*alone) in text
    means = frames.mean_wer(data["development"])
    assert f"The mean of 0.02 is {means['0.05'] - means['0.02']:.2f} points below the mean of 0.05" in text
    same = frames.mean_wer(data["development"], (2,))
    assert f"grows with the frame, from {same['0.01']:.2f} % at 0.01 s to {same['0.1']:.2f} % at 0.1 s" in text and list(same.values()) == sorted(same.values())
    time = {noise: [frames.intervals(x, ["TimeROVER"])["TimeROVER"] for x in data["evaluation"] if (x["sources"], x["noise"]) == (3, noise)]
            for noise in frames.NOISE}
    low = max(noise for noise in time if all(d["delta"] < 0 for n in time if n <= noise for d in time[n]))
    (high,) = [noise for noise in time if all(d["delta"] > 0 for d in time[noise])]
    little = [d["high"] < 0 for noise in time if noise <= low for d in time[noise]]
    much = [d["low"] > 0 for d in time[high]]
    assert (f"with a boundary noise of {1000 * low:.0f} ms or less (95 % interval below 0 in {sum(little)} of {len(little)} rows), "
            f"and above it with {1000 * high:.0f} ms (above 0 in {sum(much)} of {len(much)} rows)") in page("choose")
    assert (f"- For `TimeROVER`, the interval is below 0 in {sum(little)} of the {len(little)} rows with {1000 * low:.0f} ms of noise or less, "
            f"and above 0 in all {len(much)} rows with {1000 * high:.0f} ms.") in text and all(much)
    exact = next(x for x in data["evaluation"] if (x["sources"], x["median"], x["noise"]) == (3, 0.11, 0.0))
    assert f"`frame=0.1` has a WER of {frames.wer(exact, '0.1'):.2f} %, and `frame=0.05` has {frames.wer(exact, '0.05'):.2f} %" in text


def test_the_first_cases_of_the_refinement():
    data = results.load("iterative")
    for kind, cases in iterative.cases().items():
        assert {len(xs) for xs in data[kind].values()} == {len(cases)}
        found = zip(*map(iterative.changes, cases[:12]))
        assert [list(c) for c in found] == [xs[:12] for xs in data[kind].values()]


def test_one_seed_of_the_phones():
    assert close(g2p.rows(4), results.load("g2p")[4])


def test_one_seed_of_the_language_model_samples():
    assert close(llm.rows(2, 5, "long-correct"), results.load("llm")["long-correct"]["5"][2])


def test_one_run_of_the_ocr_engines():
    stored = results.load("ocr")["shared"][3]
    references, sources, systems = ocr.fitted(3, "shared")
    assert stored["characters"] == [len(r) for r in references]
    assert list(systems) == list(stored["methods"])
    for name, method in systems.items():
        assert ocr.errors(references[:20], sources[:20], method) == stored["methods"][name]["errors"][:20], name


def test_the_ocr_rates_follow_from_the_errors_of_the_lines():
    for runs in results.load("ocr").values():
        for seed, r in enumerate(runs):
            base = r["methods"]["ROVER"]["errors"]
            assert len(r["characters"]) == 200
            for x in r["methods"].values():
                assert len(x["errors"]) == 200
                assert close({**ocr.rates(r["characters"], x["errors"], base, seed), "errors": x["errors"]}, x)


def test_every_ocr_combination_is_below_the_best_engine_in_each_run():
    for seed, r in ((s, r) for runs in results.load("ocr").values() for s, r in enumerate(runs)):
        best, *methods = [list(zip(r["characters"], x["errors"])) for x in r["methods"].values()]
        assert list(r["methods"])[0].startswith("best engine")
        assert all(results.against(m, best, seed)["high"] < 0 for m in methods)
    alone = [results.mean(next(iter(r["methods"].values()))["cer"] for r in runs) for runs in results.load("ocr").values()]
    assert (f"than the best single engine (mean {alone[0]:.4f} and {alone[1]:.4f}) in each of the 10 runs, "
            "with every paired 95 % interval below 0") in page("domains/ocr")


def test_the_text_about_the_two_ways_to_read_the_poa_network():
    text = page(ALGORITHMS + "alignment-compared")
    differences, data = {}, results.load("alignment-compared")
    path, vote = (sum(data["deletions"][name]["errors"]) for name in ("poa", "poa_vote"))
    assert f"With deletions, the heaviest link has {path} errors and the plain vote has {vote}." in text
    for kind, x in data.items():
        path, vote = (list(zip(x["words"], x[name]["errors"])) for name in ("poa", "poa_vote"))
        differences[kind] = results.difference(results.against(path, vote, seed=0))
    assert "The difference is {} points {}.".format(*differences["deletions"].split(" ", 1)) in text
    assert f"the heaviest link adds {differences['substitutions']} and {differences['insertions']} points" in text
    assert f"With mixed errors, the interval holds 0: {differences['mixed']}." in text


def test_the_pooled_intervals_in_the_text_about_irover():
    text, data = page(ALGORITHMS + "IROVER"), results.load("irover")

    def pooled(group, system, base):
        """The difference over the items of all seeds. Each item has 15 words."""
        ours, other = ([(15, e) for run in data[group].values() for e in run["errors"][name]] for name in (system, base))
        return results.difference(results.against(ours, other, seed=0)).split(" ", 1)

    assert irover.wer(data["equal noise"]["21"], "ROVER") == pytest.approx(100 * 148 / (200 * 15))
    gap, ends = pooled("equal noise", "IROVER", "IROVER, no confidence")
    assert f"({gap} {ends} over all seeds)" in text
    alone = results.difference(data["equal noise"]["21"]["against"]["IROVER, no confidence"])
    assert f"On seed 21 alone, the noise adds errors ({alone})" in text
    penalty, ours = ([" points ".join(pooled(group, system, "ROVER")) for group in ("equal noise", "unequal")]
                     for system in ("ROVER, null penalty", "IROVER"))
    assert f"by {penalty[0]} for the equal sources and by {penalty[1]} for the unequal sources. `IROVER` changes it by {ours[0]} and by {ours[1]}." in text


def test_the_sums_of_pairs_of_the_two_ways_to_iterate():
    mixed = results.load("aligners")["mixed"]["aligners"]
    better, plain = ([(1, x) for seed in mixed[name]["sum_of_pairs"] for x in seed] for name in ("iter_better", "iterative"))
    d = results.difference(results.against(better, plain, seed=0), 2, 1)
    assert f"is lower than that of `iterative` ({d})" in page("aligners")


def test_the_values_in_the_text_about_the_iterative_aligners():
    text, data = page("aligners"), results.load("aligners")["mixed"]
    x, words = data["aligners"], sum(map(sum, data["words"]))
    pairs = {name: f"{sum(map(sum, a['sum_of_pairs'])) / 1000:.2f}" for name, a in x.items()}
    wer = {name: f"{sum(map(sum, a['errors'])) / words:.4f}" for name, a in x.items()}
    seeds = x["iterative"]["per_seed"]
    first, second, third = [i for i, d in enumerate(seeds) if d["high"] < 0]
    (higher,) = [i for i, d in enumerate(seeds) if d["delta"] > 0]
    assert x["iterative"]["pooled"]["high"] < 0
    assert (f"lower sum of pairs ({pairs['iterative']} against {pairs['given']}) and a lower WER than `given`. The pooled WER interval excludes 0, "
            f"and so do those of seeds {first}, {second} and {third}. In seed {higher} the WER is higher by {seeds[higher]['delta']:.4f}.") in text
    assert min(pairs, key=pairs.get) == "iter_better" and x["iter_better"]["pooled"]["high"] < 0
    assert (f"lowest mean sum of pairs ({pairs['iter_better']}) and, with `iterative`, a pooled interval that excludes 0 "
            f"({x['iter_better']['pooled']['delta']:+.4f}). Its WER ({wer['iter_better']}) shows no difference from that of `centroid` ({wer['centroid']}).") in text
    above = sum(sum(a) > sum(b) for a, b in zip(x["iter_centroid"]["sum_of_pairs"], x["centroid"]["sum_of_pairs"]))
    assert f"higher than that of `centroid` in {above} seeds ({pairs['iter_centroid']} against {pairs['centroid']} in the mean)" in text


def test_the_order_sensitivities_in_the_text_about_the_iteration():
    mixed = results.load("aligners")["mixed"]["aligners"]
    given, plain, better = (f"{sum(map(sum, mixed[name]['changed'])) / 3000:.4f}" for name in ("given", "iterative", "iter_better"))
    assert f"of `given` ({given}) to {plain} (`iterative`) and {better} (`iter_better`)" in page("aligners")


def test_the_factors_of_the_character_cost_are_those_of_its_table_of_times():
    text = page("costs")
    times = text.split("### Measured times\n")[1].split("\n## ")[0]
    short = re.search(r"^\| 5 sources of 30 tokens \| (\d+) combines per second \| (\d+) combines per second \|$", times, re.M)
    long = re.search(r"^\| 5 sources of 2,000 tokens \| ([\d.]+) s \| ([\d.]+) s \|$", times, re.M)
    assert "| `ZeroOne` | `CharCost` |" in times and "(#measured-times)" in text
    assert f"about {int(short[1]) / int(short[2]):.1f} times the time of `ZeroOne` for 5 sources of 30 tokens" in text
    assert f"about {float(long[2]) / float(long[1]):.1f} times for 5 sources of 2,000 tokens" in text


def test_the_direction_of_the_measures_of_the_calibration():
    sources = [x for method in results.load("calibration")["scores"].values() for x in method]
    assert len(sources) == 6 and all(x["ece"][1] < x["ece"][0] and x["nce"][1] > x["nce"][0] for x in sources)
    assert "Both methods give the simulated sources a lower ECE and a higher NCE." in page("calibration")


def test_the_runs_that_the_text_about_moved_phrases_counts():
    data = results.load("consensus-mt")
    below = [r["ConsensusMT"]["TER"][2] < 0 for runs in data.values() for r in runs]
    text = page(ALGORITHMS + "ConsensusMT")
    assert f"The interval is below 0 in {sum(below)} of {len(below)} runs." in text
    wer = [r["MultiSkeletonMT"]["WER"][2] for r in data["moderate"]]
    (seed,) = [i for i, high in enumerate(wer) if high >= 0]
    assert len(wer) == 5 and f"below 0 in four seeds (the upper end is {wer[seed]:+.2f} in seed {seed})" in text
    assert all(r["MultiSkeletonMT"]["TER"][2] < 0 for runs in data.values() for r in runs)
    held = [i for i, r in enumerate(data["hard"]) if r["best single"]["TER"][1] <= 0 <= r["best single"]["TER"][2]]
    assert held == list(range(held[0], held[-1] + 1)) and f"includes 0 in seeds {held[0]} to {held[-1]}." in text


def test_the_seeds_that_the_text_about_the_label_classes_counts():
    weights, stacked = (([r["rate"] for r in results.load("labels")[study]]) for study in ("weights", "stacked"))
    text = page(ALGORITHMS + "LabelROVER")
    classes = [name for name in weights[0] if name.endswith("ROVER")]
    assert len(classes) == 4 and all(min(classes, key=r.get) == "PrecisionRecallROVER" for r in weights)
    assert f"`PrecisionRecallROVER` has fewer errors than `LabelROVER` in all {len(weights)} seeds" in text
    text = page(ALGORITHMS + "WPDVROVER")
    assert all(r["WPDVROVER"] < r["PrecisionRecallROVER"] for r in stacked)
    assert f"`WPDVROVER` has fewer errors than `PrecisionRecallROVER` in all {len(stacked)} seeds" in text
    simulated = results.load("simulations")
    d = simulated["tables"]["tags"]["classes"]["TagPairROVER"]["against_base"]
    assert d["low"] <= 0 <= d["high"] and f"over {len(simulated['test_seeds'])} seeds the [interval of that difference](#run-on-simulated-data) holds 0" in text
    gaps = [round(100 * (r["TagPairROVER"] - r["WPDVROVER"]), 2) for r in stacked]
    assert min(gaps) == 0 and gaps.count(0) == 1
    assert f"at most {max(gaps):.2f} points below `TagPairROVER`, and it is equal in seed {gaps.index(0)}." in text


def test_the_counts_in_the_text_about_the_public_sets():
    sets = results.load("public")["sets"]
    names = {"commonvoice": "Common Voice", "fleurs": "FLEURS", "minds14": "MINDS-14", "mls": "MLS", "mtedx": "mTEDx", "voxpopuli": "VoxPopuli"}
    sides = {"above": [], "below": [], "none": []}
    for key, name in names.items():
        x = sets[key]["classes"]["WeightedWordVote"]["against_rover"]
        sides["above" if x["delta_low"] > 0 else "below" if x["delta_high"] < 0 else "none"].append(name)
    listed = {side: " and ".join(filter(None, [", ".join(found[:-1]), found[-1]])) for side, found in sides.items()}
    assert "It gains less than `ROVER` on {above}, and more on {below}. {none} show no difference".format(**listed) in page("benchmark")
    assert all(x["classes"]["WeightedWordVote"]["delta_high"] < 0 for x in sets.values())
    assert "`WeightedWordVote` has a 95 % interval below 0 on all six sets." in page("benchmark") and len(sets) == 6
    less = [names[key] for key in names if sets[key]["classes"]["MajoritySelect"]["against_rover"]["delta_low"] > 0]
    assert f"- On {', '.join(less[:-1])} and {less[-1]}, `MajoritySelect` gains less than `ROVER`: the 95 % interval of its difference to `ROVER` is above 0." in page("benchmark")
    bayes = [x["classes"]["BayesROVER"]["accuracies"] for x in sets.values()]
    assert 0.05 <= max(max(a) - min(a) for a in bayes) < 0.06
    assert page("benchmark").count("differ by less than 0.06") == 2 and page("benchmark").count("differ by less than") == 2
    learned = {key: x["classes"]["AgreementROVER"]["accuracies"] for key, x in sets.items()}
    spread = {key: max(a) - min(a) for key, a in learned.items()}
    assert [key for key, d in spread.items() if d >= 0.06] == ["mls"]
    assert f"less than 0.06 on five sets, and by {spread['mls']:.2f} on MLS" in page(ALGORITHMS + "AgreementROVER")


def test_the_counts_in_the_text_about_rasa_isri_and_the_samples():
    rasa = {key: x["embedding_classes"]["RASA(by=source)"]["delta_pooled_vs_ROVER"] for key, x in results.load("crowd")["splits"].items()}
    above = [x["delta"] for x in rasa.values() if x["low"] > 0]
    other = rasa["dev-other"]
    assert len(above) == 3 and other["low"] <= 0 <= other["high"]
    assert (f"on three of the four splits of CrowdSpeech, by {min(above):+.2f} to {max(above):+.2f} points. "
            f"On dev-other the difference is {other['delta']:+.2f}, and its interval holds 0.") in page(ALGORITHMS + "RASA")
    assert "it had more errors than `ROVER()` on three of four splits" in page(ALGORITHMS + "RASA")
    flat = [run["sum normalized"] for runs in results.load("llm")["flat"].values() for run in runs]
    assert sum(x["low"] > 0 for x in flat) == 1 and not any(x["high"] < 0 for x in flat)
    assert f"One of its {len(flat)} intervals is above 0, and the others hold 0." in page("domains/llm")
    runs = [run for sizes in results.load("llm")["long-correct"].values() for run in sizes]
    assert all(min(list(run)[2:], key=lambda name: run[name]["acc"]) == "mean unnormalized" for run in runs)
    assert f"the lowest accuracy of the four variants in all {len(runs)} runs" in page("domains/llm")
    means = [results.mean(run["sum normalized"]["delta"] for run in runs) for runs in results.load("llm")["flat"].values()]
    assert f"is within {max(map(abs, means)):.3f} of the vote" in page("domains/llm")
    lower = [r["ISRIVote"]["word"] < r["CharROVER"]["word"] for r in results.load("chars")["shared"]]
    assert (sum(lower), len(lower)) == (4, 5) and "in four of five seeds with shared errors" in page(ALGORITHMS + "ISRIVote")


def test_the_text_about_weights_from_model_scores():
    def cells(link, name):
        return [d for x in results.load("cross")["scenarios"] if x["link"] == link for d in x[name].values() if "delta" in d]

    for name in ("MBRSelect", "ROVER"):
        assert not any(d["high"] < 0 for link in ("weak", "none") for d in cells(link, name))
    strong = [-d["delta"] for d in cells("strong", "MBRSelect")]
    assert all(d["high"] < 0 for d in cells("strong", "MBRSelect")) and all(d["low"] > 0 for d in cells("none", "MBRSelect"))
    assert f"by {min(strong):.2f} to {max(strong):.2f} points. They raised it when the scores were noise." in page(ALGORITHMS + "MBRSelect")
    counts = {link: (sum(d["high"] < 0 for d in found), sum(d["low"] > 0 for d in found), len(found))
              for link in ("strong", "weak", "none") for found in [cells(link, "ROVER")]}
    assert counts["weak"][0] == counts["none"][0] == 0
    below, above, total = counts["strong"]
    assert f"strongly linked to the errors, the 95 % interval of the change was below 0 (fewer errors) in {below} of {total} cells and above 0 (more errors) in {above}.\n" in page(ALGORITHMS + "ROVER")
    assert "- With a weak link, it was below 0 in no cell and above 0 in {1} of {2}.\n".format(*counts["weak"]) in page(ALGORITHMS + "ROVER")
    assert "- With scores that were noise, it was below 0 in no cell and above 0 in {1} of {2}.\n".format(*counts["none"]) in page(ALGORITHMS + "ROVER")


def test_the_advice_of_the_ranked_word_vote_names_the_class_that_beats_it():
    tables = results.load("simulations")["tables"]
    text = page(ALGORITHMS + "WeightedWordVote").split("## When to use it", 1)[1].split("## Details", 1)[0]
    pairs = []
    for setting in ("independent", "shared"):
        ranked, plain = (tables[f"words/{setting}"]["classes"][name] for name in ("WeightedWordVote", "MajoritySelect"))
        assert plain["high"] < ranked["low"]
        pairs += [f"{ranked['error']:.2f}", f"{plain['error']:.2f}"]
    assert ("With independent errors, the character error rate was {} % for `WeightedWordVote` and {} % for `MajoritySelect`. "
            "With shared errors, it was {} % and {} %.").format(*pairs) in text


def test_the_statement_about_equal_accuracies_of_the_classes():
    flat = results.load("class-aware")["flat"]
    assert flat["ROVER"]["errors"] == flat["BayesROVER"]["errors"] == flat["ClassAwareROVER"]["errors"]


# ---- the system weights --------------------------------------------------------------------------------------

def test_the_system_weight_table_is_that_of_the_file():
    assert shared.system_weight_table(results.load("system-weights")) in page(ALGORITHMS + "SystemWeightedConfidenceROVER")


def test_the_chosen_system_weights_give_the_stored_errors():
    data = results.load("system-weights")
    cell = data["scenarios"]["one good"]["0.2"]
    refs, nets = shared.weight_nets("one good", 0.2, data["design"]["seeds"][0])
    rover = shared.SystemWeightedConfidenceROVER(*cell["chosen"][0])
    found = sum(shared.errors(r, rover.vote(n).text) for r, n in zip(refs[shared.DEV:], nets[shared.DEV:]))
    assert found == cell["seed_errors"]["SystemWeightedConfidenceROVER"][0]


def test_the_system_weight_errors_of_the_seeds_give_the_stored_wer():
    data = results.load("system-weights")
    design = data["design"]
    assert design["seeds"] == list(shared.WEIGHT_SEEDS) and design["lambdas"] == list(shared.LAMBDAS)
    words = len(design["seeds"]) * (design["references"] - design["development"]) * design["length"]
    for cells in data["scenarios"].values():
        for cell in cells.values():
            for name, errors in cell["seed_errors"].items():
                assert 100 * sum(errors) / words == pytest.approx(cell["wer"][name])


def test_the_system_weight_page_says_what_the_seeds_and_the_weights_give():
    scenarios = results.load("system-weights")["scenarios"]
    errors = scenarios["two noise"]["0.2"]["seed_errors"]
    differences = [a - b for a, b in zip(errors["SystemWeightedConfidenceROVER"], errors["MaxConfidenceROVER"])]
    assert (sum(d < 0 for d in differences), differences.count(0), sum(d > 0 for d in differences)) == (9, 4, 7)
    # 5000 words in the test part of one seed
    assert (min(differences) / 50, max(differences) / 50) == (-0.06, 0.1)
    chosen = [c["chosen"] for cells in scenarios.values() for c in cells.values()]
    assert max(w for cell in chosen for weights, _, _ in cell for w in weights) == 8
    good = [weights[0] for weights, _, _ in scenarios["one good"]["0.5"]["chosen"]]
    assert (good.count(8), good.count(4)) == (16, 4)
    for cell in scenarios["two noise"].values():
        assert sum(weights[3] < 1 and weights[4] < 1 for weights, _, _ in cell["chosen"]) <= 1


def test_the_cells_that_pass_a_correction_for_nine_comparisons():
    def sign_flip(differences):
        sums = {0: 1}
        for d in differences:
            sums = {s: sums.get(s - d, 0) + sums.get(s + d, 0) for s in {t + e for t in sums for e in (d, -d)}}
        return sum(n for s, n in sums.items() if abs(s) >= abs(sum(differences))) / 2 ** len(differences)

    p, smallest = {}, {}
    for scenario, cells in results.load("system-weights")["scenarios"].items():
        for c, cell in cells.items():
            errors = cell["seed_errors"]
            for other in ("MaxConfidenceROVER", "unit weights"):
                differences = [a - b for a, b in zip(errors["SystemWeightedConfidenceROVER"], errors[other])]
                p[other, scenario, c] = sign_flip(differences)
                smallest[other, scenario, c] = 2 / 2 ** sum(d != 0 for d in differences)  # all differences on one side
    assert {key for key, value in p.items() if value < 0.05 / 9} == {
        ("unit weights", "one good", "0.2"), ("unit weights", "one good", "0.5")}
    assert max(p["unit weights", "one good", c] for c in ("0.2", "0.5")) < 0.00001
    assert round(min(v for key, v in p.items() if key[0] == "MaxConfidenceROVER"), 3) == 0.027
    assert {key: value for key, value in smallest.items() if value >= 0.05 / 9} == {
        ("unit weights", "equal", "0.2"): 2 / 2**6, ("unit weights", "equal", "0.5"): 2 / 2**7}


# ---- the fuzz ------------------------------------------------------------------------------------------------

def test_the_page_of_the_fuzz_has_the_numbers_of_the_file():
    text, data = page("robustness"), results.load("fuzz")
    engines, groups = data["engines"], fuzz.by_class(data["engines"])
    ran, refused = data["status"]["ok"], data["status"]["refused"]
    assert ran + refused == data["cases"] == sum(n for n, _ in engines.values()) == 100_000
    assert refused == sum(r for _, r in engines.values())
    assert data["permutation_failures"] == data["hash_differences"] == 0 and data["hash_cases"] == 1000
    assert f"{ran:,} cases ran and passed. {refused:,} cases ended in a refusal" in text

    def cases(*starts):
        return f"{sum(n for name, (n, _) in engines.items() if name.startswith(starts)):,}"

    fitted = f"{sum(n for name, (n, _) in engines.items() if name.endswith('(fit)')):,}"
    assert (f"The fit classes ran in {fitted} cases, `POAROVER` in {cases('POAROVER')}, `ROVER` with `POAligner` in {cases('ROVER[aligner=poa')}, "
            f"`TwoLevelROVER` in {cases('TwoLevelROVER')}, `CharROVER` in {cases('CharROVER')}, `ISRIVote` in {cases('ISRIVote')} and `IterativeROVER` in {cases('IterativeROVER')}.") in text

    rows = re.findall(r"^\| (.+?) \| (0(?:\.\d\d)?) \|$", text.split("| Class | Refused share |")[1].split("\n\n")[0], re.M)
    shown = {name: share for names, share in rows for name in re.findall(r"`(\w+)`", names)}
    assert rows[-1] == ("every other class", "0")
    assert shown == {name: f"{r / n:.2f}" for name, (n, r) in groups.items() if r}


# ---- the figures ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def images():
    """Figure name -> the alt texts of its images in the docs."""
    out: dict[str, set[str]] = {}
    for path in DOCS.rglob("*.md"):
        for alt, target in re.findall(r"!\[(.*?)\]\((\S+?\.png)\)", path.read_text(encoding="utf-8")):
            image = (path.parent / target).resolve()
            assert image.parent == DOCS / "img" and image.exists(), (path, target)
            out.setdefault(image.stem, set()).add(alt)
    return out


@pytest.mark.parametrize("name", FIGURES)
def test_the_figure_shows_the_file_and_its_alt_text_is_on_the_page(name, images):
    data, _, alt = FIGURES[name]()
    assert json.loads(json.dumps(data)) == json.loads((DOCS / "img" / f"{name}.json").read_text(encoding="utf-8"))
    assert images[name] == {alt}


def test_the_mean_of_the_result_files_is_the_same_on_every_python():
    assert results.mean([0.1] * 10) == 0.1  # `sum` gives 0.09999999999999999 before Python 3.12


def test_every_image_has_a_script(images):
    assert set(images) == {*FIGURES, "alignment-compared", "alignment-public"} == {p.stem for p in (DOCS / "img").glob("*.png")}
