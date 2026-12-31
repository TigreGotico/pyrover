"""Tables of the classes that the result files of the public data measure: docs/data/public.json (Italian speech),
crowd-lm.json (CrowdSpeech), tags.json (UD English-EWT), speakers.json (AMI), simulations.json (simulated data),
crowd-labels.json (NetEaseCrowd) and nbest.json (HyPoradise). For the last five files, also the sentences of the pages
that hold a number, and the Holm decisions of all main comparisons.

Run: python bench/report_classes.py            prints each table and its page
"""
from __future__ import annotations

import argparse
import json

from main_comparisons import collect
from report_public import DOCS, NAMES, delta, load, table
from significance import EXACT, FLIPS, LEVEL, MAIN, holm
from simulations import MAIN as SIMULATED_MAIN
from tags import PUBLISHED as TAG_SCORES

LM = ("LMROVER", "LMNetworkROVER", "LMSearchROVER")
FOUR = ("LabelROVER", "TotPrecisionROVER", "TagPrecisionROVER", "PrecisionRecallROVER")
OUTPUTS = ("VB", "SC", "RPN")
PLANNED = "This is a main comparison of the planned runs."
NO_DIFFERENCE = "No difference is shown. This is not proof of equality."


def crowd_lm() -> dict:
    return json.loads((DOCS / "data" / "crowd-lm.json").read_text(encoding="utf-8"))


def interval(d: dict) -> str:
    return f"{d['delta']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"


def setting(x: dict) -> str:
    return ", ".join(f"`{k}` {v}" for k, v in x.get("setting", {}).items()) or "default"


def kind(name: str) -> str:
    if name in LM:
        return "main"
    return "comparator" if name == "ROVER" else "exploratory"


def crowd_table(crowd: dict, names) -> str:
    rows = []
    for name in names:
        x = crowd["classes"][name]
        rows.append([f"`{name}`", kind(name), setting(x), *(f"{v:.2f}" for v in x["test_wer_by_split"].values()),
                     f"{x['test_wer']:.2f} [{x['test_low']:.2f}, {x['test_high']:.2f}]",
                     "-" if name == "ROVER" else interval(x["against_rover"])])
    return table(["Class", "Kind", "Setting", "test-clean", "test-other", "Both, 95 % interval",
                  "Difference to `ROVER()`, 95 % interval"], rows)


def against_rover_table(sets: dict, name: str) -> str:
    """One class on the six sets: `MBRDecoding` and `CharVote`."""
    rows = []
    for s, title in NAMES.items():
        x, rover = sets[s]["classes"][name], sets[s]["classes"]["ROVER"]
        rows.append([title, str(x["k"]), f"{x['test_wer']:.2f}", str(rover["k"]), f"{rover['test_wer']:.2f}",
                     delta(x["against_rover"])])
    return table(["Set", "Sources", "WER", "Sources of `ROVER()`", "`ROVER()` WER", "Difference to `ROVER()`, 95 % interval"], rows)


def word_vote_table(sets: dict) -> str:
    rows = []
    for s, title in NAMES.items():
        c = sets[s]["classes"]
        x, majority = c["WeightedWordVote"], c["MajoritySelect"]
        rows.append([title, str(x["k"]), f"{x['test_wer']:.2f}", delta(x["against_rover"]),
                     f"{x['test_wer'] - majority['test_wer']:+.2f}"])
    return table(["Set", "Sources", "WER", "Difference to `ROVER()`, 95 % interval", "Difference to `MajoritySelect`"], rows)


def char_vote_table(sets: dict) -> str:
    rows = []
    for s, title in NAMES.items():
        x = sets[s]["classes"]["WeightedCharVote"]
        rows.append([title, str(x["k"]), f"{x['test_wer']:.2f}", delta(x), delta(x["against_rover"])])
    return table(["Set", "Sources", "WER", "Difference to the best single system, 95 % interval",
                  "Difference to `ROVER()`, 95 % interval"], rows)


def tables(sets: dict, crowd: dict) -> dict[str, list[str]]:
    """{page: its tables}."""
    return {
        "domains/crowd": [crowd_table(crowd, crowd["classes"])],
        "algorithms/MBRDecoding": [against_rover_table(sets, "MBRDecoding"), crowd_table(crowd, ["ROVER", "MBRDecoding"])],
        "algorithms/CharVote": [against_rover_table(sets, "CharVote"), crowd_table(crowd, ["ROVER", "CharVote"])],
        "algorithms/WeightedWordVote": [word_vote_table(sets)],
        "algorithms/WeightedCharVote": [char_vote_table(sets)],
        **{f"algorithms/{name}": [crowd_table(crowd, ["ROVER", name])] for name in LM},
    }


def result(name: str) -> dict:
    return json.loads((DOCS / "data" / f"{name}.json").read_text(encoding="utf-8"))


def error_cell(x: dict) -> str:
    return f"{x['error']:.2f} [{x['low']:.2f}, {x['high']:.2f}]"


def difference_cell(d: dict) -> str:
    return f"{d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"


def reading(d: dict) -> str:
    """The plain meaning of the interval of a difference."""
    return NO_DIFFERENCE if d["low"] <= 0 <= d["high"] else "The interval does not hold 0."


def decisions() -> dict[str, dict]:
    """{class: its main record with the Holm p value and the decision}, over the result files."""
    found = collect(DOCS / "data")
    adjusted = holm({n: r["p"] for n, r in found.items()}, len(MAIN))
    out = {}
    for name in (n for n in MAIN if n in found):
        r, (p, rejected) = found[name], adjusted[name]
        out[name] = r | {"holm": p, "decision": ("lower error" if r["delta"] < 0 else "higher error") if rejected
                         else "no difference shown"}
    return out


def verdict(name: str) -> str:
    r = decisions()[name]
    after = f"After the Holm correction over the {len(MAIN)} main comparisons (Holm p = {r['holm']:.6f}),"
    if r["decision"] != "no difference shown":
        return f"{after} the error of `{name}` is {r['decision'].split()[0]}."
    decides = ""
    if not r["low"] <= 0 <= r["high"]:
        decides = "The interval does not hold 0, but the sign-flip test with the Holm correction"
        if r["p"] < LEVEL:
            decides += f" for {len(MAIN)} comparisons decides, and p = {r['p']:.3f} before the correction does not pass. "
        else:
            decides += " decides. "
    return f"{decides}{after} no difference is shown. This is not proof of equality."


def against_text(against: str) -> str:
    return {"best source": "the best source", "the first hypothesis": against}.get(against, f"`{against}`")


def main_sentence(name: str, data: str = "") -> str:
    r = decisions()[name]
    text = more_or_fewer(name, against_text(r["against"]), r)
    return f"{data}{text}, p = {r['p']:.6f}. {verdict(name)}"


def more_or_fewer(name: str, other: str, d: dict) -> str:
    if d["delta"] == 0:
        return f"`{name}` had the same error as {other}: {difference_cell(d)}"
    side = "more" if d["delta"] > 0 else "fewer"
    low, high = f"{d['low']:+.3f}", f"{d['high']:+.3f}"
    return f"`{name}` had {abs(d['delta']):.3f} points {side} errors than {other} [{low}, {high}]"


def sentence(name: str, x: dict, base: str, main: dict) -> str:
    if name in main:
        return f"{main_sentence(name)} {PLANNED}"
    d = x["against_base"]
    return f"{more_or_fewer(name, f'`{base}`', d)}. {reading(d)} This comparison is exploratory."


def tag_table(tags: dict, names) -> str:
    rows = []
    for name in names:
        x = tags["classes"][name]
        if name == tags["single"]:
            label, kind = name.capitalize(), "one source"
        else:
            label = f"`{name}`"
            kind = "comparator" if name == tags["base"] else "main" if name in tags["main_comparisons"] else "exploratory"
        base = "-" if name == tags["base"] else difference_cell(x["against_base"])
        single = "-" if name == tags["single"] else difference_cell(x["against_single"])
        rows.append([label, kind, error_cell(x), base, single])
    return table(["Class", "Kind", "Tag error rate, 95 % interval", "Difference to `WPDVROVER`, 95 % interval",
                  "Difference to the best tagger, 95 % interval"], rows)


def speaker_table(speakers: dict, names) -> str:
    rows = []
    for name in names:
        x = speakers["classes"][name]
        is_class = "DOVER" in name
        kind = ("comparator" if name == speakers["base"] else "main" if name in speakers["main_comparisons"]
                else "exploratory" if is_class else "one source")
        base = "-" if name == speakers["base"] else difference_cell(x["against_base"])
        single = "-" if name == speakers["single"] else difference_cell(x["against_single"])
        rows.append([f"`{name}`" if is_class else name, kind, error_cell(x), base, single])
    return table(["System", "Kind", "Error rate, 95 % interval", "Difference to `DOVER`, 95 % interval",
                  "Difference to VB, 95 % interval"], rows)


def no_reason(name: str, base: str, data: str, record: dict) -> str:
    if record["delta"] < 0:
        raise SystemExit(f"{name} has fewer errors than {base}: change the advice")
    return f"On these {data}, the run gives no reason to take this class in place of [{base}]({base}.md)."


def tag_texts(tags: dict) -> dict[str, list[str]]:
    classes, main, base, single = tags["classes"], tags["main_comparisons"], tags["base"], tags["single"]
    data = (f"The data are the part-of-speech tags of five taggers of the CoNLL 2018 shared task ({', '.join(tags['systems'])}) "
            f"for UD English-EWT 2.2 (CC BY-SA 4.0). The test part has {tags['tokens']['test']:,} tokens in {tags['groups']} "
            "documents, and a document is a group. The rate is the tag error rate in percent, and differences are in points.")
    best = (f"`{base}` is the comparator of the three main comparisons. "
            f"{more_or_fewer(base, 'the best tagger', classes[base]['against_single'])}. This comparison is exploratory.")
    named = f"The best tagger is {tags['systems'][0]}, the one with the lowest error on the first half."
    data = f"{data} {named}"
    pages = {}
    for name in classes:
        if name not in (single, base):
            pages[f"algorithms/{name}"] = [data, tag_table(tags, [single, base, name]), sentence(name, classes[name], base, main)]
    sizes = tags["sentences"]
    counts = (f"The reference has {sizes['in']:,} sentences. {sizes['left_out']} are left out, {sizes['dev']} are in the first "
              f"half and {sizes['test']:,} are in the second half, the test part. The first half has {tags['tokens']['dev']:,} tokens. "
              f"{tags['systems_with_baseline_tokens']} systems of the archive have the tokens of the baseline, with the token score "
              f"{TAG_SCORES[0]} of the results page.")
    method = (f"The intervals are a paired bootstrap over documents (B = {tags['B']:,}, 95 %). The p value of a main comparison "
              "is from a two-sided sign-flip test with 100,000 random flips.")
    labels = [n for n in classes if n != single]
    if any(classes[n]["against_single"]["high"] >= 0 for n in labels):
        raise SystemExit("a label class no longer has fewer errors than the best tagger")
    fewer = (f"Each of the {len(labels)} label classes had fewer errors than the best tagger, with every 95 % interval below 0. "
             "These comparisons are exploratory.")
    pages["algorithms/WPDVROVER"] = [data, counts, method, tag_table(tags, classes), best, fewer,
                                     *(sentence(n, classes[n], base, main) for n in main)]
    for name in main:
        pages[f"algorithms/{name}"].append(no_reason(name, base, "tags", main[name]))
    rates = {n: classes[n]["error"] for n in FOUR}
    low, high = min(rates, key=rates.get), max(rates, key=rates.get)
    choice = (f"On real tags, `{low}` had the lowest tag error rate of the four, {rates[low]:.2f} %, and `{high}` the highest, "
              f"{rates[high]:.2f} %. No interval between the four classes exists. The best tagger alone had {classes[single]['error']:.2f} %.")
    seeds = result("labels")["weights"]
    if any(s["against"]["PrecisionRecallROVER"]["high"] >= 0 for s in seeds):
        raise SystemExit("PrecisionRecallROVER no longer has an interval below 0 in every seed")
    if any(classes[n]["against_base"]["delta"] < 0 for n in FOUR):
        raise SystemExit("a class of the four has fewer errors than the comparator: change the advice")
    advice = ("- Start with `LabelROVER`. It needs no qualities and no references. Give the sources best first, because a tie "
              "goes to the first source. None of the four classes had fewer errors than `WPDVROVER` on real tags.\n"
              "- For sources whose quality differs by tag, use `PrecisionRecallROVER`. In the [simulation](#simulation) of that "
              f"case, it had fewer errors than `LabelROVER`, with a 95 % interval below 0 in all {len(seeds)} seeds.\n"
              "- The run on real tags has no interval for the differences between the four classes.")
    pages["algorithms/LabelROVER"] = [advice, data, choice, tag_table(tags, [single, *FOUR, base]),
                                     sentence("LabelROVER", classes["LabelROVER"], base, main)]
    return pages


def speaker_texts(speakers: dict) -> dict[str, list[str]]:
    rows, main = speakers["classes"], speakers["main_comparisons"]
    base, published = speakers["base"], speakers["published"]
    data = (f"The data are three diarization outputs (VB, SC, RPN) for the {speakers['groups']} meetings of the AMI test set, "
            "with the reference and the outputs from dover-lap (MIT, 2.6 MB; AMI corpus, CC BY 4.0). A meeting is a group. The error rate is the "
            f"diarization error in percent against the full reference ({speakers['reference_ms'] / 3_600_000:.1f} hours of "
            "speaker time), with no collar. Differences are in points. VB is the output with the lowest error in the README "
            "of dover-lap, so its choice has seen the test set.")
    check = ("The errors of the three outputs are those of the README of dover-lap: "
             + ", ".join(f"{n} {rows[n]['error']:.2f} % (published {published[n]:.2f} %)" for n in OUTPUTS)
             + f". `DOVERLap` has {rows['DOVERLap']['error']:.2f} %, and the published value for dover-lap is "
             f"{published['DOVERLap']:.2f} % with the greedy mapping.")
    reduced = ("With one label in each overlap, the error rates are "
               + ", ".join(f"{n} {rows[n + ' one label']['error']:.2f} % ({rows[n]['error']:.2f} % as it is)" for n in OUTPUTS)
               + f". For VB the difference is {difference_cell(rows['VB one label']['against_single'])}. For the two other outputs, no "
               "interval of this difference exists.")
    if any(rows[n + " one label"]["against_base"]["low"] <= 0 for n in OUTPUTS):
        raise SystemExit("DOVER no longer has fewer errors than each reduced output")
    fair = [f"{n} had {rows[n + ' one label']['against_base']['delta']:.3f} points more errors than `{base}` "
            f"[{rows[n + ' one label']['against_base']['low']:+.3f}, {rows[n + ' one label']['against_base']['high']:+.3f}]"
            for n in OUTPUTS]
    fair = (f"`{base}` had fewer errors than each of the three reduced outputs. With one label in each overlap, {fair[0]}, "
            f"{fair[1]} and {fair[2]}. These comparisons are exploratory.")
    given = "The class gets the outputs with one label in each overlap, and VB is scored as it is."
    against_vb = f"{more_or_fewer(base, 'VB', rows[base]['against_single'])}. This comparison is exploratory."
    lap = (f"{more_or_fewer('DOVERLap', f'`{base}`', rows['DOVERLap']['against_base'])}. Against VB the difference is "
           f"{difference_cell(rows['DOVERLap']['against_single'])}. These comparisons are exploratory.")
    method = (f"The intervals are a paired bootstrap over meetings (B = {speakers['B']:,}, 95 %). The p value of a main "
              f"comparison is from a two-sided sign-flip test, exact for {speakers['groups']} meetings.")
    pages = {f"algorithms/{n}": [data, speaker_table(speakers, ["VB", base, n]), sentence(n, rows[n], base, main)] for n in main}
    pages["algorithms/MultiAnchorDOVER"].append(given)
    for name in main:
        pages[f"algorithms/{name}"].append(no_reason(name, base, "outputs", main[name]))
    pages["algorithms/DOVER"] = [data, check, method, speaker_table(speakers, rows), reduced, fair, against_vb, lap,
                                 *(sentence(n, rows[n], base, main) for n in main)]
    pages["algorithms/DOVERLap"] = [data, speaker_table(speakers, ["VB", base, "DOVERLap"]), reduced, lap]
    return pages


def measured(tags: dict, speakers: dict) -> dict[str, list[str]]:
    """{page: its tables and sentences} of tags.json and speakers.json."""
    pages = tag_texts(tags) | speaker_texts(speakers)
    pages["benchmark"] = [pages["algorithms/WPDVROVER"][0], pages["algorithms/DOVER"][0]]
    return pages


# ---- the simulations, the crowd labels, the N-best lists and the 18 decisions -----------------------------

SIM = ("On simulated data, 20 seeds. A result shows the order of the classes when the errors have a known form, and not "
       "the size of a gain on real data.")
TABLE_NAMES = {
    "words/independent": "single words, independent errors", "words/shared": "single words, shared confusion",
    "lines/independent": "lines, independent errors", "lines/shared": "lines, shared confusion",
    "confidence/equal": "equal error rates", "confidence/one good": "one good source",
    "confidence/two noise": "two noise sources", "intervals": "intervals", "speakers": "other label names",
    "tags": "tags",
    **{f"posterior/{s}/{share}": f"{t}, share {share}" for s, t in (
        ("equal", "equal error rates"), ("one good", "one good source"), ("two noise", "two noise sources"))
       for share in ("0.5", "0.0", "1.0")},
}
CHARACTERS = ("words/independent", "words/shared", "lines/independent", "lines/shared")
CONFIDENCE = ("confidence/equal", "confidence/one good", "confidence/two noise")
POSTERIOR = tuple(n for n in TABLE_NAMES if n.startswith("posterior/"))
UNIT = {"words": "character error rate", "lines": "character error rate", "confidence": "word error rate",
        "posterior": "word error rate", "intervals": "interval error", "speakers": "diarization error",
        "tags": "tag error rate"}
ALIGNS = ("The engines delete and insert characters, and `CharVote` and `WeightedCharVote` have no alignment. The data "
          "favours the classes that align, such as `CharROVER`.")
CONFIDENT = ("The generator draws the confidences from the truth (a right word 0.3 to 1, a wrong word 0 to 0.7), so the "
             "data favours the classes that read confidences over `ROVER`.")
POSTERIORS = ("The form of the posteriors is a choice of this study, and the size of the difference depends on it. The "
              "best word of each bin is the word of the source. The share is the part of the bins with a wrong word in which "
              "the other word is the right one.")
INTERVALS = ("In the rows \"intervals\", the five sources have one quality and independent errors, so a vote against the best source is favoured by "
             "construction. The labels of all sources are in one space, which is the case of `IntervalVote`.")
MAPPED = ("In the rows \"other label names\", each source has its own label names, which is the case of the classes that "
          "map them. The five sources have one quality and independent errors, so a vote against the best source is favoured by construction.")
TAGGED = ("Two of the three taggers confuse one tag in a fixed way. The data favours the classes that learn what the "
          "taggers write over `PrecisionRecallROVER`.")
ON_CHARACTERS = "In this section, `ROVER` has a character tokenizer, so it votes on characters as `CharROVER` does."
TIES = ("The engines are in the order of their nominal error rates, the best one first. `CharVote` gives a tie to the first "
        "source, so it gives ties to the best engine without a development choice.")
WHOLE_TEXTS = ("The items are single words, and the engines draw their errors for each character. The data favours the votes "
               "on characters over the votes on whole texts, because a character vote can build the right word when no engine "
               "wrote it. The engines are in the order of their nominal error rates, the best one first.")
FIRST_ON_A_TIE = "`MajoritySelect` gives a tie to the first source, so it gives ties to the best engine."
CHOSEN_ALPHA = ("The row `SCTKROVER` is the method `avgconf`. Its default `alpha` of 1 reads no confidence, so this result "
                "needs a chosen `alpha`.")
# page -> (rows of its tables, tables, fairness sentences)
SIMULATED = {
    "CharVote": (("CharVote", "CharROVER"), CHARACTERS, (ALIGNS, ON_CHARACTERS)),
    "WeightedCharVote": (("WeightedCharVote", "CharVote"), CHARACTERS, (ALIGNS, ON_CHARACTERS, TIES)),
    "CharROVER": (("CharROVER", "ROVER"), CHARACTERS, (ALIGNS, ON_CHARACTERS)),
    "ISRIVote": (("ISRIVote", "ROVER"), CHARACTERS, (ALIGNS, ON_CHARACTERS)),
    "WeightedWordVote": (("WeightedWordVote", "ROVER"), CHARACTERS[:2], (WHOLE_TEXTS, ON_CHARACTERS)),
    "MajoritySelect": (("MajoritySelect", "ROVER"), CHARACTERS[:2], (WHOLE_TEXTS, ON_CHARACTERS, FIRST_ON_A_TIE)),
    "SCTKROVER": (("SCTKROVER", "SCTKROVER meth1", "SCTKROVER maxconf", "SCTKROVER maxconfa", "AvgConfidenceROVER", "ROVER"),
                  CONFIDENCE, (CONFIDENT, CHOSEN_ALPHA)),
    "AvgConfidenceROVER": (("AvgConfidenceROVER", "ROVER"), CONFIDENCE, (CONFIDENT,)),
    "MaxConfidenceROVER": (("MaxConfidenceROVER", "ROVER"), CONFIDENCE, (CONFIDENT,)),
    "ConfidenceSelect": (("ConfidenceSelect", "ROVER"), CONFIDENCE, (
        CONFIDENT, "In the table of equal error rates the sources are equal, so `ConfidenceSelect` against the best source "
        "is favoured by construction.")),
    "MaxPosteriorCombination": (("MaxPosteriorCombination", "ConfusionNetworkCombination"), POSTERIOR, (POSTERIORS,)),
    "ConfusionNetworkCombination": (("ConfusionNetworkCombination", "MaxPosteriorCombination"), POSTERIOR, (POSTERIORS,)),
    "IntervalVote": (("IntervalVote", "DOVER"), ("intervals",), (INTERVALS,)),
    "DOVER": (("DOVER", "IntervalVote", "MultiAnchorDOVER", "GlobalMappingDOVER"), ("intervals", "speakers"), (INTERVALS, MAPPED)),
    "MultiAnchorDOVER": (("MultiAnchorDOVER", "DOVER"), ("speakers",), (MAPPED,)),
    "GlobalMappingDOVER": (("GlobalMappingDOVER", "DOVER"), ("speakers",), (MAPPED,)),
    "PrecisionRecallROVER": (("PrecisionRecallROVER", "WPDVROVER"), ("tags",), (TAGGED,)),
    "TagPairROVER": (("TagPairROVER", "WPDVROVER"), ("tags",), (TAGGED,)),
    "WPDVROVER": (("WPDVROVER", "PrecisionRecallROVER", "TagPairROVER", "MemoryBasedROVER"), ("tags",), (TAGGED,)),
    "MemoryBasedROVER": (("MemoryBasedROVER", "WPDVROVER"), ("tags",), (TAGGED,)),
}
BEST = "best source"


def simulated_table(sim: dict, names, tables_of) -> str:
    rows = []
    for t in tables_of:
        data = sim["tables"][t]
        for n in [*names, BEST]:
            if n not in data["classes"]:
                continue
            x = data["classes"][n]
            label = "best source" if n == BEST else " ".join([f"`{n.split()[0]}`", *n.split()[1:]])
            rows.append([TABLE_NAMES[t], label, UNIT[t.split("/")[0]], error_cell(x),
                         "-" if n == data["base"] else f"{difference_cell(x['against_base'])} to `{data['base']}`",
                         "-" if n == BEST else difference_cell(x["against_single"])])
    return table(["Data", "System", "Rate", "Percent, 95 % interval", "Difference in points to the comparator, 95 % interval",
                  "Difference to the best source, 95 % interval"], rows)


def edge_table(sim: dict, names) -> str:
    rows = [[TABLE_NAMES[t], " ".join([f"`{n.split()[0]}`", *n.split()[1:]]), str(e["alpha"]), str(e["null_conf"])]
            for t in CONFIDENCE for n, e in sim["tables"][t]["seeds_at_grid_edge"].items() if n in names]
    return table(["Data", "Class", "Seeds with `alpha` at an edge", "Seeds with `null_conf` at an edge"], rows)


def grid_sentence(sim: dict) -> str:
    alphas, nulls = (" and ".join([", ".join(f"{v:g}" for v in g[:-1]), f"{g[-1]:g}"]) for g in
                     (sim["grid"]["alpha"], sim["grid"]["null_conf"]))
    return (f"The grid of `alpha` is {alphas}, and that of `null_conf` is {nulls}. The development seed of each of the "
            f"{len(sim['test_seeds'])} seeds chooses both. Where most seeds are at an edge, a wider grid can give another setting.")


def kinds(sim: dict, names, tables_of) -> str:
    """Which rows of a section are main comparisons of the plan."""
    main = [f"`{n}` against {'the best source' if against == BEST else f'`{against}`'} in the rows \"{TABLE_NAMES[t]}\""
            for n in names for t, against in [SIMULATED_MAIN.get(n, (None, None))] if t in tables_of]
    if not main:
        return "All rows of this section are exploratory."
    noun = "comparison of this section is" if len(main) == 1 else "comparisons of this section are"
    return f"The main {noun} {', and '.join(main)}. All other rows and comparisons are exploratory."


def simulated_texts(sim: dict) -> dict[str, list[str]]:
    main = sim["main_comparisons"]
    pages = {}
    for page, (names, tables_of, fair) in SIMULATED.items():
        texts = [SIM, kinds(sim, names, tables_of), *fair, simulated_table(sim, names, tables_of)]
        if page in main:
            texts.append(f"{main_sentence(page, 'On simulated data, ')} {PLANNED}")
        if tables_of == CONFIDENCE and page != "ConfidenceSelect":
            texts += [grid_sentence(sim), edge_table(sim, names)]
        pages[f"algorithms/{page}"] = texts
    x = sim["tables"]["confidence/one good"]["classes"]["ConfidenceSelect"]["against_single"]
    pages["algorithms/ConfidenceSelect"].append(
        "With one good source, on simulated data, " + more_or_fewer("ConfidenceSelect", "the best source", x)
        + ". This comparison is exploratory.")
    return pages


def crowd_label_table(crowd: dict, names) -> str:
    rows = []
    for n in names:
        x = crowd["classes"][n]
        label = n if n == "mean worker" else f"`{n}`"
        kind = ("one source" if n == crowd["single"] else "comparator" if n == crowd["base"]
                else "main" if n in crowd["main_comparisons"] else "exploratory")
        rows.append([label, kind, error_cell(x), "-" if n == crowd["base"] else difference_cell(x["against_base"]),
                     "-" if n == crowd["single"] else difference_cell(x["against_single"])])
    return table(["System", "Kind", "Wrong answers, percent, 95 % interval", f"Difference to `{crowd['base']}`, 95 % interval",
                  "Difference to the mean worker, 95 % interval"], rows)


# From a check of the data of this run, outside the stored file.
WHY = ("The model has one class prior for all items. This part of the data has task sets in which one answer is true for "
       "nearly all tasks. Most answers there come from a few workers who almost always give that answer. The model "
       "finds that such a worker carries no information and gives the worker no weight. The majority vote counts these "
       "answers, which are mostly right there.")
PUBLISHED_CROWD = ("The README of the data set gives the accuracy 0.952 for Dawid-Skene and 0.927 for the majority vote on "
                   "the data set. This run has part 1 only, so it does not contradict these figures and does not "
                   "reproduce them.")
COMPARATOR = ("The class differs by design from the one-coin model of crowd-kit: it has a uniform class prior and, with "
              "`by=\"source\"`, it pulls each accuracy toward the pooled accuracy. With the default `by=\"index\"`, each "
              "accuracy is the plain share.")


def crowd_data(link: str) -> str:
    return ("The data is part 1 of NetEaseCrowd, with three choices for each task, and `bench/crowd_labels.py` makes these "
            f"numbers. The method is in [Run on crowd labels]({link}#run-on-crowd-labels).")


def crowd_label_texts(crowd: dict) -> dict[str, list[str]]:
    base = crowd["base"]
    data = (f"The file holds {crowd['answers']:,} answers to {crowd['tasks']:,} tasks in {crowd['groups']} task sets. "
            "A task set is a group.")
    limit = crowd["em"]["DawidSkeneROVER"]["iterations"]
    stopped = f"The Dawid-Skene fit stopped at its limit of {limit} rounds without convergence, and no run with more rounds is stored."
    others = {n: (crowd["classes"][n]["against_base"]) for n in ("OneCoinROVER(labels=10)", "ROVER", "AgreementROVER")}
    pages = {"algorithms/DawidSkeneROVER": [
        data, crowd_label_table(crowd, crowd["classes"]), f"{main_sentence('DawidSkeneROVER')} {stopped} {PLANNED}",
        WHY, PUBLISHED_CROWD]}
    one = "OneCoinROVER(labels=10)"
    pages["algorithms/OneCoinROVER"] = [
        crowd_data("DawidSkeneROVER.md"), data, crowd_label_table(crowd, [base, one, "DawidSkeneROVER", "mean worker"]),
        f"The default, `labels=10`, is an exploratory row: {more_or_fewer(one, f'`{base}`', others[one])}. {reading(others[one])}",
        COMPARATOR]
    for name in ("AgreementROVER",):
        pages[f"algorithms/{name}"] = [
            crowd_data("DawidSkeneROVER.md"), data, crowd_label_table(crowd, [base, name, "mean worker"]),
            f"{more_or_fewer(name, f'`{base}`', others[name])}. {reading(others[name])} This comparison is exploratory."]
    pages["domains/crowd"] = [crowd_data("../algorithms/DawidSkeneROVER.md"), data, crowd_label_table(crowd, crowd["classes"]),
                              f"{main_sentence('DawidSkeneROVER')} {stopped}", WHY]
    return pages


def nbest_table(nbest: dict, names) -> str:
    rows = []
    for n in names:
        x = nbest["classes"][n]
        cls = " " not in n
        kind = ("comparator" if n == nbest["base"] else "main" if n in nbest["main_comparisons"]
                else "exploratory" if cls else "bound, needs the reference")
        rows.append([f"`{n}`" if cls else n, kind, error_cell(x),
                     "-" if n == nbest["base"] else difference_cell(x["against_base"])])
    return table(["System", "Kind", "Word error rate, 95 % interval", "Difference to the first hypothesis, 95 % interval"], rows)


def nbest_texts(nbest: dict) -> dict[str, list[str]]:
    classes = nbest["classes"]
    same = ("NBestROVER", "MBRDecoding", "MBRSelect")
    if any(classes[n] != classes[same[0]] for n in same):
        raise SystemExit("the three classes no longer have the same numbers: change the text")
    equal = ("`NBestROVER`, `MBRDecoding` and `MBRSelect` have the same word error rate, interval and difference. The file "
             "holds no outputs, so it does not show that they give the same output on each list.")
    factor = (f"The factor of the score is {nbest['lambda']:g}, the largest value of the grid. A wider grid can give "
              "another factor.")
    base, best = nbest["base"], "best hypothesis of the list"
    pages = {"algorithms/NBestROVER": [nbest_table(nbest, classes), main_sentence("NBestROVER") + " " + PLANNED,
                                       equal, factor]}
    lists = ("The data is the WSJ test file of HyPoradise, with 5 hypotheses of one recogniser for each item, and "
             "`bench/nbest_lists.py` makes these numbers. The method is in "
             "[Run on N-best lists](NBestROVER.md#run-on-n-best-lists).")
    for name in same[1:]:
        d = classes[name]["against_base"]
        pages[f"algorithms/{name}"] = [
            lists, nbest_table(nbest, [base, name, best]),
            f"{more_or_fewer(name, 'the first hypothesis', d)}. {reading(d)} This comparison is exploratory.", equal, factor]
    return pages


DATA = {"public": "Common Voice 17", "crowd-lm": "CrowdSpeech", "simulations": "simulated data",
        "crowd-labels": "NetEaseCrowd labels", "nbest": "HyPoradise WSJ lists", "tags": "UD English-EWT tags",
        "speakers": "AMI meetings"}
CAVEATS = {
    "CharVote": "the form of the errors favours `CharROVER`",
    "WeightedCharVote": "the form of the errors favours a class that aligns, which neither of the two does",
    "IntervalVote": "the construction favours the vote",
    "SCTKROVER": "the confidences come from the truth, and the chosen `alpha` is at an edge of its grid for most seeds",
    "ConfidenceSelect": "the construction favours the class",
    "MaxPosteriorCombination": "the form of the posteriors is a choice of this study",
    "DawidSkeneROVER": "the data has task sets with one dominant answer, and the model has one class prior for all items",
    "NBestROVER": "the lists are from one recogniser",
}


def conclusion(name: str) -> str:
    r = decisions()[name]
    data = DATA[r["file"].removesuffix(".json")]
    against = against_text(r["against"])
    said = {"lower error": f"`{name}` has a lower error than {against}", "higher error": f"`{name}` has a higher error than {against}",
            "no difference shown": f"no difference between `{name}` and {against} is shown"}[r["decision"]]
    caveat = f"; {CAVEATS[name]}" if name in CAVEATS else ""
    if r["file"] == "simulations.json":
        caveat += ", and the size of the difference says nothing about real data"
    return f"- On {data}, {said}{caveat}."


def test_sentence() -> str:
    """The test behind p, and the p values that are the smallest that it can give."""
    records = decisions().values()
    exact = [r for r in records if r["groups"] <= EXACT and r["p"] == 2 / 2 ** r["groups"]]
    flipped = [r for r in records if r["groups"] > EXACT and r["p"] == 1 / (FLIPS + 1)]
    sizes = {r["groups"] for r in exact}
    if len(sizes) != 1:
        raise SystemExit(f"the exact tests at their limit no longer have one number of groups: change the text")
    return (f"The p value is from a two-sided sign-flip test on the differences of the groups. It is exact for {EXACT} groups "
            f"or fewer, and else it has {FLIPS:,} random flips. Of the p values, {len(exact) + len(flipped)} are the smallest "
            f"that the test can give: {len(exact)} are 2 / 2^{sizes.pop()} (the exact test), and {len(flipped)} are "
            f"1 / {FLIPS + 1:,} (random flips). A p value at this limit does not measure the size of the difference, so these "
            "two values do not rank the evidence.")


def holm_table() -> str:
    rows = [[f"`{n}`", against_text(r["against"]), DATA[r["file"].removesuffix(".json")], difference_cell(r),
             f"{r['p']:.6f}", f"{r['holm']:.6f}", r["decision"]] for n, r in decisions().items()]
    return table(["Class", "Against", "Data", "Difference in points, 95 % interval", "p", "Holm p", "Decision"], rows)


def planned() -> dict[tuple[str, str], list[str]]:
    """{(page, section): texts} of the simulations, the crowd labels, the N-best lists and the Holm decisions."""
    out = {(page, "Run on simulated data"): t for page, t in simulated_texts(result("simulations")).items()}
    out |= {(page, "Run on crowd labels"): t for page, t in crowd_label_texts(result("crowd-labels")).items()}
    out |= {(page, "Run on N-best lists"): t for page, t in nbest_texts(result("nbest")).items()}
    out[("benchmark", "Planned comparisons")] = [test_sentence(), holm_table(), "\n".join(conclusion(n) for n in MAIN)]
    for name in ("LMROVER", "LMNetworkROVER", "LMSearchROVER", "MBRDecoding", "WeightedWordVote"):
        out[(f"algorithms/{name}", "Measurement")] = [verdict(name)]
    out[("domains/ocr", "Rank weights")] = [f"{main_sentence(n, 'On simulated data, ')}" for n in ("CharVote", "WeightedCharVote")] + [
        f"{ALIGNS} {TIES} The method is in [Run on simulated data](../algorithms/CharVote.md#run-on-simulated-data)."]
    lm = [f"`{n}` has {decisions()[n]['decision']}" for n in LM]
    out[("domains/crowd", "Language model and other classes")] = [
        f"The three rows marked \"main\" are main comparisons of the planned runs. After the Holm correction, {lm[0]}, "
        f"{lm[1]} and {lm[2]}. All other rows are exploratory."]
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    pages = tables(load(), crowd_lm())
    for page, texts in [*pages.items(), *measured(result("tags"), result("speakers")).items()]:
        print(f"## {page}\n\n" + "\n\n".join(texts) + "\n")
    for (page, section), texts in planned().items():
        print(f"## {page} / {section}\n\n" + "\n\n".join(texts) + "\n")
