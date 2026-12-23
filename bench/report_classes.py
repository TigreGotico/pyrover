"""Tables of the classes that the result files of the public data measure: docs/data/public.json (Italian speech),
crowd-lm.json (CrowdSpeech), tags.json (UD English-EWT) and speakers.json (AMI). For the last two files, also the
sentences of the pages that hold a number.

Run: python bench/report_classes.py            prints each table and its page
"""
from __future__ import annotations

import json

from main_comparisons import collect
from report_public import DOCS, NAMES, delta, load, table
from significance import MAIN, holm
from tags import PUBLISHED as TAG_SCORES

LM = ("LMROVER", "LMNetworkROVER", "LMSearchROVER")
FOUR = ("LabelROVER", "TotPrecisionROVER", "TagPrecisionROVER", "PrecisionRecallROVER")
OUTPUTS = ("VB", "SC", "RPN")
WAITS = "This is a main comparison of the planned runs. The decision waits for the other runs."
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


def rejected(name: str) -> bool:
    """Whether the sign-flip test with the Holm correction over the main comparisons shows a difference."""
    found = collect(DOCS / "data")
    return holm({n: r["p"] for n, r in found.items()}, len(MAIN))[name][1]


def reading(d: dict) -> str:
    """The plain meaning of the interval of a difference."""
    return NO_DIFFERENCE if d["low"] <= 0 <= d["high"] else "The interval does not hold 0."


def main_reading(name: str, record: dict) -> str:
    """The p value and the meaning of a main comparison. The test decides, not the interval."""
    p = f"{record['p']:.3f}"
    if rejected(name):
        raise SystemExit(f"{name}: the test shows a difference, so the pages need the decision")
    if record["low"] <= 0 <= record["high"]:
        return f", p = {p}. {NO_DIFFERENCE}"
    return f". The interval does not hold 0, but the sign-flip test decides, and its p value is {p}. No difference is shown."


def more_or_fewer(name: str, other: str, d: dict) -> str:
    if d["delta"] == 0:
        return f"`{name}` had the same error as {other}: {difference_cell(d)}"
    side = "more" if d["delta"] > 0 else "fewer"
    low, high = f"{d['low']:+.3f}", f"{d['high']:+.3f}"
    return f"`{name}` had {abs(d['delta']):.3f} points {side} errors than {other} [{low}, {high}]"


def sentence(name: str, x: dict, base: str, main: dict) -> str:
    if name in main:
        m = main[name]
        return f"{more_or_fewer(name, f'`{base}`', m)}{main_reading(name, m)} {WAITS}"
    d = x["against_base"]
    return f"{more_or_fewer(name, f'`{base}`', d)}. {reading(d)} This comparison is exploratory."


def main_table(records: dict) -> str:
    rows = [[f"`{n}`", f"`{m['against']}`", difference_cell(m), f"{m['p']:.3f}"] for n, m in records.items()]
    return table(["Class", "Against", "Difference in points, 95 % interval", "p"], rows)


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
              f"{rates[high]:.2f} %. The best tagger alone had {classes[single]['error']:.2f} %.")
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
    reduced = ("With one label in each overlap, each output has a higher error rate: "
               + ", ".join(f"{n} {rows[n + ' one label']['error']:.2f} % against {rows[n]['error']:.2f} %" for n in OUTPUTS) + ".")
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
    records = tags["main_comparisons"] | speakers["main_comparisons"]
    pages["benchmark"] = [pages["algorithms/WPDVROVER"][0], pages["algorithms/DOVER"][0], main_table(records)]
    return pages


if __name__ == "__main__":
    pages = tables(load(), crowd_lm())
    for page, texts in [*pages.items(), *measured(result("tags"), result("speakers")).items()]:
        print(f"## {page}\n\n" + "\n\n".join(texts) + "\n")
