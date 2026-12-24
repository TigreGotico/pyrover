"""Plot the result files of docs/data. Every number comes from a result file, or from a run of the example data of the guide.

Run: python docs/img/plot_results.py [name ...]
For each figure the script writes docs/img/<name>.json, the values that the figure shows, and docs/img/<name>.png.
It also prints the markdown image of each figure. The PNG needs matplotlib.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from plot_style import save

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "docs" / "guide")]
import example  # noqa: E402
from cnc import RATES  # noqa: E402
from costs import wer_table  # noqa: E402
from fuzz import by_class  # noqa: E402
from report_public import NAMES, against_crowdkit  # noqa: E402
from irover import PENALTY_ROWS, wer  # noqa: E402
from results import load, mean  # noqa: E402

from pyrover import ROVER, BayesROVER  # noqa: E402
from pyrover import wer as text_wer  # noqa: E402

POINTS = "difference in points, 95 % interval"
WER_POINTS = f"WER {POINTS}"
OWN_X = "Each panel has its own x scale."
NO_ZERO = "The y axis does not start at 0."


# ---- panels ------------------------------------------------------------------------------------------------
# A panel is {"title", "kind", "x", "series"}. `series` is name -> label -> value. The kinds:
#   intervals  a value is [estimate, low, high], or a list of them (one for each seed)
#   dots       a value is a list of numbers
#   bars       a value is one number, and `format` writes it next to the bar
#   lines      the labels are the points of the x axis and `y` names the y axis. With `even`, the points have equal distances

def panel(title: str, kind: str, x: str, series: dict, **more) -> dict:
    return {"title": title, "kind": kind, "x": x, "series": series, **more}


def points(d: dict, scale: float = 1, prefix: str = "") -> list[float]:
    """The [estimate, low, high] of a stored difference, in points."""
    return [scale * d[prefix + k] for k in ("delta", "low", "high")]


def _and(items: list[str]) -> str:
    return f"{', '.join(items[:-1])} and {items[-1]}"


def public_points(d: dict) -> list[float]:
    return [d["delta"], d["delta_low"], d["delta_high"]]


def _rows(ax, theme, p: dict) -> None:
    labels = list(dict.fromkeys(label for row in p["series"].values() for label in row))
    marks = {}  # the intervals of one label of one series
    for name, row in p["series"].items():
        first = next(iter(row.values()))
        marks[name] = len(first) if p["kind"] == "intervals" and isinstance(first[0], list) else 1
    total, start = sum(marks.values()), 0
    step = 0.8 / total
    if p["kind"] != "bars" and p.get("zero", True):
        ax.axvline(0, color=theme["muted"], linewidth=1)
    for color, (name, row) in zip(theme["series"], p["series"].items()):
        for label, value in row.items():
            values = value if marks[name] > 1 else [value]
            for i, v in enumerate(values):
                y = labels.index(label) + (start + i + 0.5) * step - 0.4
                if p["kind"] == "bars":
                    ax.barh(y, v, height=step * 0.86, color=color)
                    side = -1 if v < 0 else 1
                    ax.annotate(format(v, p["format"]), (v, y), (3 * side, 0), textcoords="offset points", va="center",
                                ha="left" if v >= 0 else "right", fontsize=8)
                elif p["kind"] == "dots":
                    ax.plot(v, [y] * len(v), "o", color=color, markersize=6, markeredgecolor=theme["surface"])
                else:
                    ax.plot(v[1:], [y, y], color=color)
                    ax.plot(v[0], y, "o", color=color, markersize=5 if total > 3 else 6)
        start += marks[name]
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18 if p["kind"] == "bars" else 0.06)


def _lines(ax, theme, p: dict) -> None:
    labels = sorted({label for row in p["series"].values() for label in row}, key=float)
    at = {label: i if p.get("even") else float(label) for i, label in enumerate(labels)}
    for color, row in zip(theme["series"], p["series"].values()):
        ax.plot([at[label] for label in row], list(row.values()), "-o", color=color, markersize=5)
    ax.set_xticks(list(at.values()), labels)
    ax.set_ylabel(p["y"], fontsize=9)
    ax.margins(x=0.06, y=0.1)


def draw(fig, theme, data: dict) -> None:
    from matplotlib.lines import Line2D

    panels, columns = data["panels"], data["columns"]
    axes = fig.subplots(math.ceil(len(panels) / columns), columns, squeeze=False, sharex=data.get("sharex", False),
                        sharey=data.get("sharey", False))
    captions = [data["note"]] if "note" in data else []
    one_label = columns > 2 and len({p["x"] for p in panels}) == 1
    if one_label:
        captions.insert(0, panels[0]["x"])
    for i, (ax, p) in enumerate(zip(axes.flat, panels)):
        (_lines if p["kind"] == "lines" else _rows)(ax, theme, p)
        ax.set_title(p["title"], fontsize=10)
        if not one_label:
            ax.set_xlabel(p["x"], fontsize=9)
        if data.get("sharey") and i % columns:
            ax.set_ylabel("")
    names = list(panels[0]["series"])
    if len(names) > 1:
        handles = [Line2D([], [], color=c, marker="o", label=n) for c, n in zip(theme["series"], names)]
        fig.legend(handles=handles, loc="outside upper center", ncols=min(len(names), 4), fontsize=9)
    if captions:
        fig.supxlabel("\n".join(captions), fontsize=9)


# ---- figures -----------------------------------------------------------------------------------------------
# Each function returns the plotted data, the size in inches, and the alt text, which is the main result.

def benchmark():
    sets = load("public")["sets"]
    rows = {name: public_points(sets[s]["classes"]["ROVER"]) for s, name in NAMES.items()}
    assert all(high < 0 for _, _, high in rows.values())
    weak = [name for s, name in NAMES.items() if sets[s]["weak_intervals"]]
    data = {"columns": 1, "panels": [panel("ROVER against the best single system", "intervals", WER_POINTS, {"ROVER": rows})],
            "note": f"{' and '.join(weak)}: fewer than 10 speakers or talks in the test part, weak interval."}
    differences = ", ".join(f"{name.removesuffix(' 17')} {d:+.2f}" for name, (d, _, _) in rows.items())
    return data, (7, 3.2), f"WER of ROVER minus WER of the best single recogniser, in points: {differences}."


def _classes(key):
    sets = load("public")["sets"]
    out = []
    for s, name in NAMES.items():
        rows = {c: public_points(key(x)) for c, x in sets[s]["classes"].items() if key(x)}
        out.append(panel(name, "intervals", WER_POINTS, {"class": rows}))
    return out


def _without_char_vote(panels) -> str:
    """Take `CharVote` out of the panels, where it would press the other classes together. Returns the note that says so."""
    values = [p["series"]["class"].pop("CharVote") for p in panels]
    assert all(low > 0 for _, low, _ in values)
    return (f"CharVote is not shown: its difference is {min(v[0] for v in values):+.2f} to {max(v[0] for v in values):+.2f} "
            "points, with every interval above 0.")


def benchmark_best():
    panels = _classes(lambda x: x)
    classes = len(panels[0]["series"]["class"])
    left_out = _without_char_vote(panels)
    better = [c for c in panels[0]["series"]["class"] if all(p["series"]["class"][c][2] < 0 for p in panels)]
    higher = {p["title"]: (c, v) for p in panels for c, v in p["series"]["class"].items() if v[0] > 0}
    assert {c for c, _ in higher.values()} == {"LVROVER"} and all(v[1] <= 0 for _, v in higher.values())
    return {"columns": 3, "sharey": True, "panels": panels, "note": f"{OWN_X}\n{left_out}"}, (10, 8), (
        f"Difference to the best single system. {len(better)} of {classes} classes have a 95 % interval below 0 on all six sets. "
        f"Only CharVote has an interval above 0. On {' and '.join(higher)} the estimate of LVROVER is above 0, and both intervals hold 0.")


def benchmark_rover():
    panels = _classes(lambda x: x["against_rover"] if "against_rover" in x else None)
    for p in panels:
        p["series"]["class"].pop("ROVER", None)
    left_out = _without_char_vote(panels)
    names = panels[0]["series"]["class"]
    assert not any(all(p["series"]["class"][c][2] < 0 for p in panels) for c in names)
    common = panels[0]["series"]["class"]
    assert not any(v[2] < 0 for v in common.values())
    worst = max(common, key=lambda c: common[c][0])
    return {"columns": 3, "sharey": True, "panels": panels, "note": f"{OWN_X}\n{left_out}"}, (10, 7.8), (
        "Difference to ROVER. No class has a 95 % interval below 0 on all six sets, and none has one on Common Voice 17, the largest set. "
        f"The largest loss in the figure for that set is {common[worst][0]:+.2f} points, of {worst}.")


def crowd_lm():
    classes = load("crowd-lm")["classes"]
    rows = {n: points(x["against_rover"]) for n, x in classes.items() if n not in ("ROVER", "LMNetworkROVER", "CharVote")}
    rows = dict(sorted(rows.items(), key=lambda item: item[1][0]))
    below = [n for n, v in rows.items() if v[2] < 0]
    above = [n for n, v in rows.items() if v[1] > 0]
    holds = [n for n in rows if n not in below + above]
    assert above == ["MBRDecoding"] and holds == ["MBRSelect"]
    left_out = " and ".join(f"{n} ({classes[n]['against_rover']['delta']:+.1f} points)" for n in ("LMNetworkROVER", "CharVote"))
    return {"columns": 1, "panels": [panel("Against ROVER, crowd transcripts", "intervals", WER_POINTS, {"class": rows})],
            "note": f"Not shown: {left_out}."}, (7.5, 3.6), (
        f"Difference to ROVER in pooled WER on test-clean and test-other. {_and(below)} have fewer errors, with intervals below 0. "
        f"MBRDecoding has more, at {rows['MBRDecoding'][0]:+.2f} points. The interval of MBRSelect holds 0.")


def _paired(study: str, against: str, x: str, names: dict) -> list[dict]:
    """Two panels: the error rate of each system, and its difference to the comparator."""
    classes = load(study)["classes"]
    rate = {label: [classes[n][k] for k in ("error", "low", "high")] for n, label in names.items()}
    difference = {label: points(classes[n]["against_base"]) for n, label in names.items()}
    return [panel(x, "intervals", "percent, 95 % interval", {"system": rate}, zero=False),
            panel(f"Difference to {against}", "intervals", POINTS, {"system": difference})]


def label_tags():
    tags = load("tags")
    names = {n: n for n in tags["classes"]}
    panels = _paired("tags", tags["base"], "Tag error rate", names)
    errors = {n: x["error"] for n, x in tags["classes"].items()}
    best = errors.pop(tags["single"])
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 4.6), (
        f"Tag error rates on UD English-EWT: the label classes have {min(errors.values()):.2f} to {max(errors.values()):.2f} %, "
        f"and the best tagger has {best:.2f} %. {min(errors, key=errors.get)} has the lowest rate.")


def speakers_ami():
    classes = load("speakers")["classes"]
    panels = _paired("speakers", "DOVER", "Error rate", {n: n for n in classes})
    error = {n: x["error"] for n, x in classes.items()}
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 5), (
        f"Diarization error rates on AMI: DOVERLap {error['DOVERLap']:.2f} %, the output VB {error['VB']:.2f} %, DOVER {error['DOVER']:.2f} %, "
        f"MultiAnchorDOVER {error['MultiAnchorDOVER']:.2f} % and GlobalMappingDOVER {error['GlobalMappingDOVER']:.2f} %.")


def benchmark_sources():
    sets = load("public")["sets"]
    panels = []
    for s, name in NAMES.items():
        r = sets[s]
        by_k = r["classes"]["ROVER"]["dev_wer_by_k"]
        rows = {"1": r["dev_wer"][r["rank"][0]], **{k: by_k[k] for k in sorted(by_k, key=int)}}
        panels.append(panel(name, "lines", "systems that vote (1: the best single system)", {"ROVER": rows}, y="WER, %"))
    best = {p["title"]: min(p["series"]["ROVER"], key=p["series"]["ROVER"].get) for p in panels}
    return {"columns": 3, "panels": panels, "note": "Each panel has its own y scale, and no y axis starts at 0."}, (9, 5), (
        "WER of ROVER by the number of systems, on the development part, without intervals. The lowest value is at "
        + _and([f"{k} systems on {name}" for name, k in best.items()]) + ".")


def benchmark_shared():
    sets = load("public")["sets"]
    same = {name: 100 * sets[s]["shared_errors"]["same_output_share"]["median"] for s, name in NAMES.items()}
    ratio = {name: sets[s]["shared_errors"]["joint_error_rate_ratio"]["median"] for s, name in NAMES.items()}
    return {"columns": 2, "sharey": True, "panels": [
        panel("Same wrong output", "bars", "% of the words that both get wrong", {"median": same}, format=".0f"),
        panel("Joint errors against chance", "bars", "times the value for independent errors", {"median": ratio}, format=".1f")]}, (8, 2.8), (
        f"Two systems that get the same word wrong give the same wrong output in {min(same.values()):.0f} to {max(same.values()):.0f} % of the cases. "
        f"They are wrong together {min(ratio.values()):.1f} to {max(ratio.values()):.1f} times more often than independent systems.")


def benchmark_order():
    sets = load("public")["sets"]
    wer, changed = {"10 random orders, lowest and highest": {}, 'order="centroid"': {}}, {}
    for s, name in NAMES.items():
        given, centroid = sets[s]["source_order"]["given"], sets[s]["source_order"]["centroid"]
        base = given["rank_order_wer"]
        wer["10 random orders, lowest and highest"][name] = [given["lowest_wer"] - base, given["highest_wer"] - base]
        wer['order="centroid"'][name] = [centroid["rank_order_wer"] - base]
        changed[name] = 100 * given["changed_share"]
        assert centroid["changed_share"] == 0
    largest = max(abs(v) for row in wer.values() for vs in row.values() for v in vs)
    return {"columns": 2, "sharey": True, "panels": [
        panel("WER against the best-first order", "dots", "WER difference in points", wer),
        panel("Texts that a random order changes", "bars", "% of the utterances", {"given": changed}, format=".1f")]}, (9, 3.4), (
        f"A random order of the sources changes the WER by at most {largest:.2f} points, and it changes the text in "
        f"{min(changed.values()):.1f} to {max(changed.values()):.1f} % of the utterances. With centroid order no text changes.")


def benchmark_bounds():
    sets = load("public")["sets"]
    rows = {"ROVER": {}, "best source of each utterance": {}, "best path of the network": {}}
    for s, name in NAMES.items():
        b = sets[s]["bounds"]
        for key, value in zip(rows, (sets[s]["classes"]["ROVER"]["test_wer"], b["oracle_select_wer"], b["rover_oracle_wer"])):
            rows[key][name] = value
    vote, _, path = rows.values()
    assert all(a > b > c for a, b, c in zip(*(r.values() for r in rows.values())))
    gaps = [vote[n] - path[n] for n in vote]
    return {"columns": 1, "panels": [panel("WER with a choice that sees the reference", "bars", "WER, %", rows, format=".2f")]}, (7.5, 4.6), (
        f"On every set the best path of the network has the lowest WER, {min(gaps):.2f} to {max(gaps):.2f} points below ROVER. "
        "The best source of each utterance is between the two.")


def class_aware_benchmark():
    sets = load("public")["sets"]
    rows = {name: public_points(sets[s]["classes"]["ClassAwareROVER"]["against_rover"]) for s, name in NAMES.items()}
    below, above = [n for n, v in rows.items() if v[2] < 0], [n for n, v in rows.items() if v[1] > 0]
    return {"columns": 1, "panels": [panel("ClassAwareROVER against ROVER", "intervals", WER_POINTS, {"class": rows})]}, (7, 3), (
        f"The 95 % interval of ClassAwareROVER against ROVER is below 0 on {' and '.join(below)} only, at {rows[below[0]][0]:+.2f} points. "
        f"It is above 0 on {' and '.join(above)}.")


def split_merge():
    sets = load("public")["sets"]
    test, dev, rover = {}, {}, {}
    for s, name in NAMES.items():
        test[name], dev[name] = against_crowdkit(sets[s])
        test[name] = [test[name]]
        rover[name] = public_points(sets[s]["classes"]["SplitMergeROVER"]["against_rover"])
    values = [v[0] for v in test.values()]
    above, below = [n for n, v in rover.items() if v[1] > 0], [n for n, v in rover.items() if v[2] < 0]
    return {"columns": 2, "sharey": True, "note": OWN_X, "panels": [
        panel("Against CrowdKitROVER", "dots", "WER difference in points", {"test": test, "development, 3 to 13 sources": dev}),
        panel("Against ROVER, test", "intervals", WER_POINTS, {"test": rover})]}, (9, 3.6), (
        f"On the test parts the repair changes the WER of CrowdKitROVER by {min(values):+.2f} to {max(values):+.2f} points, without intervals. "
        f"Against ROVER the 95 % interval is above 0 on {' and '.join(above)} and below 0 on {' and '.join(below)}. The other intervals hold 0.")


def _ties():
    for s, name in NAMES.items():
        by_k = load("ties")["sets"][s]["by_k"]
        for k in sorted(by_k, key=int):
            yield name, k, by_k[k]


def ties_share():
    rows = {name: {} for name in NAMES.values()}
    for name, k, c in _ties():
        rows[name][k] = 100 * c["best_first"]["ties"] / c["best_first"]["slots"]
    shares = [v for row in rows.values() for v in row.values()]
    three = [row["3"] for row in rows.values()]
    for row in rows.values():
        assert list(row.values()) == sorted(row.values(), reverse=True)
    return {"columns": 1, "panels": [panel("Tied slots", "lines", "sources that vote", rows, y="% of the slots with 2 or more candidates")], "note": NO_ZERO}, (6.5, 4), (
        f"The share of tied slots falls on every set when more sources vote: {min(three):.1f} to {max(three):.1f} % with 3 sources, "
        f"and {min(shares):.1f} % with 13 sources on Common Voice 17.")


def ties_difference():
    panels = []
    for variant, title in (("worst_first", "Worst first"), ("centroid", "centroid"), ("centroid_weighted", "centroid with rank weights")):
        rows = {f"{name}, {k}": public_points(c[variant]["against_best_first"]) for name, k, c in _ties()}
        panels.append(panel(title, "intervals", WER_POINTS, {"variant": rows}))
    worst, centroid, weighted = ([v for v in p["series"]["variant"].values()] for p in panels)
    assert not any(v[1] > 0 or v[2] < 0 for v in weighted)
    return {"columns": 3, "sharey": True, "panels": panels, "note": OWN_X}, (10.5, 4.8), (
        f"WER of three orders minus the WER of best first, on {len(worst)} rows of set and number of sources. The 95 % interval is above 0 in "
        f"{sum(v[1] > 0 for v in worst)} rows of worst first and in {sum(v[1] > 0 for v in centroid)} rows of centroid, and below 0 in "
        f"{sum(v[2] < 0 for v in worst)} and {sum(v[2] < 0 for v in centroid)}. With rank weights every interval holds 0.")


def _shared(series, y):
    """One panel for each scenario. `series` gives name -> value for a cell."""
    panels = []
    for scenario, cells in load("shared")["scenarios"].items():
        rows: dict[str, dict] = {}
        for c, cell in cells.items():
            for name, value in series(cell).items():
                rows.setdefault(name, {})[c] = value
        panels.append(panel(scenario, "lines", "correlation", rows, y=y))
    return panels


def shared_errors():
    panels = _shared(lambda cell: {"ROVER": cell["classes"]["ROVER"]["wer"], "best single source": cell["best_single"]["wer"],
                                   "MaxConfidenceROVER": cell["classes"]["MaxConfidenceROVER"]["wer"]}, "WER, %")
    rows = panels[2]["series"]
    scenarios = load("shared")["scenarios"]
    vote = {c: x["classes"]["ROVER"]["vs_best"] for c, x in scenarios[panels[2]["title"]].items()}
    assert all(vote[c]["high"] < 0 for c in ("0.0", "0.1", "0.2", "0.3")) and vote["0.5"]["low"] > 0
    assert all(x["classes"]["MaxConfidenceROVER"]["vs_rover"]["high"] < 0 for cells in scenarios.values() for x in cells.values())
    return {"columns": 3, "sharey": True, "panels": panels}, (10, 3.8), (
        f"In the scenario {panels[2]['title']}, the WER of ROVER is below the {rows['best single source']['0.3']:.2f} % of the best single source up to a correlation of 0.3, "
        f"and above it at 0.5, with {rows['ROVER']['0.5']:.2f} %. MaxConfidenceROVER is below ROVER in every cell. No 95 % interval of these differences holds 0.")


def shared_errors_overlap():
    cells = load("shared")["scenarios"]
    ratio = {s: {c: x["joint_error_ratio"] for c, x in row.items()} for s, row in cells.items()}
    same = {s: {c: 100 * x["same_output_share"] for c, x in row.items()} for s, row in cells.items()}
    return {"columns": 2, "panels": [
        panel("Joint errors against chance", "lines", "correlation", ratio, y="times the independent value"),
        panel("Same wrong output", "lines", "correlation", same, y="% of the words that both get wrong")]}, (8.5, 3.4), (
        f"Both measures of shared errors rise with the correlation. The joint errors go from {min(r['0.0'] for r in ratio.values()):.1f} to "
        f"{max(r['0.5'] for r in ratio.values()):.1f} times the value for independent errors, and the same wrong output from "
        f"{min(r['0.0'] for r in same.values()):.0f} to {max(r['0.5'] for r in same.values()):.0f} %.")


def shared_errors_classes():
    names = ("BayesROVER", "OneCoinROVER", "MaxConfidenceROVER", "AvgConfidenceROVER", "WeightedROVER")
    panels = _shared(lambda cell: {n: cell["classes"][n]["vs_rover"]["delta"] for n in names}, "WER minus WER of ROVER, points")
    learned = max(abs(v) for p in panels for n in ("WeightedROVER", "BayesROVER", "OneCoinROVER") for v in p["series"][n].values())
    last = panels[2]["series"]
    return {"columns": 3, "sharey": True, "panels": panels,
            "note": f"BayesROVER, OneCoinROVER and WeightedROVER stay within {learned:.3f} points of 0, so their lines cover each other."}, (10, 4), (
        f"The learned classes stay within {learned:.3f} points of ROVER in every cell. At a correlation of 0.5 in the scenario {panels[2]['title']}, "
        f"MaxConfidenceROVER is {last['MaxConfidenceROVER']['0.5']:+.2f} points from ROVER and AvgConfidenceROVER {last['AvgConfidenceROVER']['0.5']:+.2f}.")


def shared_errors_order():
    panels, values = [], []
    for scenario, cells in load("shared")["scenarios"].items():
        rows = {c: [x["order"][k] - x["classes"]["ROVER"]["wer"] for k in ("lowest", "highest")] for c, x in cells.items()}
        values += [abs(v) for row in rows.values() for v in row]
        panels.append(panel(scenario, "dots", "WER difference in points", {"order": rows}))
    return {"columns": 3, "sharey": True, "sharex": True, "panels": panels, "note": "Rows: correlation. Dots: the lowest and the highest WER of 10 random orders, minus the WER of the given order."}, (9, 3), (
        f"A random order of the sources changes the WER of ROVER by at most {max(values):.2f} points in the 15 cells.")


def system_weights():
    scenarios = load("system-weights")["scenarios"]
    panels = [panel(f"minus {name}", "intervals", WER_POINTS,
                    {s: {f"correlation {c}": points(x["against"][name]) for c, x in cells.items()} for s, cells in scenarios.items()})
              for name in ("MaxConfidenceROVER", "unit weights")]
    main = scenarios["two noise"]["0.2"]["against"]["MaxConfidenceROVER"]
    best = scenarios["one good"]["0.5"]["against"]["MaxConfidenceROVER"]
    gain = scenarios["one good"]["0.5"]["against"]["unit weights"]
    assert main["low"] < 0 < main["high"] and best["high"] < 0 and gain["high"] < 0
    return {"columns": 2, "sharey": True, "panels": panels, "note": OWN_X}, (9, 4.2), (
        f"The main comparison with MaxConfidenceROVER shows no difference: {main['delta']:+.3f} points of WER, and the interval holds 0. "
        f"With one good source at a correlation of 0.5, the weights change the WER by {gain['delta']:+.3f} points against unit weights, "
        f"and the class is {best['delta']:+.3f} points from MaxConfidenceROVER.")


def cross_scoring():
    arms = ("mean, T=1", "mean, T=0.1", "product, T=0.1", "mean, T=0.1, own score None")
    panels = []
    for method in ("MBRSelect", "ROVER"):
        for link in ("strong", "weak", "none"):
            series = {f"bias {r['bias']:.0f}": {arm: points(r[method][arm]) for arm in arms}
                      for r in load("cross")["scenarios"] if r["link"] == link}
            panels.append(panel(f"{method}, link {link}", "intervals", WER_POINTS, series))
    strong = [v[0] for row in panels[0]["series"].values() for v in row.values()]
    none = [v for i in (2, 5) for row in panels[i]["series"].values() for v in row.values()]
    assert all(v[2] < 0 for row in panels[0]["series"].values() for v in row.values())
    return {"columns": 3, "sharey": True, "sharex": True, "panels": panels}, (10.5, 5), (
        f"With a strong link between score and errors, the posteriors change the WER of MBRSelect by {max(strong):+.2f} to {min(strong):+.2f} points. "
        f"With no link, {sum(v[1] > 0 for v in none)} of {len(none)} intervals are above 0, up to {max(v[0] for v in none):+.2f} points.")


SPLITS = ("dev-clean", "dev-other", "test-clean", "test-other")


def _worker_label(name: str) -> str:
    return name.replace("(by=source)", "")


def crowd_wer():
    splits = load("crowd")["splits"]
    panels = []
    for s in SPLITS:
        c = splits[s]
        rows = {"Oracle": c["Oracle"]["mean_wer"], **{n: x["mean_wer"] for n, x in c["classes"].items()},
                "Random, expected value": c["Random"]["mean_wer"]}
        panels.append(panel(s, "bars", "mean WER, %", {"system": rows}, format=".2f"))
    order = sorted(panels[0]["series"]["system"], key=panels[0]["series"]["system"].get)
    for p in panels:
        p["series"]["system"] = {n: p["series"]["system"][n] for n in order}
    lowest = []
    for p in panels:
        rows = {n: v for n, v in p["series"]["system"].items() if n != "Oracle"}
        best = min(rows, key=rows.get)
        lowest.append(f"{best} with {rows[best]:.2f} % on {p['title']}")
    return {"columns": 4, "sharey": True, "sharex": True, "panels": panels}, (11, 3.8), (
        "Mean WER without intervals. The lowest value of a class is that of " + _and(lowest) + ".")


def crowd_difference():
    splits = load("crowd")["splits"]
    panels, hidden = [], []
    for s in SPLITS:
        rows = {n: points(x["delta_pooled_vs_ROVER"]) for n, x in splits[s]["classes"].items() if n != "ROVER"}
        hidden.append(rows.pop("MajoritySelect")[0])
        panels.append(panel(s, "intervals", WER_POINTS, {"class": rows}))
    for n in ("ROVER(centroid)", "CrowdKitROVER"):
        assert all(p["series"]["class"][n][2] < 0 for p in panels)
    centroid = [p["series"]["class"]["ROVER(centroid)"][0] for p in panels]
    return {"columns": 4, "sharey": True, "sharex": True, "panels": panels,
            "note": f"MajoritySelect is off the scale and not drawn: {min(hidden):+.2f} to {max(hidden):+.2f} points."}, (11, 3), (
        f"ROVER(centroid) and CrowdKitROVER have fewer errors than ROVER on all four splits, with every 95 % interval below 0. "
        f"ROVER(centroid) is at {max(centroid):+.2f} to {min(centroid):+.2f} points.")


def crowd_workers():
    splits = load("crowd")["splits"]
    panels = []
    for base in ("ROVER", "CrowdKitROVER"):
        series: dict[str, dict] = {}
        for s in SPLITS:
            for n, x in sorted(splits[s]["worker_classes"].items(), key=lambda item: "OAB".index(item[0][0])):
                series.setdefault(_worker_label(n), {})[s] = points(x[f"delta_pooled_vs_{base}"])
        panels.append(panel(f"Against {base}", "intervals", WER_POINTS, series))
    learned = [v for p in panels for n in ("OneCoinROVER", "AgreementROVER") for v in p["series"][n].values()]
    assert all(v[2] < 0 for v in learned)
    ds = [v[0] for v in panels[0]["series"]["OneCoinROVER"].values()]
    return {"columns": 2, "sharey": True, "panels": panels, "note": OWN_X}, (9, 3.8), (
        "OneCoinROVER and AgreementROVER have fewer errors than ROVER and CrowdKitROVER on all four splits, with every 95 % interval below 0. "
        f"OneCoinROVER is at {max(ds):+.2f} to {min(ds):+.2f} points from ROVER.")


def crowd_prior():
    sweep = load("crowd")["prior_sweep_dev_clean"]
    names = ("OneCoinROVER(by=source)", "AgreementROVER(by=source)", "BayesROVER(by=source)")
    series = {_worker_label(n): {k: sweep[k][n]["mean_wer"] for k in sorted(sweep, key=int)} for n in names}
    spread = max(max(row.values()) - min(row.values()) for row in series.values())
    return {"columns": 1, "panels": [panel("Mean WER on dev-clean", "lines", "prior k", series, y="mean WER, %", even=True)],
            "note": f"{NO_ZERO} It covers {max(max(r.values()) for r in series.values()) - min(min(r.values()) for r in series.values()):.2f} points."}, (6.5, 3.8), (
        f"The prior k from 0 to 100 changes the mean WER of a class by at most {spread:.2f} points. Each class has its highest value at k = 100. The values have no intervals."
    )


def _pooled(data, key):
    return {n: points(x[key], 100) for n, x in data["aligners"].items()}


def _pooled_wer(data, name):
    return 100 * sum(map(sum, data["aligners"][name]["errors"])) / sum(map(sum, data["words"]))


def aligners_mixed():
    data = load("aligners")["mixed"]
    given, centroid = _pooled(data, "pooled"), _pooled(data, "against_centroid")
    del given["given"], centroid["centroid"]
    assert not any(v[2] < 0 for v in centroid.values())
    best = min(given, key=lambda n: given[n][0])
    return {"columns": 2, "note": OWN_X, "panels": [panel(f"Against {n}", "intervals", WER_POINTS, {"aligner": rows}) for n, rows in (("given", given), ("centroid", centroid))]}, (9, 3), (
        f"Against given, every aligner except star has a 95 % interval below 0, and {best} has the lowest WER, {_pooled_wer(data, best):.2f} % against {_pooled_wer(data, 'given'):.2f} %. "
        "No aligner has an interval below 0 against centroid.")


def aligners_substitutions():
    data = load("aligners")["substitutions"]
    rows = _pooled(data, "pooled")
    del rows["given"]
    assert all(v[1] <= 0 <= v[2] for v in rows.values())
    return {"columns": 1, "panels": [panel("Against given", "intervals", WER_POINTS, {"aligner": rows})]}, (7, 3), (
        f"With substitutions only, every 95 % interval against given holds 0. The WER is {_pooled_wer(data, 'given'):.2f} % for given "
        f"and {_pooled_wer(data, 'centroid'):.2f} % for centroid.")


def cnc_cases():
    cases = load("cnc")["random"]
    rows = {"other slot layout than ROVER": cases["layout"], "other text than ROVER": cases["text"], "other text than WeightedROVER": cases["weighted_text"]}
    rows = {n: 100 * mean(v) for n, v in rows.items()}
    values = list(rows.values())
    return {"columns": 1, "panels": [panel("ConfusionNetworkCombination on random cases", "bars", f"% of {len(cases['text']):,} cases", {"cases": rows}, format=".1f")]}, (7, 2.2), (
        f"The slot layout differs from that of ROVER in {values[0]:.1f} % of the random cases, and the text in {values[1]:.1f} %. "
        f"With weights, the text differs from that of WeightedROVER in {values[2]:.1f} %.")


def cnc_wer():
    against = load("cnc")["against"]
    rows = {"all" if key == "all" else f"{100 * float(key):.0f} % errors": points(x, 100) for key, x in against.items()}
    rates = [f"{100 * rate:.0f} % errors" for rate in RATES]
    below = [r for r in rates if rows[r][2] < 0]
    assert below == rates[-1:] and not any(rows[r][1] > 0 for r in rates)
    return {"columns": 1, "panels": [panel("ConfusionNetworkCombination minus ROVER", "intervals", WER_POINTS, {"class": rows})]}, (7, 2.6), (
        f"Of the three error rates of the sources, only 30 % has a 95 % interval below 0, at {rows[below[0]][0]:+.2f} points. "
        f"The intervals at 10 and 20 % hold 0. Over all cases the difference is {rows['all'][0]:+.2f} points.")


def iterative():
    data = load("iterative")
    panels = []
    for kind, row in data.items():
        series = {"lower": {}, "equal": {}, "higher": {}}
        for setting, xs in row.items():
            label = setting.replace("`", "").replace(', until="stable"', ", stable")
            for name, count in zip(series, (sum(x < 0 for x in xs), xs.count(0), sum(x > 0 for x in xs))):
                series[name][label] = 100 * count / len(xs)
        panels.append(panel(f"{len(xs):,} {kind} cases", "bars", "% of the cases", series, format=".1f"))
    a, b = (p["series"]["higher"]['keep="always", 2 rounds'] for p in panels)
    assert all(p["series"]["higher"]['keep="better", 2 rounds'] == 0 for p in panels)
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 3.8), (
        f'With keep="always", the refinement raises the sum of pairs in {a:.1f} % of the random cases and in {b:.1f} % of the simulated ones. '
        'With keep="better", it never raises the sum.')


def g2p():
    data = load("g2p")
    series = {name: {f"seed {i}": points(r[name], 100) for i, r in enumerate(data)} for name in ("CharCost", "DistanceCost")}
    distance = list(series["DistanceCost"].values())
    assert all(v[0] < 0 for v in distance)
    return {"columns": 1, "panels": [panel("Against ROVER()", "intervals", f"PER {POINTS}", series)]}, (7, 3.8), (
        f"DistanceCost has a lower phone error rate than ROVER() in all {len(distance)} seeds, by {-max(v[0] for v in distance):.2f} to "
        f"{-min(v[0] for v in distance):.2f} points. The 95 % interval is below 0 in {sum(v[2] < 0 for v in distance)} of them.")


LLM_METHODS = ("majority", "first", "sum normalized", "sum unnormalized", "mean normalized", "mean unnormalized")


def llm():
    panels = []
    for setting, row in load("llm").items():
        series = {n: {m: 100 * mean(r[n]["acc"] for r in runs) for m, runs in row.items()} for n in LLM_METHODS}
        panels.append(panel(setting, "lines", "samples for each question", series, y="accuracy, %"))
    gains = [p["series"]["sum normalized"][m] - v for p in panels[1:] for m, v in p["series"]["majority"].items()]
    runs = [r["sum normalized"] for setting in ("informative", "long-correct") for row in load("llm")[setting].values() for r in row]
    long = panels[2]["series"]["sum unnormalized"]
    return {"columns": 3, "sharey": True, "panels": panels}, (10, 4), (
        f"In the settings informative and long-correct, the normalized weighted sum has {min(gains):.1f} to {max(gains):.1f} points more accuracy than the majority vote, "
        f"and the 95 % interval is above 0 in {sum(r['low'] > 0 for r in runs)} of {len(runs)} runs. "
        f"In long-correct, the unnormalized weighted sum falls to {min(long.values()):.1f} %.")


def _ocr_label(name: str) -> str:
    return "best engine" if name.startswith("best engine") else name


def ocr_mean():
    data = load("ocr")
    series = {s: {_ocr_label(n): 100 * mean(r["methods"][n]["cer"] for r in runs) for n in runs[0]["methods"]} for s, runs in data.items()}
    best = [min(row, key=row.get) for row in series.values()]
    assert best == ["NaiveBayesROVER 1"] * 2
    a, b = series.values()
    return {"columns": 1, "panels": [panel("Mean over 5 seeds", "bars", "CER, %", series, format=".2f")]}, (7, 4.8), (
        f"NaiveBayesROVER with smoothing=1 has the lowest mean character error rate: {a[best[0]]:.2f} % against {a['ROVER']:.2f} % for ROVER with independent "
        f"errors, and {b[best[1]]:.2f} % against {b['ROVER']:.2f} % with the shared confusion.")


def ocr_seeds():
    panels = []
    for setting, runs in load("ocr").items():
        rows = {_ocr_label(n): [points(r["methods"][n], 100) for r in runs] for n in runs[0]["methods"] if n not in ("ROVER", "CharROVER")}
        panels.append(panel(setting, "intervals", f"CER {POINTS}", {"seed": rows}))
    bayes = [v for p in panels for v in p["series"]["seed"]["NaiveBayesROVER 1"]]
    assert all(v[2] < 0 for v in bayes)
    return {"columns": 2, "sharey": True, "sharex": True, "panels": panels,
            "note": "One line for each seed. CharROVER gives the output of ROVER and is not drawn."}, (9, 4.6), (
        f"Against ROVER, NaiveBayesROVER with smoothing=1 is the only method with a 95 % interval below 0 in all {len(bayes)} runs, "
        f"at {max(v[0] for v in bayes):+.2f} to {min(v[0] for v in bayes):+.2f} points.")


def fuzz():
    shares = {n: r / c for n, (c, r) in by_class(load("fuzz")["engines"]).items() if r}
    shares = dict(sorted(shares.items(), key=lambda item: -item[1]))
    top = next(iter(shares))
    return {"columns": 1, "panels": [panel("Classes that refuse a case", "bars", "refused share of the cases", {"class": shares}, format=".2f")]}, (7, 4), (
        f"{top} refuses the largest share of its cases, {shares[top]:.2f}. The ceiling of the fuzz is 0.50.")


def class_aware():
    data = load("class-aware")["specialists"]
    rows = {n: [100 * x[k] for k in ("wer", "low", "high")] for n, x in data.items()}
    return {"columns": 1, "panels": [panel("Accuracy that depends on the class of the word", "intervals", "WER in %, 95 % interval", {"class": rows}, zero=False)],
            "note": "The x axis does not start at 0."}, (7, 2.4), (
        f"ClassAwareROVER has a WER of {rows['ClassAwareROVER'][0]:.2f} %, against {rows['ROVER'][0]:.2f} % for ROVER and {rows['BayesROVER'][0]:.2f} % for BayesROVER. "
        "The 95 % intervals do not overlap.")


def chars():
    data = load("chars")
    names = {"best source": "best source", "ROVER": "ROVER", "CharROVER": "CharROVER", "ISRIVote": "ISRIVote",
             "TwoLevelROVER tie": 'TwoLevelROVER, "tie"', "TwoLevelROVER no_majority": 'TwoLevelROVER, "no_majority"'}

    def rate(runs, name, unit):
        sources = [n for n in runs[0] if n.startswith("source")] if name == "best source" else [name]
        return 100 * min(mean(r[n][unit] for r in runs) for n in sources)

    panels = [panel(title, "bars", x, {regime: {label: rate(runs, n, unit) for n, label in names.items()} for regime, runs in data.items()}, format=".2f")
              for unit, title, x in (("word", "Words", "word error rate, %"), ("char", "Characters", "character error rate, %"))]
    independent, shared = panels[0]["series"].values()
    tie = 'TwoLevelROVER, "tie"'
    assert all(shared[n] > shared["ROVER"] for n in names.values() if n not in ("ROVER", tie))
    assert all(r[n]["word_vs_rover"]["high"] < 0 for r in data["independent"] for n in r if "word_vs_rover" in r[n])
    below = sum(r["TwoLevelROVER tie"]["word_vs_rover"]["high"] < 0 for r in data["shared"])
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 4.4), (
        f"With independent errors, every character vote has a word error rate of at most {max(v for n, v in independent.items() if n not in ('best source', 'ROVER')):.2f} %, against "
        f"{independent['ROVER']:.2f} % for ROVER. With shared errors, only TwoLevelROVER with contested=\"tie\" has a lower word error rate than ROVER, {shared[tie]:.2f} % against {shared['ROVER']:.2f} %, "
        f"and its 95 % interval is below 0 in {below} of {len(data['shared'])} seeds.")


def _consensus_mt(setting: str):
    runs = load("consensus-mt")[setting]
    names = ("ConsensusMT", "MultiSkeletonMT", "best single")
    panels = [panel(metric, "intervals", f"{metric} {POINTS}", {"seed": {
        n: [[r[n][metric][0] - r["ROVER"][metric][0], *r[n][metric][1:]] for r in runs] for n in names}}) for metric in ("WER", "TER")]
    means = {n: mean(r[n]["TER"][0] for r in runs) for n in ("ROVER", "ConsensusMT", "MultiSkeletonMT")}
    assert all(v[2] < 0 for v in panels[1]["series"]["seed"]["MultiSkeletonMT"])
    return {"columns": 2, "sharey": True, "panels": panels, "note": f"Difference to ROVER. One line for each seed. {OWN_X}"}, (9, 3.2), (
        f'In the {setting} setting, the TER of MultiSkeletonMT is below that of ROVER in every seed, with the whole 95 % interval below 0. '
        f'The mean TER is {means["MultiSkeletonMT"]:.2f} %, against {means["ConsensusMT"]:.2f} % for ConsensusMT and {means["ROVER"]:.2f} % for ROVER.')


def consensus_mt_moderate():
    return _consensus_mt("moderate")


def consensus_mt_hard():
    return _consensus_mt("hard")


def _labels(study: str, base: str):
    runs = load("labels")[study]
    rates = {n.capitalize() if n.startswith("tagger") else n: 100 * mean(r["rate"][n] for r in runs) for n in runs[0]["rate"]}
    differences = {n: [points(r["against"][n], 100) for r in runs] for n in runs[0]["against"]}
    return rates, differences, {"columns": 2, "panels": [
        panel("Mean over 5 seeds", "bars", "error rate, %", {"mean": rates}, format=".2f"),
        panel(f"Against {base}, each seed", "intervals", POINTS, {"mean": differences})]}, (10, 3.2)


def label_rover():
    rates, differences, data, size = _labels("weights", "LabelROVER")
    assert all(v[2] < 0 for v in differences["PrecisionRecallROVER"]) and any(v[1] > 0 for v in differences["TagPrecisionROVER"])
    return data, size, (
        f"PrecisionRecallROVER has the lowest mean error rate, {rates['PrecisionRecallROVER']:.2f} % against {rates['LabelROVER']:.2f} % for LabelROVER, and its 95 % interval is below 0 in "
        "every seed. The interval of TagPrecisionROVER is above 0 in one seed.")


def label_stacked():
    rates, differences, data, size = _labels("stacked", "PrecisionRecallROVER")
    assert all(v[2] < 0 for row in differences.values() for v in row)
    return data, size, (
        f"The stacked votes have the lowest mean error rates, {rates['WPDVROVER']:.2f} % for WPDVROVER and {rates['TagPairROVER']:.2f} % for TagPairROVER, against "
        f"{rates['PrecisionRecallROVER']:.2f} % for PrecisionRecallROVER. Every 95 % interval of the difference is below 0.")


def _irover(name: str, *systems: str) -> dict[str, dict]:
    """`IROVER` minus each system, for each seed of a study."""
    return {system: {f"seed {seed}": points(x["against"][system], 100) for seed, x in load("irover")[name].items()} for system in systems}


def irover_confidence():
    x = load("irover")["informative"]["1"]
    names = {"ROVER": "ROVER", "MaxConfidenceROVER": "MaxConfidenceROVER, defaults", "MaxConfidenceROVER, chosen": "MaxConfidenceROVER, chosen settings"}
    rows = {label: points(x["against"][n], 100) for n, label in names.items()}
    first, default, chosen = rows.values()
    assert first[2] < 0 and default[2] < 0 and chosen[1] <= 0 <= chosen[2]
    return {"columns": 1, "panels": [panel("IROVER minus another class, informative confidence", "intervals", WER_POINTS, {"class": rows})]}, (7.5, 2.4), (
        f"IROVER has a WER of {wer(x, 'IROVER'):.2f} %, against {wer(x, 'ROVER'):.2f} % for ROVER, and the 95 % interval is below 0. It is also below 0 against "
        "MaxConfidenceROVER with its defaults. Against the settings chosen on the training part, the interval holds 0.")


def irover_noise():
    series = _irover("equal noise", "ROVER")
    rows = list(series["ROVER"].values())
    return {"columns": 1, "panels": [panel("IROVER minus ROVER, equal sources, noise confidence", "intervals", WER_POINTS, series)]}, (7, 3), (
        f"The 95 % interval of IROVER minus ROVER is below 0 in {sum(v[2] < 0 for v in rows)} of {len(rows)} seeds. "
        f"The mean difference is {mean(v[0] for v in rows):+.2f} points.")


def irover_slots():
    rows = {f"{'tie' if tie else 'no tie'}, {a} against {b}, {'null' if null else 'a word'} to {'a word' if null else 'another word'}": n
            for tie, null, a, b, n in load("irover")["changed slots"]}
    ties, total = sum(n for label, n in rows.items() if label.startswith("tie")), sum(rows.values())
    return {"columns": 1, "panels": [panel("Decisions of ROVER that IROVER changes, seed 21", "bars", "decisions", {"decisions": rows}, format="d")]}, (7.5, 2.4), (
        f"{ties} of the {total} decisions that IROVER changes are ties of ROVER.")


def irover_unequal():
    series = _irover("unequal", "ROVER", "BayesROVER")
    assert all(v[2] < 0 for row in series.values() for v in row.values())
    return {"columns": 1, "panels": [panel("IROVER minus another class, unequal sources", "intervals", WER_POINTS, series)]}, (7, 3.4), (
        "With unequal sources and no confidence, the 95 % interval of IROVER against ROVER and against BayesROVER is below 0 in every seed.")


def irover_penalty():
    rows = {f"{label.split(',')[0].lower()}, seed {seed}": points(x["against"]["ROVER, null penalty"], 100)
            for name, label in PENALTY_ROWS.items() for seed, x in load("irover")[name].items()}
    below = [label.split(" seed ")[1] for label, v in rows.items() if v[2] < 0]
    assert not any(v[1] > 0 for v in rows.values())
    return {"columns": 1, "panels": [panel("IROVER minus ROVER with a chosen null penalty", "intervals", WER_POINTS, {"seed": rows})]}, (7, 3.8), (
        f"Against ROVER with a null penalty chosen on the training part, the 95 % interval of IROVER is below 0 on seeds {_and(below)} "
        f"and holds 0 on the other {len(rows) - len(below)} seeds. On seed 23, the upper end is close to 0, at {rows['equal, seed 23'][2]:.2f} points.")


def _dover(study: str) -> dict[str, dict]:
    return {pair: {f"seed {i}": points(r["against"][pair], 100) for i, r in enumerate(load("dover")[study])}
            for pair in load("dover")[study][0]["against"]}


ERROR_POINTS = f"error rate {POINTS}"


def dover():
    series = _dover("DOVER")
    rows = series["DOVER minus best"].values()
    assert all(v[2] < 0 for v in rows)
    return {"columns": 1, "panels": [panel("DOVER minus the best source", "intervals", ERROR_POINTS, series)]}, (7, 2.8), (
        f"The error rate of DOVER is {-max(v[0] for v in rows):.1f} to {-min(v[0] for v in rows):.1f} points lower than that of the best source. "
        "The 95 % interval of the difference is below 0 in every seed.")


def doverlap():
    series = _dover("DOVERLap")
    best, vote = (series[f"DOVERLap minus {n}"] for n in ("best", "DOVER"))
    assert all(v[2] < 0 for v in best.values())
    return {"columns": 2, "sharey": True, "note": OWN_X, "panels": [
        panel("DOVERLap minus the best source", "intervals", ERROR_POINTS, {"seed": best}),
        panel("DOVERLap minus DOVER", "intervals", ERROR_POINTS, {"seed": vote})]}, (9, 3), (
        "The 95 % interval of DOVERLap minus the best source is below 0 in every seed. "
        f"Against DOVER it is below 0 in {sum(v[2] < 0 for v in vote.values())} of {len(vote)} seeds and holds 0 in the other.")


def calibration_scores():
    scores = load("calibration")["scores"]
    sources = ("cubed", "informative", "overlap")
    panels = []
    for metric, title, x in (("ece", "ECE, lower is better", "expected calibration error"), ("nce", "NCE, higher is better", "normalized cross entropy")):
        series = {"raw": {s: scores["histogram"][i][metric][0] for i, s in enumerate(sources)},
                  **{label: {s: scores[m][i][metric][1] for i, s in enumerate(sources)} for m, label in (("histogram", "histogram"), ("platt", "Platt, logit"))}}
        panels.append(panel(title, "bars", x, series, format=".3f"))
    for p, sign in zip(panels, (1, -1)):
        raw, *fitted = p["series"].values()
        assert all(sign * row[s] < sign * raw[s] for row in fitted for s in sources)
    raw, histogram, _ = panels[0]["series"].values()
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 3.6), (
        f"Both methods give each source a lower ECE and a higher NCE on held-out items. The ECE of the cubed source goes from {raw['cubed']:.3f} to {histogram['cubed']:.3f} with the histogram. "
        "The values have no intervals.")


def calibration_vote():
    rows = {f"seed {seed}": points(x["delta"], 100) for seed, x in load("calibration")["votes"].items()}
    assert all(v[1] > 0 for v in rows.values())
    return {"columns": 1, "panels": [panel("WER with raw confidences minus WER with calibrated ones", "intervals", WER_POINTS, {"seed": rows})]}, (7, 2.8), (
        f"The raw confidences give a WER that is {min(v[0] for v in rows.values()):.2f} to {max(v[0] for v in rows.values()):.2f} points higher than the calibrated ones. "
        "Every 95 % interval is above 0.")


def agreement():
    cases = dict(zip(("independent errors", "shared, correlation 0.3", "shared, correlation 0.5"), load("agreement").values()))
    series = {n: {case: points(x["against"][f"{n} minus ROVER"], 100) for case, x in cases.items()} for n in ("AgreementROVER", "OneCoinROVER")}
    assert all(list(row.values())[2][1] > 0 and all(v[1] <= 0 <= v[2] for v in list(row.values())[:2]) for row in series.values())
    a, b = (row["shared, correlation 0.5"][0] for row in series.values())
    return {"columns": 1, "panels": [panel("Against ROVER", "intervals", WER_POINTS, series)]}, (7.5, 3), (
        f"With shared errors at a correlation of 0.5, AgreementROVER is {a:+.2f} and OneCoinROVER {b:+.2f} points from ROVER, and both 95 % intervals are above 0. "
        "With independent errors and at a correlation of 0.3, the intervals hold 0.")


def agreement_benchmark():
    sets = load("public")["sets"]
    rows = {name: public_points(sets[s]["classes"]["AgreementROVER"]["against_rover"]) for s, name in NAMES.items()}
    above = [n for n, v in rows.items() if v[1] > 0]
    assert len(above) == 1 and not any(v[2] < 0 for v in rows.values())
    return {"columns": 1, "panels": [panel("AgreementROVER against ROVER", "intervals", WER_POINTS, {"class": rows})]}, (7, 3), (
        f"No 95 % interval of AgreementROVER against ROVER is below 0. On {above[0]} the interval is above 0, at {rows[above[0]][0]:+.2f} points. On the other sets it holds 0.")


def costs_wer():
    names = {"simulator": "random substitutions", "close spellings": "one-letter substitutions"}
    rows = {f"{names[variant]}, {100 * rate:.0f} %": [100 * x for x in (d.delta, d.low, d.high)] for variant, rate, *_, d in wer_table(load("costs"))}
    assert all(v[1] > 0 if n.startswith("random") else v[2] < 0 for n, v in rows.items())
    return {"columns": 1, "panels": [panel("CharCost minus ZeroOne", "intervals", WER_POINTS, {"cost": rows})]}, (7.5, 2.6), (
        "With random substitutions, CharCost has a higher WER than ZeroOne, and with one-letter substitutions a lower one. No 95 % interval holds 0.")


def frames():
    rows = [x for x in load("frames")["evaluation"] if x["sources"] == 3]
    panels = [panel(f"words of {1000 * m:.0f} ms (median)", "intervals", f"WER of FrameROVER minus ROVER, {POINTS}", {
        f"frame {f} s": {f"{1000 * x['noise']:.0f} ms": points(x["against"][f], 100) for x in rows if x["median"] == m} for f in rows[0]["against"]})
        for m in dict.fromkeys(x["median"] for x in rows)]
    assert not any(row["50 ms"][2] < 0 for p in panels for row in p["series"].values())
    better = [v[2] < 0 for p in panels for label, v in p["series"]["frame 0.02 s"].items() if label != "50 ms"]
    return {"columns": 3, "sharey": True, "panels": panels, "note": f"The y axis is the noise of the word boundaries. {OWN_X}"}, (10, 4), (
        f"With the default frame of 0.02 s and a noise of 20 ms or less, the 95 % interval of FrameROVER minus ROVER is below 0 in {sum(better)} of {len(better)} cells. "
        "With a noise of 50 ms, no interval is below 0.")


def _exact(excess: list[float]) -> float:
    return 100 * sum(e <= 0 for e in excess) / len(excess)


EXACT = "% of the inputs at the exact cost"


def anchors_costs():
    data = load("anchors")["gap_60"]
    series = {cost: {label: _exact(data[n][cost]) for n, label in (("letters", "26 letters"), ("words", "300 words"))} for cost in ("ZeroOne", "CharCost")}
    letters, words = ([row[label] for row in series.values()] for label in ("26 letters", "300 words"))
    return {"columns": 1, "panels": [panel("Anchored alignment with a gap of 300 words", "bars", EXACT, series, format=".0f")]}, (7, 2.6), (
        f"With 26 letters, the anchored cost equals the exact cost in {min(letters):.0f} to {max(letters):.0f} % of the inputs. With 300 words, it does in {min(words):.0f} to {max(words):.0f} %.")


def anchors_size():
    data = load("anchors")["alphabet_size"]["4_letters"]
    rows = {'"auto"' if n == "auto" else f"n = {n}": _exact(data[n]) for n in ("4", "6", "8", "10", "11", "auto")}
    assert list(rows.values()) == sorted(rows.values()) and rows['"auto"'] == 100
    return {"columns": 1, "panels": [panel("Anchor size on 4 letters", "bars", "% of the alignments that are optimal", {"anchor": rows}, format=".0f")]}, (7, 2.8), (
        f'On 4 letters, {rows["n = 4"]:.0f} % of the alignments are optimal with anchors of 4 tokens, and 100 % with anchor="auto".')


def anchors_limits():
    data = load("anchors")
    rows = {"one gap of 300 tokens": _exact(data["gap_200"]["letters"]["ZeroOne"]), "4 sources, 25 % noise": _exact(data["four_sources"]["letters"]["ZeroOne"])}
    gap, noise = rows.values()
    return {"columns": 1, "panels": [panel('anchor="auto" on 26 letters', "bars", EXACT, {"case": rows}, format=".0f")]}, (7, 1.9), (
        f"With a gap of 300 tokens, {gap:.0f} % of the inputs are at the exact cost. With 4 noisy sources and no such gap, {noise:.0f} % are.")


def main_comparisons():
    groups = {"Speech of Common Voice and CrowdSpeech": ("public", "crowd-lm"), "Simulated data": ("simulations",),
              "Tags, speaker labels, crowd labels and N-best lists": ("tags", "speakers", "crowd-labels", "nbest")}
    panels = []
    for title, studies in groups.items():
        rows = {n: points(r) for study in studies for n, r in load(study)["main_comparisons"].items()}
        panels.append(panel(title, "intervals", POINTS, {"class": rows}))
    below = sum(high < 0 for p in panels for _, _, high in p["series"]["class"].values())
    above = sum(low > 0 for p in panels for _, low, _ in p["series"]["class"].values())
    total = sum(len(p["series"]["class"]) for p in panels)
    return {"columns": 1, "panels": panels, "note": "Each panel has its own x scale."}, (9, 9), (
        f"Differences of the {total} main comparisons in points: {below} intervals are below 0, {above} are above 0, "
        "and the others touch or hold 0. The decision comes from the test and not from the interval.")


def _simulated(tables: dict, names, x: str) -> list[dict]:
    """One panel for each simulated table: the error rate of each system."""
    sim = load("simulations")["tables"]
    return [panel(title, "intervals", x, {"system": {
        n: [sim[t]["classes"][n][k] for k in ("error", "low", "high")] for n in names if n in sim[t]["classes"]}},
        zero=False) for t, title in tables.items()]


def _lowest(panels) -> str:
    return _and([f"{min(rows, key=lambda n: rows[n][0])} on {p['title']}" for p in panels
                 for rows in [p["series"]["system"]]])


def sim_characters():
    panels = _simulated({"words/independent": "single words, independent", "words/shared": "single words, shared",
                         "lines/independent": "lines, independent", "lines/shared": "lines, shared"},
                        ("CharVote", "WeightedCharVote", "CharROVER", "ISRIVote", "WeightedWordVote", "MajoritySelect"),
                        "character error rate, percent, 95 % interval, simulated")
    return {"columns": 2, "panels": panels}, (10, 6), f"Lowest character error rate by point value on simulated data: {_lowest(panels)}."


def sim_confidence():
    panels = _simulated({f"confidence/{s}": s for s in ("equal", "one good", "two noise")},
                        ("ROVER", "AvgConfidenceROVER", "MaxConfidenceROVER", "SCTKROVER", "SCTKROVER maxconfa",
                         "ConfidenceSelect"), "word error rate, percent, simulated")
    return {"columns": 3, "sharey": True, "panels": panels, "note": "Each panel has its own x scale."}, (10, 4), (
        f"Lowest word error rate by point value of the confidence classes on simulated data: {_lowest(panels)}.")


def sim_posterior():
    panels = _simulated({f"posterior/{s}/0.5": s for s in ("equal", "one good", "two noise")},
                        ("ConfusionNetworkCombination", "MaxPosteriorCombination", "best source"),
                        "word error rate, percent, simulated")
    return {"columns": 3, "sharey": True, "panels": panels, "note": "Each panel has its own x scale."}, (11, 3), (
        f"Lowest word error rate by point value with posteriors on simulated data, share 0.5: {_lowest(panels)}.")


def sim_labels():
    panels = []
    for t, names in (("intervals", ("DOVER", "IntervalVote")), ("speakers", ("DOVER", "MultiAnchorDOVER", "GlobalMappingDOVER")),
                     ("tags", ("PrecisionRecallROVER", "TagPairROVER", "WPDVROVER", "MemoryBasedROVER"))):
        panels += _simulated({t: t}, names, "error rate, percent, simulated")
    return {"columns": 3, "panels": panels, "note": "Each panel has its own x scale."}, (11, 3.2), (
        f"Lowest error rate by point value on simulated data: {_lowest(panels)}.")


def crowd_labels():
    study = load("crowd-labels")
    names = {n: n for n in study["classes"]}
    panels = _paired("crowd-labels", study["base"], "Wrong answers", names)
    error = {n: x["error"] for n, x in study["classes"].items()}
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 3.6), (
        f"Wrong answers on NetEaseCrowd: DawidSkeneROVER {error['DawidSkeneROVER']:.2f} %, OneCoinROVER with 3 labels "
        f"{error['OneCoinROVER(labels=3)']:.2f} %, and the mean worker {error['mean worker']:.2f} %.")


def nbest():
    names = {n: n for n in load("nbest")["classes"]}
    panels = _paired("nbest", "the first hypothesis", "Word error rate", names)
    error = {n: x["error"] for n, x in load("nbest")["classes"].items()}
    return {"columns": 2, "sharey": True, "panels": panels}, (10, 3.2), (
        f"Word error rate on N-best lists: the first hypothesis {error['the first hypothesis']:.2f} %, NBestROVER "
        f"{error['NBestROVER']:.2f} %, and the best hypothesis of each list {error['best hypothesis of the list']:.2f} %.")


def _guide(rates: list[float], votes: dict) -> dict:
    """WER in % on the last 100 of 200 invented commands: each source, then each vote. A vote gets the first 100 to fit."""
    said = example.commands(200, seed=1)
    sources = [example.mishear(said, rate, seed) for seed, rate in enumerate(rates)]
    items = list(zip(*sources))
    rows = {f"source {n}": texts[100:] for n, texts in enumerate(sources)}
    for name, vote in votes.items():
        rows[name] = [vote(items[:100], said[:100])(texts) for texts in items[100:]]
    return {name: round(100 * text_wer(said[100:], texts), 1) for name, texts in rows.items()}


def guide_weights():
    rows = _guide([0.35, 0.30, 0.25, 0.05], {
        "ROVER, one vote each": lambda items, said: ROVER(), "BayesROVER, learned": lambda items, said: BayesROVER().fit(items, said)})
    return {"columns": 1, "panels": [panel("Three weak sources and a good one", "bars", "WER, %", {"text": rows}, format=".1f")]}, (7, 2.8), (
        f"Word error rate: the good source alone {rows['source 3']} %, ROVER with one vote for each source "
        f"{rows['ROVER, one vote each']} %, and BayesROVER with learned accuracies {rows['BayesROVER, learned']} %.")


def guide_choosing():
    rows = _guide([0.10, 0.12, 0.15, 0.35, 0.40], {
        "vote of all five": lambda items, said: ROVER(), "vote of 0, 1 and 2": lambda items, said: lambda texts: ROVER()(texts[:3])})
    return {"columns": 1, "panels": [panel("Three good sources and two weak ones", "bars", "WER, %", {"text": rows}, format=".1f")]}, (7, 3), (
        f"Word error rate: the vote of the three good sources {rows['vote of 0, 1 and 2']} %, the vote of all five "
        f"{rows['vote of all five']} %, and source 0 alone {rows['source 0']} %.")


FIGURES = {f.__name__.replace("_", "-"): f for f in (
    benchmark, benchmark_best, benchmark_rover, benchmark_sources, benchmark_shared, benchmark_order, benchmark_bounds,
    shared_errors, shared_errors_overlap, shared_errors_classes, shared_errors_order, ties_share, ties_difference,
    cross_scoring, crowd_wer, crowd_difference, crowd_workers, crowd_prior, split_merge, class_aware, class_aware_benchmark,
    aligners_mixed, aligners_substitutions, cnc_cases, cnc_wer, iterative, g2p, llm, ocr_mean, ocr_seeds, fuzz, chars,
    consensus_mt_moderate, consensus_mt_hard, label_rover, label_stacked,
    irover_confidence, irover_noise, irover_slots, irover_unequal, irover_penalty, dover, doverlap, calibration_scores, calibration_vote,
    agreement, agreement_benchmark, costs_wer, frames, anchors_costs, anchors_size, anchors_limits,
    system_weights, crowd_lm, label_tags, speakers_ami,
    main_comparisons, sim_characters, sim_confidence, sim_posterior, sim_labels, crowd_labels, nbest, guide_weights, guide_choosing)}


if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        data, (width, height), alt = FIGURES[name]()
        save(str(ROOT / "docs" / "img" / name), draw, data, width=width, height=height)
        print(f"![{alt}](img/{name}.png)")
