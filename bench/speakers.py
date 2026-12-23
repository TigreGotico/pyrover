"""DOVER, MultiAnchorDOVER and GlobalMappingDOVER on three diarization outputs for the AMI test set.

Run: python bench/speakers.py --data DIR --work DIR [--jobs 2] [--out docs/data/speakers.json]
     python bench/speakers.py --dry      the same steps on invented data, in a temporary folder
The script gets four RTTM files (2.6 MB) from egs/ami of https://github.com/desh2608/dover-lap (MIT) into the data
folder. The three classes refuse overlapping speakers, so `drop_overlap` keeps one label in each overlap of an output.
DOVERLap takes the outputs as they are. The score is `interval_error` against the full reference. The group of the
bootstrap and of the sign-flip test is the meeting. The main comparisons are MultiAnchorDOVER and GlobalMappingDOVER
against DOVER. The best source is the one with the lowest error in the README of dover-lap, so its choice has seen the
test set.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from multiprocessing import get_context
from pathlib import Path

from pyrover.intervals import DOVER, DOVERLap, GlobalMappingDOVER, Interval, Labelling, MultiAnchorDOVER, interval_error
from pyrover.io import read_rttm

import download
import main_comparisons
from results import code_digest, resume, write_whole
from significance import ALPHA, B, SEED, rows

_RAW = "https://raw.githubusercontent.com/desh2608/dover-lap/0166e2df83bc1cc32cd81fa278cc728276ca396a/egs/ami/"
FILES = {
    name: (_RAW + name, size, f"git:{sha}")
    for name, size, sha in (
        ("ref_rttm_test", 595454, "97bf4a485ae4c559107f9d769f61843503356071"),
        ("rttm_test_vb", 1143291, "e556036bab6a567d0f9e57f85172f1268ba21370"),
        ("rttm_test_sc", 468484, "4458700f33c73b8a6e7b6a710b048cf2ba5afbba"),
        ("rttm_test_rpn", 397811, "b10d7c9765d5b942411e7ed9597c168100a342d5"),
    )
}
SOURCES = {"VB": "rttm_test_vb", "SC": "rttm_test_sc", "RPN": "rttm_test_rpn"}  # the order of the README, best first
MEETINGS = 16
# the diarization error rates of the README of dover-lap, in percent
PUBLISHED = {"VB": 21.50, "SC": 23.56, "RPN": 25.43, "DOVERLap": 19.86}
TOLERANCE = 0.01  # percent points between our error of a source and the published one
CLASSES = {"DOVER": DOVER, "MultiAnchorDOVER": MultiAnchorDOVER, "GlobalMappingDOVER": GlobalMappingDOVER}
MAIN = ("MultiAnchorDOVER", "GlobalMappingDOVER")
ONE = " one label"  # a source with one label in each overlap, as the three classes take it
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "speakers.json"


def union(intervals) -> Labelling:
    """A labelling with overlap. Intervals of one speaker that overlap become one."""
    out: list[Interval] = []
    for i in sorted(intervals, key=lambda i: (str(i.label), i.start, i.end)):
        if out and out[-1].label == i.label and i.start < out[-1].end:
            out[-1] = Interval(out[-1].start, max(out[-1].end, i.end), i.label)
        else:
            out.append(i)
    return Labelling.of(out, overlap=True)


def drop_overlap(source: Labelling) -> Labelling:
    """In each stretch with two or more labels keep the label with the longest total time in the source (first label
    on a tie)."""
    total, first = {}, {}
    for i in source.intervals:
        total[i.label] = total.get(i.label, 0) + i.end - i.start
        first.setdefault(i.label, len(first))
    cuts = sorted({b for i in source.intervals for b in (i.start, i.end)})
    rows = []
    for lo, hi in zip(cuts, cuts[1:]):
        active = [i.label for i in source.intervals if i.start <= lo and hi <= i.end]
        if active:
            keep = min(active, key=lambda x: (-total[x], first[x]))
            if rows and rows[-1][2] == keep and rows[-1][1] == lo:
                rows[-1] = (rows[-1][0], hi, keep)
            else:
                rows.append((lo, hi, keep))
    return Labelling.of(rows)


def read(folder: Path, meetings: int = MEETINGS) -> tuple[dict, dict]:
    """The reference and the sources of each meeting: {meeting: Labelling}, {meeting: {source: Labelling}}. Each of
    the four files must hold the same `meetings` meetings."""
    files = {name: read_rttm(folder / file) for name, file in {"reference": "ref_rttm_test", **SOURCES}.items()}
    names = sorted(files["reference"])
    for name, content in files.items():
        if sorted(content) != names or len(names) != meetings:
            raise SystemExit(f"{name}: {len(content)} meetings, expected the same {meetings} in each file")
    reference = {m: union(files["reference"][m]) for m in names}
    return reference, {m: {s: union(files[s][m]) for s in SOURCES} for m in names}


def error(reference, hypothesis) -> tuple[float, float]:
    """(reference seconds, error seconds)."""
    e = interval_error(reference, hypothesis)
    return e.reference_time, e.missed + e.false_alarm + e.confusion


def check_published(sums: dict[str, list]) -> dict[str, float]:
    """The error of each source over all meetings, which must be the published one."""
    got = {name: 100 * sum(e for _, e in c) / sum(n for n, _ in c) for name, c in sums.items()}
    wrong = {name: round(value, 3) for name, value in got.items() if abs(value - PUBLISHED[name]) > TOLERANCE}
    if wrong:
        raise SystemExit(f"the errors of the sources are not the published ones: {wrong}, published "
                         f"{ {name: PUBLISHED[name] for name in wrong} }")
    return got


_DATA: tuple = ()  # the reference and the sources, shared by the forked processes


def meeting(name: str) -> dict[str, tuple[float, float]]:
    reference, sources = _DATA[0][name], _DATA[1][name]
    given = [sources[s] for s in SOURCES]
    reduced = [drop_overlap(s) for s in given]
    out = {s + ONE: error(reference, r) for s, r in zip(SOURCES, reduced)}
    for label, cls in CLASSES.items():
        out[label] = error(reference, cls().combine(reduced).intervals)
    out["DOVERLap"] = error(reference, union(DOVERLap().combine(given).intervals))
    return out


def execute(folder: Path, work: Path, out: Path, jobs: int, meetings: int = MEETINGS) -> dict:
    global _DATA
    _DATA = reference, sources = read(folder, meetings)
    names = sorted(reference)
    print(f"{len(names)} meetings", flush=True)
    single = {s: [error(reference[m], sources[m][s]) for m in names] for s in SOURCES}
    published = check_published(single)
    print("  sources as published: " + ", ".join(f"{s} {v:.2f}" for s, v in published.items()), flush=True)

    key = [code_digest(__file__), *(download.md5(folder / name) for name in FILES)]
    done = resume(work / "speakers", key, meeting, names, jobs, get_context("fork"))
    seconds = single | {name: [r[name] for r in done] for name in done[0]}
    # the bootstrap takes integers: milliseconds, the step of the times in the files
    counts = {name: [(round(1000 * n), round(1000 * e)) for n, e in c] for name, c in seconds.items()}
    classes, main = rows(counts, "DOVER", "VB", MAIN)
    result = {
        "B": B, "alpha": ALPHA, "seed": SEED, "group_unit": "meeting", "groups": len(names), "base": "DOVER",
        "single": "VB", "reference_ms": sum(n for n, _ in counts["DOVER"]), "published": PUBLISHED,
        "classes": classes, "main_comparisons": main,
    }
    write_whole(out, json.dumps(result, indent=1) + "\n")
    for name, r in classes.items():
        print(f"  {name}: error {r['error']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")
    print(f"DOVERLap: {classes['DOVERLap']['error']:.2f}, published for dover-lap {PUBLISHED['DOVERLap']:.2f}")
    for name, r in main.items():
        print(f"main comparison {name} against {r['against']}: {r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], "
              f"p {r['p']:.6f}")
    return result


def invent(folder: Path, meetings: int = MEETINGS) -> None:
    """Four RTTM files. In each meeting three speakers talk for 100 s each and a fourth inside the first turn. Each
    source has the label of another speaker for a known part of one turn, so that its error is the published one."""
    def line(m, start, end, who):
        return f"SPEAKER m{m:02} 1 {start:.3f} {end - start:.3f} <NA> <NA> {who} <NA> <NA>\n"

    turns = [(0, 100, "A"), (100, 200, "B"), (200, 300, "C")]
    inside = (40, 50, "D")
    for name, file in {"reference": "ref_rttm_test", **SOURCES}.items():
        lines = []
        for m in range(meetings):
            if name == "reference":
                lines += [line(m, *t) for t in [*turns, inside]]
                continue
            # 310 s of speech: each source misses the 10 s of D, and the rest of its error is a label E at its
            # own place in each of the three turns, too short for the map to take it for the speaker
            wrong = round((PUBLISHED[name] * 3.1 - 10) / 3, 3)
            at = (0, 50, 75)[list(SOURCES).index(name)]
            for start, end, who in turns:
                cuts = [(start, start + at, who), (start + at, start + at + wrong, "E"), (start + at + wrong, end, who)]
                lines += [line(m, a, b, label) for a, b, label in cuts if a < b]
        (folder / file).write_text("".join(lines), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="the folder for the four files")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry", action="store_true", help="invented data in a temporary folder")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            invent(root)
            execute(root, root / "work", root / "out" / "speakers.json", args.jobs)
            print(main_comparisons.report(main_comparisons.collect(root / "out")))
        return
    if not (args.data and args.work):
        ap.error("--data and --work are needed")
    download.fetch(args.data, FILES)
    execute(args.data, args.work, args.out, args.jobs)


if __name__ == "__main__":
    main()
