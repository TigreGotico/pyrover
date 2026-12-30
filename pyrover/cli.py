"""The `pyrover` command: combine, score, inspect and diagnose outputs that are in files."""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import difflib
import inspect
import io
import json
import math
import os
import re
import shlex
import signal
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

from pyrover import tune
from pyrover.algorithms import FAMILIES, NEEDS, Algorithm, catalogue
from pyrover.bootstrap import bootstrap_wer
from pyrover.diagnostics import agreement, error_overlap
from pyrover.io import _read_text, read_ctm, read_segments, write_ctm
from pyrover.metrics import EditCounts, edit_counts
from pyrover.rover import _NotThatObject
from pyrover.selection import NO_NETWORK
from pyrover.tokens import Hypothesis
from pyrover.version import VERSION_STR
from pyrover.voting import _MissingConfidence

__all__ = ["accepted_classes", "fit_classes", "main"]

# The needs that a file of each format can meet.
GIVEN = {"text": frozenset(), "segments": frozenset(), "ctm": frozenset({"confidences", "times"})}
FORMATS = tuple(GIVEN)
# The endings of file names that are not text, with the format that reads them.
_ENDINGS = {".ctm": "ctm", ".rttm": None, ".stm": None}
_EMPTY = Hypothesis(())
_LINE_FEED = re.compile("\n")
_NUMBER = re.compile(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


class CliError(Exception):
    """A user error: bad file, unequal items, unknown class."""


def _warn(message: str) -> None:
    print("pyrover: warning: " + " ".join(message.split()), file=sys.stderr)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"pyrover: error: {message}", file=sys.stderr)
        raise SystemExit(2)

    def parse_known_args(self, args=None, namespace=None):
        """Every argument must be known. The parser of a subcommand knows the options that a wrong one can mean."""
        namespace, extra = super().parse_known_args(args, namespace)
        if extra:
            options = [e.partition("=")[0] for e in extra if e.startswith("--")]
            close = [m for o in options for m in difflib.get_close_matches(o, self._option_string_actions, 1)]
            hint = f" (did you mean {', '.join(close)}?)" if close else ""
            self.error(f"unrecognized arguments: {' '.join(extra)}{hint}")
        return namespace, extra


def _classes_that_miss(missing: set[str], fmt: str) -> dict[str, Algorithm]:
    return {name: a for name, a in catalogue().items() if a.needs - GIVEN[fmt] == missing and (a.writes_ctm or fmt != "ctm")}


def fit_classes(fmt: str = "text") -> dict[str, Algorithm]:
    """The classes that `tune` fits on the training part: they need a fit with references, and nothing else that the format lacks."""
    return _classes_that_miss({"fit"}, fmt)


def accepted_classes(fmt: str = "text") -> dict[str, Algorithm]:
    """The classes that `combine` can use with the format."""
    return _classes_that_miss(set(), fmt)


def _inspected_classes(fmt: str) -> dict[str, Algorithm]:
    return {name: a for name, a in accepted_classes(fmt).items() if not issubclass(a.cls, NO_NETWORK)}


def _refusal(name: str, fmt: str, allowed: Iterable[str]) -> CliError:
    """The error for a class that is not in `allowed`: its needs in plain words."""
    classes = catalogue()
    if name not in classes:
        known = {n.lower(): n for n in classes}
        close = difflib.get_close_matches(name.lower(), known, 1)
        reason = f"unknown class {name}" + (f" (did you mean {known[close[0]]}?)" if close else "")
    elif (missing := classes[name].needs - GIVEN[fmt]) - {"fit"} or name in fit_classes(fmt):
        needs = " and ".join(words for need, words in NEEDS.items() if need in missing)
        if missing <= GIVEN["ctm"]:
            advice = "use --format ctm, with a file that has them"
        else:
            advice = "pyrover tune runs it, or use it from Python" if missing == {"fit"} else "use it from Python"
        reason = f"class {name} needs {needs}: {advice}"
    else:
        reason = f"class {name} cannot write {fmt}: the space between two words is a token of its output"
    return CliError(f"{reason}; accepted classes for {fmt}: {', '.join(allowed)}")


# Parameters that take a Python object, which `--param` cannot give.
_OBJECTS = {
    "aligner", "base", "classifier", "cost", "detokenizer", "distance", "features", "gaps", "key", "log_prior", "normalizer",
    "policies", "qualities", "rover", "select", "tokenizer", "voter",
}


def _accepted(cls) -> tuple[set[str], list[str]]:
    """The keyword names of `cls` and of the classes that it passes `**kwargs` to, and those that `--param` can set."""
    defaults: dict = {}
    for klass in cls.__mro__:
        if "__init__" not in vars(klass):
            continue
        parameters = list(inspect.signature(klass.__init__).parameters.values())[1:]
        for p in parameters:
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name != "rover_kwargs":
                defaults.setdefault(p.name, p.default)
        # A base class can take the keywords of its subclass as one dict, `rover_kwargs`, and pass them on.
        if not any(p.kind == p.VAR_KEYWORD or p.name == "rover_kwargs" for p in parameters):
            break

    def refused(name: str, default) -> bool:
        if default is inspect.Parameter.empty:
            return False
        try:
            cls()
        except (TypeError, ValueError):  # a required parameter: no probe
            return False
        try:
            cls(**{name: default})
        except (TypeError, ValueError):
            return True
        return False

    return set(defaults), [n for n, d in defaults.items() if n not in _OBJECTS and not refused(n, d)]


def _build(name: str, params: dict, given: str):
    """The class with the parameters of an option; `given` is the option as the user wrote it."""
    objects = [p for p, value in params.items() if p in _OBJECTS and isinstance(value, str)]
    try:
        engine = catalogue()[name].cls(**params)
    except (TypeError, AttributeError) as e:
        if "unexpected keyword argument" in str(e):
            names, settable = _accepted(catalogue()[name].cls)
            if wrong := [p for p in params if p not in names]:
                close = [m for p in wrong for m in difflib.get_close_matches(p, settable, 1)]
                hint = f" (did you mean {', '.join(close)}?)" if close else ""
                has = f"it has: {', '.join(settable)}" if settable else "it has no parameter that --param or --grid can set"
                raise CliError(f"class {name} has no parameter {', '.join(wrong)}{hint}; {has}") from None
            raise CliError(f"class {name} does not take the parameters {', '.join(params)} ({e})") from None
        # an object parameter given as a text gets the message below, not the one of the class
        if not (objects and isinstance(e, (AttributeError, _NotThatObject))):
            raise CliError(f"class {name} refused {given}: {e}") from None
    if objects:
        raise CliError(f"{', '.join(objects)} of class {name} needs a Python object, which --param and --grid cannot give: use the class from Python")
    return engine


@contextlib.contextmanager
def _blame(name: str, params: dict, given: str, names: list[str], paths: list[str]):
    """A run of the class: with parameters of the user, an error of a wrong type is a user error, else a defect of pyrover.
    `names` and `paths` are those of the systems."""
    try:
        yield
    except _MissingConfidence as e:
        path = paths[names.index(e.name)]
        raise CliError(
            f"{path} (system {e.name!r}) has a word without confidence: give a value for such words with --param default_conf=VALUE"
        ) from None
    except (TypeError, AttributeError) as e:
        if not params:
            raise
        raise CliError(f"class {name} failed with {given}: {e}") from None


def _lines(path: str) -> list[str]:
    lines = _read_text(path, line_end=_LINE_FEED).split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _text_item(line: str) -> Hypothesis:
    """The words of one line. `meta` marks a line with the tab fields of a segment record."""
    hyp = Hypothesis.of(line)
    fields = line.split("\t")
    if len(fields) >= 4 and all(map(_NUMBER.fullmatch, fields[1:3])):
        return dataclasses.replace(hyp, meta={"segment_line": True})
    return hyp


def _read(path: str, fmt: str) -> dict:
    if fmt == "text":
        return {i: _text_item(line) for i, line in enumerate(_lines(path), 1)}
    return read_segments(path) if fmt == "segments" else read_ctm(path)


def _read_keyed(path: str, fmt: str) -> dict:
    """A reference in lines of a key and its words. The key has the form of `_label`."""
    sep, form = (":", "waveform:channel") if fmt == "ctm" else ("@", "name@start")
    items: dict = {}
    for number, line in enumerate(_lines(path), 1):
        fields = line.split(maxsplit=1)
        if not fields:
            continue
        name, found, rest = fields[0].rpartition(sep)
        try:
            if not found:
                raise ValueError
            key = (name, rest if fmt == "ctm" else float(rest))
            if fmt == "segments" and not math.isfinite(key[1]):
                raise ValueError
        except ValueError:
            raise CliError(f"{path}, line {number}: the line must start with the key of an item, {form}, got {fields[0]!r}") from None
        if key in items:
            raise CliError(f"{path}, line {number}: repeated key {fields[0]!r}")
        items[key] = Hypothesis.of(fields[1] if len(fields) > 1 else "")
    return items


def _by_position(paths: list[str], files: list[dict], fmt: str) -> dict:
    """The lines of the text reference `files[0]`, each with the key of one item, in the sorted order of the keys."""
    keys = sorted({k for f in files[1:] for k in f})
    if len(files[0]) != len(keys):
        more = len(files[0]) - len(keys)
        hint = f"; the last line of {paths[0]} is blank: if it is not an item, remove it" if more == 1 and not files[0][len(files[0])].tokens else ""
        if more > 0 and fmt == "ctm":
            hint += "; an item that is empty in every ctm file has no record, and is not counted"
        raise CliError(
            f"the reference {paths[0]} has {len(files[0])} lines, and the files {', '.join(paths[1:])} have {len(keys)} items: "
            f"a text reference needs one line for each item{hint}; --reference-format keyed names each item"
        )
    if unsorted := [p for p, f in zip(paths[1:], files[1:]) if list(f) != sorted(f)]:
        _warn(
            f"the items of {', '.join(unsorted)} are not in the sorted order of their keys, and line N of {paths[0]} "
            f"is the reference of item N in the sorted order (line 1: {_label(keys[0], fmt)}); --reference-format keyed names each item"
        )
    return dict(zip(keys, files[0].values()))


def _label(key, fmt: str) -> str:
    if fmt == "text":
        return str(key)
    return f"{key[0]}@{key[1]!r}" if fmt == "segments" else f"{key[0]}:{key[1]}"


def _looks_like_ctm(files: list[dict]) -> bool:
    """Every line of the text files has the fields of a CTM record: 5 or 6, with numbers as the times and the confidence."""
    lines = (_values(h) for f in files for h in f.values())
    return any(files) and all(len(w) in (5, 6) and all(map(_NUMBER.fullmatch, w[2:4] + w[5:])) for w in lines)


def _looks_like_segments(files: list[dict]) -> bool:
    """Every line of the text files that has words is a segment record."""
    lines = [h for f in files for h in f.values() if h.tokens]
    return bool(lines) and all(h.meta for h in lines)


def _other_format(paths: list[str], files: list[dict]) -> tuple[str, str]:
    """The end of an error and a warning for text files in another format, else two empty strings.

    That is when every line of every file is a record, or of one file while another file has no record line."""
    for looks_like, record, fmt, holds, holds_one in (
        (_looks_like_ctm, "CTM", "ctm", "are CTM", "is CTM"),
        (_looks_like_segments, "segment", "segments", "hold segments", "holds segments"),
    ):
        alike = [p for p, f in zip(paths, files) if looks_like([f])]
        every = len(alike) == len(files)
        if not alike or not (every or any(not any(looks_like([{0: h}]) for h in f.values()) for f in files)):
            continue
        if every:
            return (
                f"; the lines look like {record} records: if they are, use --format {fmt}",
                f"every line of the files looks like a {record} record, and the format is text: "
                f"if the files {holds}, use --format {fmt}",
            )
        advice = f"if it {holds_one}, give every file as {fmt} and use --format {fmt}"
        return (
            f"; the lines of {', '.join(alike)} look like {record} records: {advice}",
            f"every line of {', '.join(alike)} looks like a {record} record, and the format is text: {advice}",
        )
    return "", ""


def _inputs(args) -> list[str]:
    """The files that `--format` applies to."""
    given = vars(args)
    return [*given.get("files", ()), *(given[name] for name in ("ref", "hyp") if given.get(name))]


def _default_format(paths: list[str]) -> str:
    """The format of a run without `--format` is text, and a name with the ending of another format is an error."""
    for path in paths:
        ending = Path(path).suffix.lower()
        if ending in _ENDINGS:
            reader = f"--format {_ENDINGS[ending]}" if _ENDINGS[ending] else "a format that pyrover reads here (text, segments or ctm)"
            raise CliError(
                f"{path} has the ending {ending}, and without --format every file is read as text: "
                f"give {reader}, or --format text if each line is one item"
            )
    return "text"


def _refuse_input_as_output(output: str, paths: list[str]) -> None:
    if os.path.isfile(output):  # not a device
        for path in paths:
            if os.path.exists(path) and os.path.samefile(output, path):
                raise CliError(f"--output {output} is the input file {path}: give another path")


def _warn_unmatched(paths: list[str], files: list[dict], fmt: str) -> None:
    """One warning when more than half of the items of a file are in no other file."""
    count = collections.Counter(k for f in files for k in f)
    alone = [sorted(k for k in f if count[k] == 1) for f in files]
    if not any(2 * len(a) > len(f) for a, f in zip(alone, files)):
        return
    parts = [
        f"{p} {len(a)} of {len(f)} (a key: {_label((a or sorted(f))[0], fmt)!r})"
        for p, a, f in zip(paths, alone, files)
    ]
    _warn(
        f"{sum(map(len, alone))} of {len(count)} items are in one file only, and every other system has an empty output there: "
        + "; ".join(parts)
    )


def _warn_twice(paths: list[str]) -> None:
    first: dict[str, str] = {}
    for path in paths:
        real = os.path.realpath(path)
        if real in first:
            _warn(f"{first[real]} and {path} are one file, so that system votes twice; to weigh a system, use combine --weights")
        else:
            first[real] = path


def _load(paths: list[str], fmt: str, names: list[str], *, reference: bool = False, ref_format: str | None = None) -> list[tuple]:
    """`[(key, [Hypothesis for each path])]`. With `reference`, `paths[0]` is the reference and sets the items.
    `ref_format` is the value of `--reference-format`."""
    if ref_format == "keyed" and fmt == "text":
        raise CliError("--reference-format keyed needs --format segments or ctm: the key of a text item is its line number")
    files = []
    for i, p in enumerate(paths):
        form = ref_format or fmt if reference and i == 0 else fmt
        try:
            files.append(_read_keyed(p, fmt) if form == "keyed" else _read(p, form))
        except ValueError as e:
            if not (reference and i == 0 and form == fmt != "text" and "fields" in str(e)):
                raise
            raise CliError(
                f"{e}; without --reference-format the reference is read as {fmt} too: "
                f"for a reference in text lines, give --reference-format text or keyed"
            ) from None
    if reference and ref_format == "text" and fmt != "text":
        files[0] = _by_position(paths, files, fmt)
    if fmt == "text":
        if len({len(f) for f in files}) > 1:
            hint = _other_format(paths, files)[0]
            longest = max(map(len, files))
            blank = [p for p, f in zip(paths, files) if len(f) == longest and not f[longest].tokens]
            if not hint and longest - min(map(len, files)) == 1 and len(blank) == sum(len(f) == longest for f in files):
                hint = f"; the last line of {', '.join(blank)} is blank: if it is not an item, remove it"
            raise CliError("the files have unequal numbers of lines: " + ", ".join(f"{p} has {len(f)}" for p, f in zip(paths, files)) + hint)
        if warning := _other_format(paths, files)[1]:
            _warn(warning)
    elif reference:
        for p, f in zip(paths[1:], files[1:]):
            extra = sorted(set(f) - set(files[0]))
            if extra:
                raise CliError(f"{p}: item {_label(extra[0], fmt)} is not in the reference {paths[0]}")
    if fmt != "text" and (empty := [p for p, f in zip(paths, files) if not f]):
        _warn(f"no items in {', '.join(empty)}: every item is empty there")
    filled = [(p, f) for p, f in zip(paths[reference:], files[reference:]) if f]
    if fmt != "text" and len(filled) > 1:
        _warn_unmatched(*zip(*filled), fmt)
    keys = sorted(files[0]) if reference else sorted({k for f in files for k in f})
    return [(k, [dataclasses.replace(f.get(k, _EMPTY), source=n) for f, n in zip(files, names)]) for k in keys]


def _unique_names(paths: list[str]) -> list[str]:
    """The file stems. Files with one name get their paths instead, and a path given again gets `#2`, `#3`."""
    names = [Path(p).stem for p in paths]
    while True:
        longer = [p if names.count(n) > 1 else n for p, n in zip(paths, names)]
        if longer == names:
            break
        names = longer
    unique: list[str] = []
    for name in names:
        candidate, k = name, 2
        while candidate in unique:
            candidate, k = f"{name}#{k}", k + 1
        unique.append(candidate)
    return unique


def _names(args, paths: list[str]) -> list[str]:
    if args.name is not None:
        option, names, given = "--name", args.name, ", ".join(map(repr, args.name))
    elif args.names is not None:
        option, names, given = "--names", args.names.split(","), repr(args.names)
    else:
        return _unique_names(paths)
    if len(names) != len(paths):
        hint = "; when a name holds a comma, use --name once for each file" if option == "--names" and len(names) > len(paths) else ""
        raise CliError(f"{option} gives {len(names)} names for {len(paths)} files{hint}")
    if "" in names or len(set(names)) != len(names):
        raise CliError(f"{option} must give each system a different name that is not empty, got {given}")
    return names


def _name_options(p, default: str = "") -> None:
    group = p.add_mutually_exclusive_group()
    group.add_argument("--names", help="names of the systems, separated by commas" + default)
    group.add_argument("--name", action="append", help="the name of one system, which can hold a comma; repeat once for each file, in the order of the files")


def _weights(text: str | None, n: int) -> list[float] | None:
    if text is None:
        return None
    try:
        weights = [float(w) for w in text.split(",")]
    except ValueError:
        raise CliError(f"--weights must be numbers separated by commas, got {text!r}") from None
    if len(weights) != n:
        raise CliError(f"--weights gives {len(weights)} weights for {n} files")
    if not all(math.isfinite(w) and w > 0 for w in weights):
        raise CliError(f"--weights must be finite and greater than 0, got {text!r}")
    return weights


def _table(rows: list[list[str]]) -> str:
    """Columns aligned; the first column to the left, the others to the right."""
    widths = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) if j == 0 else c.rjust(w) for j, (c, w) in enumerate(zip(r, widths))) for r in rows)


def _ratio(x: float | None, digits: int = 4) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _values(h: Hypothesis) -> list:
    return [t.value for t in h.tokens]


def _engine(args, allowed: dict[str, Algorithm], names: list[str]) -> tuple:
    """The class with the parameters of `--param`, and the `_blame` for its runs."""
    if args.cls not in allowed:
        raise _refusal(args.cls, args.format, allowed)
    params = _given_params(args.param)
    given = "the --param values " + ", ".join(args.param or [])
    return _build(args.cls, params, given), _blame(args.cls, params, given, names, args.files)


def _combine(args) -> str:
    names = _names(args, args.files)
    rover, blame = _engine(args, accepted_classes(args.format), names)
    weights = _weights(args.weights, len(args.files))
    if weights is not None and "weights" in _given_params(args.param):
        raise CliError("give the weights once: --weights or --param weights=")
    if weights is not None and not catalogue()[args.cls].takes_weights:
        raise CliError(f"class {args.cls} takes no --weights")
    items = _load(args.files, args.format, names)
    _warn_twice(args.files)
    with blame:
        results = [rover.combine(hyps, weights) for _, hyps in items]
        texts = [] if args.format == "ctm" else [r.text for r in results]
    if args.format == "text":
        return "".join(text + "\n" for text in texts)
    if args.format == "segments":
        lines = []
        for ((name, start), hyps), text in zip(items, texts):
            end = max(h.meta["end"] for h in hyps if h.meta)
            lines.append(f"{name}\t{start!r}\t{end!r}\t{text}\n")
        return "".join(lines)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "out.ctm"
        write_ctm(path, {key: r.tokens for (key, _), r in zip(items, results)})
        text = path.read_text(encoding="utf-8")
    _warn_time_order(text, args.output or "the output", args.cls)
    return text


def _warn_time_order(text: str, output: str, name: str) -> None:
    """One warning for the first record that begins before the record above it: `read_ctm` refuses such a file."""
    last: dict[tuple[str, str], str] = {}
    for number, line in enumerate(text.split("\n")[:-1], 1):
        waveform, channel, begin, _ = line.split(" ", 3)
        before = last.get((waveform, channel), begin)
        if float(begin) < float(before):
            advice = "" if name == "TimeROVER" else "; --class TimeROVER keeps the time order more often"
            _warn(
                f"{output}, line {number}: begin time {begin} is before {before}, the begin time of the previous record, "
                f"and a CTM reader can refuse that: the times of the files cross{advice}"
            )
            return
        last[waveform, channel] = begin


def _interval(args, items: list, counts: list[EditCounts]) -> str:
    """The bootstrap interval of the WER, with one segment for each group."""
    segments: dict = {}
    for group, c in zip(_groups(args, [key for key, _ in items]), counts):
        n, e = segments.get(group, (0, 0))
        segments[group] = (n + c.reference_length, e + c.errors)
    if len(segments) < 2:
        raise CliError("--interval needs at least 2 groups")
    got = bootstrap_wer(list(segments.values()))
    level = f"{100 * (1 - 2 * got.alpha):g} % interval"
    return _table([[f"{level}, low (%)", _percent(got.low)], [f"{level}, high (%)", _percent(got.high)], ["groups", str(got.segments)]])


def _score(args) -> str:
    if args.groups and not args.interval:
        raise CliError("--groups needs --interval")
    names = ["reference", "hypothesis"]
    items = _load([args.ref, args.hyp], args.format, names, reference=True, ref_format=args.reference_format)
    rows = [(_label(key, args.format), edit_counts(_values(r), _values(h), lower=args.lower)) for key, (r, h) in items]
    total = sum((c for _, c in rows), EditCounts(0, 0, 0, 0))
    interval = "\n" + _interval(args, items, [c for _, c in rows]) + "\n" if args.interval else ""

    def cells(c: EditCounts) -> list[str]:
        return [str(c.hits), str(c.substitutions), str(c.deletions), str(c.insertions), str(c.reference_length), f"{c.wer * 100:.2f}"]

    if args.per_item:
        head = ["item", "hits", "sub", "del", "ins", "words", "WER%"]
        return _table([head] + [[label] + cells(c) for label, c in rows] + [["total"] + cells(total)]) + "\n" + interval
    labels = ["hits", "substitutions", "deletions", "insertions", "reference words", "WER (%)"]
    return _table([[label, v] for label, v in zip(labels, cells(total))]) + "\n" + interval


def _inspect(args) -> str:
    allowed = _inspected_classes(args.format)
    if args.cls in catalogue() and issubclass(catalogue()[args.cls].cls, NO_NETWORK):
        raise CliError(f"class {args.cls} makes no network to inspect; accepted classes for {args.format}: {', '.join(allowed)}")
    names = _names(args, args.files)
    rover, blame = _engine(args, allowed, names)
    items = {_label(k, args.format): hyps for k, hyps in _load(args.files, args.format, names)}
    _warn_twice(args.files)
    if args.item not in items:
        close = [k for k in items if k.startswith(args.item)][:3] or difflib.get_close_matches(args.item, items, 3)
        keys = f"the nearest keys are {', '.join(close)}" if close else f"the first keys are {', '.join(list(items)[:3])}"
        raise CliError(f"no item {args.item!r} in the files; " + (keys if items else "they have no items"))
    with blame:
        result = rover.combine(items[args.item])
    lines = [result.network.pretty()]
    for d in result.decisions:
        word = " ".join(str(t.value) for t in d.tokens) or "*"
        flags = ",".join(sorted(d.flags)) or "-"
        lines.append(f"slot {d.index}: {word}  score {d.score:g}  flags {flags}")
    return "\n".join(lines) + "\n"


def _diagnose(args) -> str:
    if len(args.files) < 2:
        raise CliError("diagnose needs at least 2 files")
    names = _names(args, args.files)
    if args.reference_format and not args.ref:
        raise CliError("--reference-format needs --ref")
    if args.ref:
        items = _load([args.ref] + args.files, args.format, ["reference"] + names, reference=True, ref_format=args.reference_format)
        references = [hyps[0] for _, hyps in items]
        sources = [hyps[1:] for _, hyps in items]
    else:
        sources = [hyps for _, hyps in _load(args.files, args.format, names)]
    rows = [["a", "b", "hits", "tokens a", "tokens b", "agreement"]]
    rows += [[p.names[0], p.names[1], str(p.hits), str(p.tokens_a), str(p.tokens_b), _ratio(p.agreement)] for p in agreement(sources)]
    out = _table(rows) + "\n"
    if args.ref:
        rows = [["a", "b", "words", "wrong a", "wrong b", "both", "same", "a only", "b only", "same share", "joint ratio"]]
        for p in error_overlap(references, sources):
            rows.append([
                p.names[0], p.names[1], str(p.words), str(p.wrong_a), str(p.wrong_b), str(p.both), str(p.same),
                str(p.a_only), str(p.b_only), _ratio(p.same_share), _ratio(p.joint_ratio),
            ])
        out += "\n" + _table(rows) + "\n"
    return out


class _TextWords:
    """A class scored on the words of its output text, which for a vote on characters are not its tokens.

    A word of a file holds no space, so the text of a vote on words splits into its tokens again."""

    def __init__(self, engine):
        self.engine = engine

    def fit(self, sources, references):
        self.engine.fit(sources, references)

    def combine(self, sources):
        return SimpleNamespace(values=[w for w in self.engine.combine(sources).text.split(" ") if w])


def _tune_class(name: str, fmt: str) -> bool:
    """Whether `tune` fits the class on the training part."""
    accepted, fitted = accepted_classes(fmt), fit_classes(fmt)
    if name not in accepted and name not in fitted:
        raise _refusal(name, fmt, [*accepted, *fitted])
    return name in fitted


def _ks(text: str | None) -> list[int] | None:
    if text is None:
        return None
    try:
        return [int(k) for k in text.split(",")]
    except ValueError:
        raise CliError(f"--ks must be integers separated by commas, got {text!r}") from None


def _json_or_text(value: str):
    try:
        return json.loads(value)
    except ValueError:
        return value


def _given_params(specs: list[str] | None) -> dict:
    params: dict = {}
    for spec in specs or []:
        name, _, value = spec.partition("=")
        if not name or not value:
            raise CliError(f"--param must be NAME=VALUE, got {spec!r}")
        if name in params:
            raise CliError(f"--param {name} is given twice")
        params[name] = _json_or_text(value)
    return params


def _grid(specs: list[str] | None) -> dict[str, list]:
    grid: dict[str, list] = {}
    for spec in specs or []:
        name, eq, values = spec.partition("=")
        if not eq or not name:
            raise CliError(f"--grid must be NAME=V1,V2,..., got {spec!r}")
        if not values:
            raise CliError(f"--grid {name} has no values")
        if name in grid:
            raise CliError(f"--grid {name} is given twice")
        grid[name] = [_json_or_text(v) for v in values.split(",")]
    return grid


def _groups(args, keys: list) -> list:
    """The group of each item: the line number, the label of `--groups`, or the recording name."""
    if args.format != "text":
        if args.groups:
            raise CliError("--groups applies to the text format only: the groups of segments and ctm are the recording names")
        names = [key[0] for key in keys]
        if len(set(names)) < 2:
            raise CliError(f"at least 2 groups are needed, and one recording is one group: {args.ref} has {', '.join(names[:1]) or 'none'}")
        return names
    if not args.groups:
        return keys
    labels = [line.strip() for line in _lines(args.groups)]
    if len(labels) != len(keys):
        raise CliError(f"--groups has {len(labels)} lines for {len(keys)} lines of {args.ref}")
    return labels


def _cut(text: str, width: int = 40) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _listed(names: list[str]) -> str:
    """The names separated by commas, a name that holds one in quotes."""
    return ",".join(repr(n) if "," in n else n for n in names)


def _pairs(params: dict) -> list[str]:
    """`name=value` for each parameter, in the form that `--grid` and `--param` read back as the same value."""
    return [f"{k}={v if v and isinstance(v, str) and _json_or_text(v) == v else json.dumps(v)}" for k, v in params.items()]


def _params(params: dict) -> str:
    return ",".join(_pairs(params)) or "-"


def _combine_command(args, names: list[str], sources: tuple[int, ...], params: dict) -> str:
    """The shell line that combines the chosen files, best first, with the parameters."""
    files = [args.files[i] for i in sources]
    chosen = [names[i] for i in sources]
    words = ["pyrover", "combine", "--class", args.cls]
    for pair in _pairs(params):
        words += ["--param", pair]
    if chosen != _unique_names(files):
        if any("," in name for name in chosen):  # `--names` splits at each comma
            words += ["--name=" + name for name in chosen]
        else:
            words.append("--names=" + ",".join(chosen))
    if args.format != "text" or any(Path(f).suffix.lower() in _ENDINGS for f in files):
        words += ["--format", args.format]
    return shlex.join([*words, "--", *files])


def _percent(x: float) -> str:
    return f"{x * 100:.2f}"  # inf prints as inf


# Parameters that take a list with one value for each system, by position. `skeleton` can be the index of one.
_PER_SYSTEM = {"accuracies", "confidences", "ranking", "system_weights"}


def _tune(args) -> str:
    if len(args.files) < 2:
        raise CliError("tune needs at least 2 files")
    fit = _tune_class(args.cls, args.format)
    names = _names(args, args.files)
    ks = _ks(args.ks)
    grid = _grid(args.grid)
    fixed = _given_params(args.param)
    for name, value in fixed.items():
        index = name == "skeleton" and type(value) is int
        if name == "weights" and value is not None or name in _PER_SYSTEM and isinstance(value, list) or index:
            advice = f"; for a position in the order of tune, use --grid {name}={value}" if index else ""
            raise CliError(
                f"tune cannot take --param {name}: it counts the systems in the order of the files, and tune orders "
                f"them by their error rate, which can change between the folds; use it with combine{advice}"
            )
    if twice := sorted(fixed.keys() & grid.keys()):
        raise CliError(f"give {', '.join(twice)} once: --param or --grid")
    loaded = _load([args.ref] + args.files, args.format, ["reference"] + names, reference=True, ref_format=args.reference_format)
    _warn_twice(args.files)
    groups = _groups(args, [key for key, _ in loaded])
    if ks is None and len(args.files) < 3:
        raise CliError("no size to try for 2 files: give --ks 2")
    items = [tune.Item(hyps[1:], _values(hyps[0]), g) for (_, hyps), g in zip(loaded, groups)]

    options = [("--param values", args.param), ("--grid values", args.grid)]
    given = " and ".join(f"the {option} {', '.join(specs)}" for option, specs in options if specs)

    def make(**params):
        return _TextWords(_build(args.cls, {**fixed, **params}, given))

    with _blame(args.cls, {**fixed, **grid}, given, names, args.files):
        result = tune.select(make, items, ks=ks, grid=grid, subsets=args.subsets, folds=args.folds, fit=fit)
    rows = [["held-out groups", "sources", "parameters", "train WER (%)", "held-out WER (%)"]]
    for f in result.folds:
        rows.append([
            _cut(",".join(str(g) for g in f.held_out_groups)), _listed([names[i] for i in f.sources]), _params(f.params),
            _percent(tune._ratio(f.train_errors, f.train_words)), _percent(tune._ratio(f.held_out_errors, f.held_out_words)),
        ])
    params = {**fixed, **result.final.params}
    summary = [
        ["held-out WER (%)", _percent(result.held_out_wer)],
        ["in-sample WER (%)", _percent(result.in_sample_wer)],
        ["best single, held-out WER (%)", _percent(result.best_single_held_out_wer)],
        ["best single system", _listed([names[result.best_single]])],
        ["final sources", _listed([names[i] for i in result.final.sources])],
        ["final parameters", _params(params)],
    ]
    if fit:
        command = f"no combine command: {args.cls} needs a fit, and combine runs no fit"
    else:
        command = _combine_command(args, names, result.final.sources, params)
    return _table(rows) + "\n\n" + _table(summary) + "\n\n" + command + "\n"


def _classes(args) -> str:
    """The accepted classes of `--format`, one on each line; without a format, every class under the title of its family."""
    rows = catalogue() if args.format is None else accepted_classes(args.format)
    width = max(map(len, rows))
    if args.format:
        return "".join(f"{name.ljust(width)}  {a.source}\n" for name, a in rows.items())
    sources = max(len(a.source) for a in rows.values())
    groups = {family: [title] for family, title in FAMILIES.items()}
    for name, a in rows.items():
        needs = ", ".join(need for need in NEEDS if need in a.needs)
        groups[a.family].append(f"  {name.ljust(width)}  {a.source.ljust(sources)}  {needs}".rstrip())
    return "\n".join("\n".join(lines) + "\n" for lines in groups.values())


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="pyrover", description="Combine the outputs of several systems that are in files.")
    parser.add_argument("--version", action="version", version=f"pyrover {VERSION_STR}")
    sub = parser.add_subparsers(dest="command", parser_class=_Parser)

    def no_command(args):
        raise CliError(f"give a command: {', '.join(sub.choices)}; pyrover --help describes them")

    parser.set_defaults(output=None, run=no_command)

    def common(p, files: str = "one file for each system"):
        if files:
            p.add_argument("files", nargs="+", metavar="FILE", help=files)
        p.add_argument("--format", choices=FORMATS, help="file format (default text; a file name that ends in .ctm, .rttm or .stm needs the option)")

    def reference_format(p):
        p.add_argument(
            "--reference-format", choices=("text", "keyed"),
            help="the format of the reference (default: that of --format). text: one line for each item, in the sorted order of "
            "the item keys. keyed, for segments and ctm: each line is the key of an item and its words",
        )

    def class_option(p, needs: str, classes):
        p.add_argument(
            "--class", dest="cls", default="ROVER", metavar="CLASS",
            help=f"class of pyrover.catalogue() that {needs} (default ROVER). text and segments: {', '.join(classes('text'))}. "
            f"ctm, with confidences and times: {', '.join(classes('ctm'))}",
        )

    format_help = (
        "text: one item per line, the line number is the key, every file has the same number of lines. "
        "segments: tab-separated name, start, end, text; a key that a file lacks is an empty output of that system. "
        "ctm: items are (waveform, channel); a missing item is empty."
    )

    p = sub.add_parser("combine", help="combine each item of the files into one output", epilog=format_help)
    common(p, "one file for each system; one file is enough")
    class_option(p, "needs nothing more than the files", accepted_classes)
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="a parameter of the class, read as JSON or as plain text; repeat for more parameters")
    p.add_argument("--weights", help="one weight for each file, separated by commas")
    _name_options(p, " (default the file stems)")
    p.add_argument("--output", metavar="PATH", help="write to PATH (default standard output)")
    p.set_defaults(run=_combine)

    p = sub.add_parser("score", help="edit counts and WER of HYP against REF", epilog=format_help)
    p.add_argument("ref", metavar="REF")
    p.add_argument("hyp", metavar="HYP")
    common(p, files="")
    reference_format(p)
    p.add_argument("--lower", action="store_true", help="compare in lower case")
    p.add_argument("--per-item", action="store_true", help="one row for each item")
    p.add_argument("--interval", action="store_true", help="add the 95 %% bootstrap interval of the WER")
    p.add_argument("--groups", metavar="FILE", help="text only, with --interval: one group label for each line of REF (default each line is a group)")
    p.set_defaults(run=_score)

    p = sub.add_parser("inspect", help="the network and the decisions of one item", epilog=format_help)
    common(p)
    p.add_argument("--item", required=True, help="the item: a line number (text), name@start (segments) or waveform:channel (ctm)")
    class_option(p, "needs nothing more than the files and makes a network", _inspected_classes)
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="a parameter of the class, read as JSON or as plain text; repeat for more parameters")
    _name_options(p)
    p.set_defaults(run=_inspect)

    p = sub.add_parser("diagnose", help="agreement of each pair of systems, and with --ref the overlap of their errors", epilog=format_help)
    common(p, "2 files or more, one for each system")
    p.add_argument("--ref", metavar="REF", help="a reference file, in the same format or in that of --reference-format")
    reference_format(p)
    _name_options(p)
    p.set_defaults(run=_diagnose)

    p = sub.add_parser("tune", help="choose the sources, their number and the parameters of a vote by cross-validation", epilog=format_help)
    common(p, "2 files or more, one for each system")
    p.add_argument("--ref", required=True, metavar="REF", help="the reference file, in the same format or in that of --reference-format; it sets the items")
    reference_format(p)
    def ctm_only(classes) -> str:
        return ", ".join(name for name in classes("ctm") if name not in classes("text"))

    p.add_argument(
        "--class", dest="cls", default="ROVER", metavar="CLASS",
        help=f"class of pyrover.catalogue() that needs nothing more than the files and a fit (default ROVER). text and segments, run with no fit: {', '.join(accepted_classes('text'))}. "
        f"Fitted on the training part: {', '.join(fit_classes('text'))}. "
        f"ctm, with confidences and times, adds, with no fit: {ctm_only(accepted_classes)}. "
        f"ctm cannot write: {', '.join(n for n in [*accepted_classes('text'), *fit_classes('text')] if n not in [*accepted_classes('ctm'), *fit_classes('ctm')])}",
    )
    _name_options(p, " (default the file stems)")
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="a parameter of the class with one value for every run; repeat for more parameters")
    p.add_argument("--groups", metavar="FILE", help="text only: one group label for each line of the reference (default each line is a group)")
    p.add_argument("--folds", type=int, help="the number of folds (default one fold for each group)")
    p.add_argument("--ks", help="the numbers of sources to try, separated by commas (default 3 up to the number of files)")
    p.add_argument("--subsets", choices=("prefix", "all"), default="prefix", help="prefix: the best sources; all: every subset (default prefix)")
    p.add_argument("--grid", action="append", metavar="NAME=V1,V2,...", help="values of one parameter of the class, read as JSON or as plain text; repeat for more parameters")
    p.set_defaults(run=_tune)

    p = sub.add_parser(
        "classes", help="the algorithm classes in groups, with their source keys and needs",
        epilog="combine takes a class with no needs for each format, and one that needs only confidences or times for ctm. tune also takes one that needs only a fit.",
    )
    p.add_argument("--format", choices=FORMATS, help="only the classes that combine accepts for the format, one on each line with its source key")
    p.set_defaults(run=_classes)
    return parser


def run() -> int:
    """The `pyrover` command. Ctrl-C ends the process by SIGINT, because a shell stops its loop only then."""
    try:
        return main()
    except KeyboardInterrupt:
        try:
            print("pyrover: interrupted", file=sys.stderr)
        finally:  # also when the standard error cannot be written
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.raise_signal(signal.SIGINT)


def main(argv=None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    try:
        paths = _inputs(args)
        if paths and args.format is None:
            args.format = _default_format(paths)
        if args.output:
            _refuse_input_as_output(args.output, paths)
        text = args.run(args)
    except (CliError, OSError, ValueError) as e:
        print("pyrover: error: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    if args.output:
        try:
            _write(args.output, text)
        except OSError as e:
            print(f"pyrover: error: cannot write {args.output}: {e.strerror}", file=sys.stderr)
            return 2
        return 0
    return _emit(text)


def _write(path: str, text: str) -> None:
    """Write UTF-8 to a file. A write that stops early leaves no file."""
    with open(path, "w", encoding="utf-8") as f:
        try:
            f.write(text)
            f.flush()
        except BaseException:
            if os.path.isfile(path):  # not a device
                os.unlink(os.path.realpath(path))
            raise


def _emit(text: str) -> int:
    """Write UTF-8 to the standard output. A closed pipe ends the run quietly."""
    try:
        if isinstance(sys.stdout, io.TextIOWrapper):  # a StringIO holds text and has no encoding
            sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError as e:
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # the exit flush has nothing left to fail on
        except (OSError, ValueError):  # a stdout with no file descriptor
            pass
        if isinstance(e, BrokenPipeError):
            return 0
        print(f"pyrover: error: cannot write to the standard output: {e.strerror}", file=sys.stderr)
        return 2
    return 0
