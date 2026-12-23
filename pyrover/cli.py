"""The `pyrover` command: combine, score, inspect and diagnose outputs that are in files."""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import difflib
import functools
import io
import json
import math
import os
import re
import shlex
import signal
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pyrover
from pyrover import tune
from pyrover.bootstrap import bootstrap_wer
from pyrover.diagnostics import agreement, error_overlap
from pyrover.io import _read_text, read_ctm, read_segments, write_ctm
from pyrover.metrics import EditCounts, edit_counts
from pyrover.result import Result
from pyrover.tokens import Hypothesis, Token
from pyrover.version import VERSION_STR

FORMATS = ("text", "segments", "ctm")
_EMPTY = Hypothesis(())
_PROBE = ["the cat sat", "the cat sad"]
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


def _probe_hyps(timed: bool) -> list:
    if timed:
        return [Hypothesis((Token("the", 0.0, 0.3, 0.9), Token("cat", 0.3, 0.6, 0.9))), Hypothesis((Token("the", 0.0, 0.3, 0.8), Token("hat", 0.3, 0.6, 0.7)))]
    return ["the cat sat", "the cat sad"]


@functools.lru_cache(maxsize=None)
def _probe(timed: bool) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Accepted classes (name -> source key), refused ones (name -> reason) and accepted ones that take no weights (name -> reason),
    for plain text or for timed tokens with confidences. For timed tokens, the output must also be writable as a CTM."""
    hyps = _probe_hyps(timed)
    accepted, refused, unweighted = {}, {}, {}
    for name, source in pyrover.catalogue().items():
        try:
            result = getattr(pyrover, name)().combine(hyps)
            if timed:
                write_ctm(os.devnull, {("probe", "1"): result.tokens})  # a CTM word has no white space
        except Exception as e:  # the class needs an argument, a fit, confidences or times, or its output does not fit a CTM
            refused[name] = " ".join(str(e).split()).split(".__init__() ")[-1]  # the class can inherit the method
        else:
            accepted[name] = source
            try:
                getattr(pyrover, name)().combine(hyps, [1.0, 2.0])
            except Exception as e:
                unweighted[name] = " ".join(str(e).split())
    return accepted, refused, unweighted


@functools.lru_cache(maxsize=None)
def _fit_probe(timed: bool) -> dict[str, str]:
    """Classes that `_probe` refuses and that build with no argument, take `fit(sources, references)` and then combine the probe inputs: name -> source key."""
    train = [[Hypothesis.of("the cat sat"), Hypothesis.of("the cat sad")], [Hypothesis.of("a b c"), Hypothesis.of("a x c")]]
    references = [["the", "cat", "sat"], ["a", "b", "c"]]
    fitted = {}
    for name, source in pyrover.catalogue().items():
        if name in _probe(timed)[0]:
            continue
        try:
            getattr(pyrover, name)().fit(train, references).combine(_probe_hyps(timed))
        except Exception:  # any failure means that the class needs an argument or has another fit
            continue
        fitted[name] = source
    return fitted


def fit_classes(fmt: str = "text") -> dict[str, str]:
    """Class name -> source key, for each class that `tune` fits on the training part: no argument, `fit(sources, references)`."""
    return _fit_probe(fmt == "ctm")


def accepted_classes(fmt: str = "text") -> dict[str, str]:
    """Class name -> source key, for each class that `combine` can use with the format: no argument, no `fit`."""
    return _probe(fmt == "ctm")[0]


def _unknown(name: str) -> str:
    known = {n.lower(): n for n in pyrover.catalogue()}
    close = difflib.get_close_matches(name.lower(), known, 1)
    return f"unknown class {name}" + (f" (did you mean {known[close[0]]}?)" if close else "")


def _build(name: str, params: dict, given: str):
    """The class with the parameters of an option; `given` is the option as the user wrote it."""
    try:
        return getattr(pyrover, name)(**params)
    except (TypeError, AttributeError) as e:
        if "unexpected keyword argument" in str(e):
            raise CliError(f"class {name} does not take the parameters {', '.join(params)} ({e})") from None
        raise CliError(f"class {name} refused {given}: {e}") from None


@contextlib.contextmanager
def _blame(name: str, params: dict, given: str):
    """A run of the class: with parameters of the user, an error of a wrong type is a user error, else a defect of pyrover."""
    try:
        yield
    except (TypeError, AttributeError) as e:
        if not params:
            raise
        raise CliError(f"class {name} failed with {given}: {e}") from None


def _class(name: str, fmt: str, params: dict, given: str):
    accepted, refused, _ = _probe(fmt == "ctm")
    if name in accepted:
        return _build(name, params, given)
    if name in refused:
        output = ", or its output does not fit the format" if fmt == "ctm" else ""
        raise CliError(
            f"class {name} cannot combine {fmt} input: it needs a fit or an argument, or confidences or times in the input"
            f"{output} ({refused[name]}); "
            f"accepted classes for {fmt}: {', '.join(accepted)}"
        )
    raise CliError(f"{_unknown(name)}; accepted classes for {fmt}: {', '.join(accepted)}")


def _lines(path: str) -> list[str]:
    lines = _read_text(path, line_end=_LINE_FEED).split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _read(path: str, fmt: str) -> dict:
    if fmt == "text":
        return {i: Hypothesis.of(line) for i, line in enumerate(_lines(path), 1)}
    return read_segments(path) if fmt == "segments" else read_ctm(path)


def _label(key, fmt: str) -> str:
    if fmt == "text":
        return str(key)
    return f"{key[0]}@{key[1]!r}" if fmt == "segments" else f"{key[0]}:{key[1]}"


def _looks_like_ctm(files: list[dict]) -> bool:
    """Every line of the text files has the fields of a CTM record: 5 or 6, with numbers as the times and the confidence."""
    lines = (_values(h) for f in files for h in f.values())
    return any(files) and all(len(w) in (5, 6) and all(map(_NUMBER.fullmatch, w[2:4] + w[5:])) for w in lines)


def _warn_unmatched(paths: list[str], files: list[dict], fmt: str) -> None:
    """One warning when more than half of the items of a file are in no other file."""
    count = collections.Counter(k for f in files for k in f)
    alone = [sorted(k for k in f if count[k] == 1) for f in files]
    if not any(2 * len(a) > len(f) for a, f in zip(alone, files)):
        return
    parts = [
        f"{p} {len(a)} of {len(f)} (a key: {_label((a or sorted(f))[0], fmt)!r})" if f else f"{p} has no items"
        for p, a, f in zip(paths, alone, files)
    ]
    _warn(
        f"{sum(map(len, alone))} of {len(count)} items are in one file only, and every other system has an empty output there: "
        + "; ".join(parts)
    )


def _load(paths: list[str], fmt: str, names: list[str], *, reference: bool = False) -> list[tuple]:
    """`[(key, [Hypothesis for each path])]`. With `reference`, `paths[0]` is the reference and sets the items."""
    files = [_read(p, fmt) for p in paths]
    if fmt == "text":
        if len({len(f) for f in files}) > 1:
            hint = "; the lines look like CTM records: if they are, use --format ctm" if _looks_like_ctm(files) else ""
            raise CliError("the files have unequal numbers of lines: " + ", ".join(f"{p} has {len(f)}" for p, f in zip(paths, files)) + hint)
        if _looks_like_ctm(files):
            _warn("every line of the files looks like a CTM record, and the format is text: if the files are CTM, use --format ctm")
    elif reference:
        for p, f in zip(paths[1:], files[1:]):
            extra = sorted(set(f) - set(files[0]))
            if extra:
                raise CliError(f"{p}: item {_label(extra[0], fmt)} is not in the reference {paths[0]}")
    if fmt != "text" and len(paths) - reference > 1:
        _warn_unmatched(paths[reference:], files[reference:], fmt)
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
    if args.names is None:
        return _unique_names(paths)
    names = args.names.split(",")
    if len(names) != len(paths):
        raise CliError(f"--names gives {len(names)} names for {len(paths)} files")
    if "" in names or len(set(names)) != len(names):
        raise CliError(f"--names must give each system a different name that is not empty, got {args.names!r}")
    return names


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


def _engine(args) -> tuple:
    """The class with the parameters of `--param`, and the `_blame` for its runs."""
    params = _given_params(args.param)
    given = "the --param values " + ", ".join(args.param or [])
    return _class(args.cls, args.format, params, given), _blame(args.cls, params, given)


def _combine(args) -> str:
    rover, blame = _engine(args)
    names = _names(args, args.files)
    weights = _weights(args.weights, len(args.files))
    if weights is not None and "weights" in _given_params(args.param):
        raise CliError("give the weights once: --weights or --param weights=")
    unweighted = _probe(args.format == "ctm")[2]
    if weights is not None and args.cls in unweighted:
        raise CliError(f"class {args.cls} takes no --weights ({unweighted[args.cls]})")
    items = _load(args.files, args.format, names)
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
        return path.read_text(encoding="utf-8")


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
    items = _load([args.ref, args.hyp], args.format, names, reference=True)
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
    rover, blame = _engine(args)
    names = _names(args, args.files)
    items = {_label(k, args.format): hyps for k, hyps in _load(args.files, args.format, names)}
    if args.item not in items:
        close = [k for k in items if k.startswith(args.item)][:3] or difflib.get_close_matches(args.item, items, 3)
        keys = f"the nearest keys are {', '.join(close)}" if close else f"the first keys are {', '.join(list(items)[:3])}"
        raise CliError(f"no item {args.item!r} in the files; " + (keys if items else "they have no items"))
    with blame:
        result = rover.combine(items[args.item])
    if not isinstance(result, Result):
        raise CliError(f"class {args.cls} makes no network to inspect")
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
    if args.ref:
        items = _load([args.ref] + args.files, args.format, ["reference"] + names, reference=True)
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
    """Whether `tune` fits the class on the training part: a class of `fit_classes`, and not an accepted class."""
    accepted, refused, _ = _probe(fmt == "ctm")
    if name in accepted:
        return False
    if name in fit_classes(fmt):
        return True
    allowed = ", ".join(list(accepted) + list(fit_classes(fmt)))
    if name in refused:
        raise CliError(
            f"class {name} cannot be tuned: it needs an argument or confidences or times in the input, or it has no fit(sources, references) "
            f"({refused[name]}); classes for {fmt}: {allowed}"
        )
    raise CliError(f"{_unknown(name)}; classes for {fmt}: {allowed}")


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
        return [key[0] for key in keys]
    if not args.groups:
        return keys
    labels = [line.strip() for line in _lines(args.groups)]
    if len(labels) != len(keys):
        raise CliError(f"--groups has {len(labels)} lines for {len(keys)} lines of {args.ref}")
    return labels


def _cut(text: str, width: int = 40) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _pairs(params: dict) -> list[str]:
    """`name=value` for each parameter, in the form that `--grid` and `--param` read back as the same value."""
    return [f"{k}={v if v and isinstance(v, str) and _json_or_text(v) == v else json.dumps(v)}" for k, v in params.items()]


def _params(params: dict) -> str:
    return ",".join(_pairs(params)) or "-"


def _combine_command(args, names: list[str], sources: tuple[int, ...], params: dict) -> str:
    """The shell line that combines the chosen files, best first, with the chosen parameters."""
    files = [args.files[i] for i in sources]
    chosen = [names[i] for i in sources]
    words = ["pyrover", "combine", "--class", args.cls]
    for pair in _pairs(params):
        words += ["--param", pair]
    if chosen != _unique_names(files) and "," not in "".join(chosen):  # `--names` splits at each comma
        words.append("--names=" + ",".join(chosen))
    if args.format != "text":
        words += ["--format", args.format]
    return shlex.join([*words, "--", *files])


def _percent(x: float) -> str:
    return f"{x * 100:.2f}"  # inf prints as inf


def _tune(args) -> str:
    if len(args.files) < 2:
        raise CliError("tune needs at least 2 files")
    fit = _tune_class(args.cls, args.format)
    names = _names(args, args.files)
    ks = _ks(args.ks)
    grid = _grid(args.grid)
    loaded = _load([args.ref] + args.files, args.format, ["reference"] + names, reference=True)
    groups = _groups(args, [key for key, _ in loaded])
    if ks is None and len(args.files) < 3:
        raise CliError("no size to try for 2 files: give --ks 2")
    items = [tune.Item(hyps[1:], _values(hyps[0]), g) for (_, hyps), g in zip(loaded, groups)]

    given = "the --grid values " + ", ".join(args.grid or [])

    def make(**params):
        return _TextWords(_build(args.cls, params, given))

    with _blame(args.cls, grid, given):
        result = tune.select(make, items, ks=ks, grid=grid, subsets=args.subsets, folds=args.folds, fit=fit)
    rows = [["held-out groups", "sources", "parameters", "train WER (%)", "held-out WER (%)"]]
    for f in result.folds:
        rows.append([
            _cut(",".join(str(g) for g in f.held_out_groups)), ",".join(names[i] for i in f.sources), _params(f.params),
            _percent(tune._ratio(f.train_errors, f.train_words)), _percent(tune._ratio(f.held_out_errors, f.held_out_words)),
        ])
    summary = [
        ["held-out WER (%)", _percent(result.held_out_wer)],
        ["in-sample WER (%)", _percent(result.in_sample_wer)],
        ["best single, held-out WER (%)", _percent(result.best_single_held_out_wer)],
        ["final sources", ",".join(names[i] for i in result.final.sources)],
        ["final parameters", _params(result.final.params)],
    ]
    if fit:
        command = f"no combine command: {args.cls} needs a fit, and combine runs no fit"
    else:
        command = _combine_command(args, names, result.final.sources, result.final.params)
    return _table(rows) + "\n\n" + _table(summary) + "\n\n" + command + "\n"


def _classes(args) -> str:
    classes = accepted_classes(args.format)
    width = max(map(len, classes))
    return "".join(f"{name.ljust(width)}  {source}\n" for name, source in classes.items())


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="pyrover", description="Combine the outputs of several systems that are in files.")
    parser.add_argument("--version", action="version", version=f"pyrover {VERSION_STR}")
    parser.set_defaults(output=None)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def common(p, files: str = "one file for each system"):
        if files:
            p.add_argument("files", nargs="+", metavar="FILE", help=files)
        p.add_argument("--format", choices=FORMATS, default="text", help="file format (default text)")

    cls_help = (
        "class of pyrover.catalogue() that needs no argument and no fit (default ROVER). "
        f"text and segments: {', '.join(accepted_classes('text'))}. "
        f"ctm, with confidences and times: {', '.join(accepted_classes('ctm'))}"
    )
    format_help = (
        "text: one item per line, the line number is the key, every file has the same number of lines. "
        "segments: tab-separated name, start, end, text; a key that a file lacks is an empty output of that system. "
        "ctm: items are (waveform, channel); a missing item is empty."
    )

    p = sub.add_parser("combine", help="combine each item of the files into one output", epilog=format_help)
    common(p, "one file for each system; one file is enough")
    p.add_argument("--class", dest="cls", default="ROVER", metavar="CLASS", help=cls_help)
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="a parameter of the class, read as JSON or as plain text; repeat for more parameters")
    p.add_argument("--weights", help="one weight for each file, separated by commas")
    p.add_argument("--names", help="names of the systems, separated by commas (default the file stems)")
    p.add_argument("--output", metavar="PATH", help="write to PATH (default standard output)")
    p.set_defaults(run=_combine)

    p = sub.add_parser("score", help="edit counts and WER of HYP against REF", epilog=format_help)
    p.add_argument("ref", metavar="REF")
    p.add_argument("hyp", metavar="HYP")
    common(p, files="")
    p.add_argument("--lower", action="store_true", help="compare in lower case")
    p.add_argument("--per-item", action="store_true", help="one row for each item")
    p.add_argument("--interval", action="store_true", help="add the 95 %% bootstrap interval of the WER")
    p.add_argument("--groups", metavar="FILE", help="text only, with --interval: one group label for each line of REF (default each line is a group)")
    p.set_defaults(run=_score)

    p = sub.add_parser("inspect", help="the network and the decisions of one item", epilog=format_help)
    common(p)
    p.add_argument("--item", required=True, help="the item: a line number (text), name@start (segments) or waveform:channel (ctm)")
    p.add_argument("--class", dest="cls", default="ROVER", metavar="CLASS", help=cls_help)
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="a parameter of the class, read as JSON or as plain text; repeat for more parameters")
    p.add_argument("--names", help="names of the systems, separated by commas")
    p.set_defaults(run=_inspect)

    p = sub.add_parser("diagnose", help="agreement of each pair of systems, and with --ref the overlap of their errors", epilog=format_help)
    common(p, "2 files or more, one for each system")
    p.add_argument("--ref", metavar="REF", help="a reference file in the same format")
    p.add_argument("--names", help="names of the systems, separated by commas")
    p.set_defaults(run=_diagnose)

    p = sub.add_parser("tune", help="choose the sources, their number and the parameters of a vote by cross-validation", epilog=format_help)
    common(p, "2 files or more, one for each system")
    p.add_argument("--ref", required=True, metavar="REF", help="the reference file in the same format; it sets the items")
    p.add_argument(
        "--class", dest="cls", default="ROVER", metavar="CLASS",
        help=f"class of pyrover.catalogue() that needs no argument (default ROVER). Run with no fit: {', '.join(accepted_classes('text'))}. "
        f"Fitted on the training part: {', '.join(fit_classes('text'))}",
    )
    p.add_argument("--names", help="names of the systems, separated by commas (default the file stems)")
    p.add_argument("--groups", metavar="FILE", help="text only: one group label for each line of the reference (default each line is a group)")
    p.add_argument("--folds", type=int, help="the number of folds (default one fold for each group)")
    p.add_argument("--ks", help="the numbers of sources to try, separated by commas (default 3 up to the number of files)")
    p.add_argument("--subsets", choices=("prefix", "all"), default="prefix", help="prefix: the best sources; all: every subset (default prefix)")
    p.add_argument("--grid", action="append", metavar="NAME=V1,V2,...", help="values of one parameter of the class, read as JSON or as plain text; repeat for more parameters")
    p.set_defaults(run=_tune)

    p = sub.add_parser("classes", help="the class names that combine accepts, with their source keys")
    p.add_argument("--format", choices=FORMATS, default="text", help="file format (default text); ctm accepts the classes that need confidences or times")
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
