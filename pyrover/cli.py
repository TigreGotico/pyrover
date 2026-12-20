"""The `pyrover` command: combine, score, inspect and diagnose outputs that are in files."""
from __future__ import annotations

import argparse
import dataclasses
import functools
import math
import os
import sys
import tempfile
from pathlib import Path

import pyrover
from pyrover.diagnostics import agreement, error_overlap
from pyrover.io import read_ctm, read_segments, write_ctm
from pyrover.metrics import EditCounts, edit_counts
from pyrover.result import Result
from pyrover.tokens import Hypothesis, Token
from pyrover.version import VERSION_STR

FORMATS = ("text", "segments", "ctm")
_EMPTY = Hypothesis(())
_PROBE = ["the cat sat", "the cat sad"]


class CliError(Exception):
    """A user error: bad file, unequal items, unknown class."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"pyrover: error: {message}", file=sys.stderr)
        raise SystemExit(2)


@functools.lru_cache(maxsize=None)
def _probe(timed: bool) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Accepted classes (name -> source key), refused ones (name -> reason) and accepted ones that take no weights (name -> reason),
    for plain text or for timed tokens with confidences."""
    if timed:
        hyps = [Hypothesis((Token("the", 0.0, 0.3, 0.9), Token("cat", 0.3, 0.6, 0.9))), Hypothesis((Token("the", 0.0, 0.3, 0.8), Token("hat", 0.3, 0.6, 0.7)))]
    else:
        hyps = ["the cat sat", "the cat sad"]
    accepted, refused, unweighted = {}, {}, {}
    for name, source in pyrover.catalogue().items():
        try:
            getattr(pyrover, name)().combine(hyps)
        except Exception as e:  # any failure means that the class needs an argument, a fit, confidences or times
            refused[name] = " ".join(str(e).split())
        else:
            accepted[name] = source
            try:
                getattr(pyrover, name)().combine(hyps, [1.0, 2.0])
            except Exception as e:
                unweighted[name] = " ".join(str(e).split())
    return accepted, refused, unweighted


def accepted_classes(fmt: str = "text") -> dict[str, str]:
    """Class name -> source key, for each class that `combine` can use with the format: no argument, no `fit`."""
    return _probe(fmt == "ctm")[0]


def _class(name: str, fmt: str):
    accepted, refused, _ = _probe(fmt == "ctm")
    if name in accepted:
        return getattr(pyrover, name)()
    if name in refused:
        raise CliError(
            f"class {name} needs a fit or an argument, or confidences or times in the input ({refused[name]}); "
            f"accepted classes for {fmt}: {', '.join(accepted)}"
        )
    raise CliError(f"unknown class {name}; accepted classes for {fmt}: {', '.join(accepted)}")


def _read(path: str, fmt: str) -> dict:
    if fmt == "text":
        with open(path, encoding="utf-8-sig", newline="") as f:
            lines = f.read().split("\n")
        if lines[-1] == "":
            lines.pop()
        return {i: Hypothesis.of(line) for i, line in enumerate(lines, 1)}
    return read_segments(path) if fmt == "segments" else read_ctm(path)


def _label(key, fmt: str) -> str:
    if fmt == "text":
        return str(key)
    return f"{key[0]}@{key[1]!r}" if fmt == "segments" else f"{key[0]}:{key[1]}"


def _load(paths: list[str], fmt: str, names: list[str], *, reference: bool = False) -> list[tuple]:
    """`[(key, [Hypothesis for each path])]`. With `reference`, `paths[0]` is the reference and sets the items."""
    files = [_read(p, fmt) for p in paths]
    if fmt == "text":
        if len({len(f) for f in files}) > 1:
            raise CliError("the files have unequal numbers of lines: " + ", ".join(f"{p} has {len(f)}" for p, f in zip(paths, files)))
    elif reference:
        for p, f in zip(paths[1:], files[1:]):
            extra = sorted(set(f) - set(files[0]))
            if extra:
                raise CliError(f"{p}: item {_label(extra[0], fmt)} is not in the reference {paths[0]}")
    keys = sorted(files[0]) if reference else sorted({k for f in files for k in f})
    return [(k, [dataclasses.replace(f.get(k, _EMPTY), source=n) for f, n in zip(files, names)]) for k in keys]


def _names(args, paths: list[str]) -> list[str]:
    if args.names is None:
        return [Path(p).stem for p in paths]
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


def _combine(args) -> str:
    rover = _class(args.cls, args.format)
    names = _names(args, args.files)
    weights = _weights(args.weights, len(args.files))
    unweighted = _probe(args.format == "ctm")[2]
    if weights is not None and args.cls in unweighted:
        raise CliError(f"class {args.cls} takes no --weights ({unweighted[args.cls]})")
    items = _load(args.files, args.format, names)
    results = [rover.combine(hyps, weights) for _, hyps in items]
    if args.format == "text":
        return "".join(r.text + "\n" for r in results)
    if args.format == "segments":
        lines = []
        for ((name, start), hyps), r in zip(items, results):
            end = max(h.meta["end"] for h in hyps if h.meta)
            lines.append(f"{name}\t{start!r}\t{end!r}\t{r.text}\n")
        return "".join(lines)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "out.ctm"
        write_ctm(path, {key: r.tokens for (key, _), r in zip(items, results)})
        return path.read_text(encoding="utf-8")


def _score(args) -> str:
    names = ["reference", "hypothesis"]
    items = _load([args.ref, args.hyp], args.format, names, reference=True)
    rows = [(_label(key, args.format), edit_counts(_values(r), _values(h), lower=args.lower)) for key, (r, h) in items]
    total = sum((c for _, c in rows), EditCounts(0, 0, 0, 0))

    def cells(c: EditCounts) -> list[str]:
        return [str(c.hits), str(c.substitutions), str(c.deletions), str(c.insertions), str(c.reference_length), f"{c.wer * 100:.2f}"]

    if args.per_item:
        head = ["item", "hits", "sub", "del", "ins", "words", "WER%"]
        return _table([head] + [[label] + cells(c) for label, c in rows] + [["total"] + cells(total)]) + "\n"
    labels = ["hits", "substitutions", "deletions", "insertions", "reference words", "WER (%)"]
    return _table([[label, v] for label, v in zip(labels, cells(total))]) + "\n"


def _inspect(args) -> str:
    rover = _class(args.cls, args.format)
    names = _names(args, args.files)
    items = {_label(k, args.format): hyps for k, hyps in _load(args.files, args.format, names)}
    if args.item not in items:
        raise CliError(f"no item {args.item!r} in the files")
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


def _classes(args) -> str:
    classes = accepted_classes(args.format)
    width = max(map(len, classes))
    return "".join(f"{name.ljust(width)}  {source}\n" for name, source in classes.items())


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="pyrover", description="Combine the outputs of several systems that are in files.")
    parser.add_argument("--version", action="version", version=f"pyrover {VERSION_STR}")
    parser.set_defaults(output=None)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def common(p, files: bool = True):
        if files:
            p.add_argument("files", nargs="+", metavar="FILE", help="one file for each system")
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
    common(p)
    p.add_argument("--class", dest="cls", default="ROVER", metavar="CLASS", help=cls_help)
    p.add_argument("--weights", help="one weight for each file, separated by commas")
    p.add_argument("--names", help="names of the systems, separated by commas (default the file stems)")
    p.add_argument("--output", metavar="PATH", help="write to PATH (default standard output)")
    p.set_defaults(run=_combine)

    p = sub.add_parser("score", help="edit counts and WER of HYP against REF", epilog=format_help)
    p.add_argument("ref", metavar="REF")
    p.add_argument("hyp", metavar="HYP")
    common(p, files=False)
    p.add_argument("--lower", action="store_true", help="compare in lower case")
    p.add_argument("--per-item", action="store_true", help="one row for each item")
    p.set_defaults(run=_score)

    p = sub.add_parser("inspect", help="the network and the decisions of one item", epilog=format_help)
    common(p)
    p.add_argument("--item", required=True, help="the item: a line number (text), name@start (segments) or waveform:channel (ctm)")
    p.add_argument("--class", dest="cls", default="ROVER", metavar="CLASS", help=cls_help)
    p.add_argument("--names", help="names of the systems, separated by commas")
    p.set_defaults(run=_inspect)

    p = sub.add_parser("diagnose", help="agreement of each pair of systems, and with --ref the overlap of their errors", epilog=format_help)
    common(p)
    p.add_argument("--ref", metavar="REF", help="a reference file in the same format")
    p.add_argument("--names", help="names of the systems, separated by commas")
    p.set_defaults(run=_diagnose)

    p = sub.add_parser("classes", help="the class names that combine accepts, with their source keys")
    p.add_argument("--format", choices=FORMATS, default="text", help="file format (default text); ctm accepts the classes that need confidences or times")
    p.set_defaults(run=_classes)
    return parser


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
            Path(args.output).write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"pyrover: error: cannot write {args.output}: {e.strerror}", file=sys.stderr)
            return 2
        return 0
    return _emit(text)


def _emit(text: str) -> int:
    """Write to the standard output. A closed pipe ends the run quietly."""
    try:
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
