"""Readers for segment files, Vosk JSON, CTM, RTTM, hOCR and ALTO, writers for CTM and RTTM, and time-based joins and cuts."""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal, DecimalException
from html.parser import HTMLParser
from pathlib import Path

from pyrover.intervals import Interval, Labelling
from pyrover.result import Result
from pyrover.tokens import _is_number
from pyrover.tokens import Hypothesis, Token

__all__ = [
    "cut",
    "join_segments",
    "read_alto",
    "read_crowd",
    "read_ctm",
    "read_hocr",
    "read_rttm",
    "read_segments",
    "read_vosk",
    "read_words",
    "union_segments",
    "write_ctm",
    "write_rttm",
]

Key = tuple[str, float]

_LINE_END = re.compile(r"\r\n|\r|\n")
_ASCII_SPACE = re.compile(r"[ \t\n\r\f\v]+")  # the field separators of CTM and RTTM


def _read_text(path, encoding: str = "utf-8-sig", line_end: re.Pattern = _LINE_END) -> str:
    """The text of a file. A decode error is a `ValueError` with the path and the line."""
    with open(path, "rb") as f:
        data = f.read()
    try:  # TextIOWrapper takes what `open` takes, None and "locale" included
        return io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline="").read()
    except UnicodeDecodeError as e:
        number = len(line_end.findall(e.object[: e.start].decode(e.encoding, "replace"))) + 1
        raise ValueError(f"{path}, line {number}: not valid {e.encoding}: {e.reason}") from None


def _fields(line: str) -> list[str]:
    return [field for field in _ASCII_SPACE.split(line) if field]


def read_segments(path, *, sep: str = "\t", spread_times: bool = False) -> dict[Key, Hypothesis]:
    """Read a segment file of one system into `{(name, start): Hypothesis}`.

    Tab form: `name<TAB>start<TAB>end<TAB>text`. Space form (`sep=" "`):
    `start end text`, and the name is the file stem.
    """
    if sep not in ("\t", " "):
        raise ValueError(f"sep must be a tab or a space, got {sep!r}")
    stem = Path(path).stem
    n_split = 3 if sep == "\t" else 2
    segments: dict[Key, Hypothesis] = {}
    with io.StringIO(_read_text(path), newline="") as f:
        for number, line in enumerate(f, 1):
            line = line.removesuffix("\n").removesuffix("\r")
            if not line:
                continue
            fields = line.split(sep, n_split)
            if len(fields) != n_split + 1:
                kind = "tab" if sep == "\t" else "space"
                raise ValueError(f"{path}, line {number}: expected {n_split + 1} {kind}-separated fields, got {len(fields)}")
            name = fields[0] if sep == "\t" else stem
            try:
                start, end = float(fields[-3]), float(fields[-2])
            except ValueError:
                raise ValueError(f"{path}, line {number}: start and end must be numbers") from None
            if not (math.isfinite(start) and math.isfinite(end) and start <= end):
                raise ValueError(f"{path}, line {number}: need finite times with start <= end")
            words = [w for w in fields[-1].split(" ") if w]
            key = (name, start)
            if key in segments:
                raise ValueError(f"{path}, line {number}: repeated key {key!r}")
            tokens = tuple(Token(w) for w in words)
            if spread_times:
                try:
                    tokens = _spread(words, start, end, key)
                except ValueError as e:  # a span near the float limit gives times that are not finite
                    raise ValueError(f"{path}, line {number}: {e}") from None
            segments[key] = Hypothesis(tokens, source=name, meta={"start": start, "end": end})
    return segments


def _spread(words: list[str], start: float, end: float, key: Key) -> tuple[Token, ...]:
    k = len(words)
    bounds = [start + (end - start) * i / k for i in range(k)] + [end]
    meta = {"time": "segment", "segment": key}
    return tuple(Token(w, bounds[i], bounds[i + 1], meta=dict(meta)) for i, w in enumerate(words))


def union_segments(files: Sequence[dict[Key, Hypothesis]]) -> dict[Key, list[Hypothesis]]:
    """For each key of any file, one Hypothesis per file; an empty one where a file has no line."""
    keys = sorted({key for segments in files for key in segments})
    return {key: [f.get(key) or Hypothesis((), source=key[0]) for f in files] for key in keys}


def _word_token(w, path, index: int, previous: tuple[int, Token] | None, keys: tuple) -> Token:
    """One token from the word object at `index`; `previous` is the index and token of the last kept object."""
    value, start, end, conf = keys
    if not isinstance(w, dict):
        raise ValueError(f"{path}: word {index}: expected a JSON object, found {type(w).__name__}")
    missing = [k for k in (value, start, end) if k not in w]
    if missing:
        raise ValueError(f"{path}: word {index}: missing the key {missing[0]!r}")
    if not isinstance(w[value], str):
        raise ValueError(f"{path}: word {index}: {value} must be a string, found {w[value]!r}")
    for field in (start, end):
        if not _is_number(w[field]):
            raise ValueError(f"{path}: word {index}: {field} must be a finite number, found {w[field]!r}")
    if conf is not None and conf in w and not _is_number(w[conf]):
        raise ValueError(f"{path}: word {index}: {conf} must be a finite number, found {w[conf]!r}")
    if w[start] > w[end]:
        raise ValueError(f"{path}: word {index} needs finite times with start <= end")
    if previous is not None and w[start] < previous[1].start:
        raise ValueError(f"{path}: the start of word {index} is before the start of word {previous[0]}")
    return Token(w[value], w[start], w[end], w[conf] if conf is not None and conf in w else None)


def _tokens(words, path, keys: tuple, kind: tuple | None) -> tuple[Token, ...]:
    """The tokens of the word objects; an object whose `kind[0]` is not `kind[1]` is skipped."""
    kept: list[tuple[int, Token]] = []
    for index, w in enumerate(words):
        if kind is not None and isinstance(w, dict) and w.get(kind[0]) != kind[1]:
            continue
        kept.append((index, _word_token(w, path, index, kept[-1] if kept else None, keys)))
    return tuple(token for _, token in kept)


def _json_error(path, number: int, error: json.JSONDecodeError) -> ValueError:
    return ValueError(f"{path}, line {number}, column {error.colno}: {error.msg}")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_object_line(line: str) -> bool:
    if not line.lstrip().startswith("{"):
        return False
    try:
        return isinstance(json.loads(line), dict)
    except ValueError:
        return False


def _loads(text: str, where: str):
    """`json.loads`; an error that is not about the syntax, such as a too long integer, names `where`."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None


def _json_or_lines(text: str, path):
    """One JSON value, or else the list of the values of JSON lines."""
    try:
        return _loads(text, str(path))
    except json.JSONDecodeError as e:
        whole = e
    rows = [(number, line) for number, line in enumerate(text.split("\n"), 1) if line.strip()]
    data = []
    for number, line in rows:
        try:
            data.append(_loads(line, f"{path}, line {number}"))
        except json.JSONDecodeError as e:
            # JSON lines: the first line opens an object, and it or the next line is one object by itself.
            # A line that is indented deeper than the first one is inside a formatted value.
            first = rows[0][1]
            if first.lstrip().startswith("{") and any(
                _indent(row) <= _indent(first) and _is_object_line(row) for _, row in rows[:2]
            ):
                raise _json_error(path, number, e) from None
            raise _json_error(path, whole.lineno, whole) from None
    return data


def read_vosk(path) -> Hypothesis:
    """Read the Vosk JSON of one recording: one object with `words`, or final results with `result`."""
    stem = Path(path).stem
    data = _json_or_lines(_read_text(path), path)
    if isinstance(data, dict) and "words" in data:
        words = data["words"]
        if not isinstance(words, list):
            raise ValueError(f"{path}: 'words' must be a list, found {type(words).__name__}")
        source = str(data.get("uid", stem))
        meta = {k: data[k] for k in ("audio_s", "decode_s") if k in data} or None
    else:
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON object or list, found {type(data).__name__}")
        words = []
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"{path}: item {index}: expected a Vosk result object, found {type(item).__name__}")
            if "alternatives" in item:
                raise ValueError(f"{path}: item {index}: the alternatives form of Vosk output is not supported")
            if "words" in item:
                raise ValueError(
                    f"{path}: item {index}: shape A ('words') is one object per file; found it inside a list of results"
                )
            if "result" in item:
                if not isinstance(item["result"], list):
                    raise ValueError(f"{path}: item {index}: 'result' must be a list, found {type(item['result']).__name__}")
                words.extend(item["result"])
            elif item.get("text"):
                raise ValueError(
                    f"{path}: item {index} has text but no word times (result); run the recogniser with word times"
                )
            elif "text" not in item:
                raise ValueError(f"{path}: item {index}: expected the key 'result' or 'text', found {sorted(item)}")
        source, meta = stem, None
    return Hypothesis(_tokens(words, path, ("word", "start", "end", "conf"), None), source=source, meta=meta)


def read_words(
    path,
    *,
    value: str = "word",
    start: str = "start",
    end: str = "end",
    conf: str | None = "conf",
    kind: tuple[str, object] | None = None,
) -> Hypothesis:
    """Read a JSON word list: one object with `words`, or a bare list of word objects.

    `kind=(key, wanted)` keeps the objects with `item[key] == wanted` and skips the rest.
    `conf=None` reads no confidence. The source is the file stem.
    """
    stem = Path(path).stem
    try:
        data = _loads(_read_text(path), str(path))
    except json.JSONDecodeError as e:
        raise _json_error(path, e.lineno, e) from None
    if isinstance(data, dict):
        if "words" not in data:
            raise ValueError(f"{path}: expected the key 'words', found {sorted(data)}")
        data = data["words"]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of words, found {type(data).__name__}")
    return Hypothesis(_tokens(data, path, (value, start, end, conf), kind), source=stem)


def join_segments(segments: dict[Key, Hypothesis], name: str) -> Hypothesis:
    """One Hypothesis for the recording `name`; each token keeps its segment in `meta`."""
    keys = sorted(k for k in segments if k[0] == name)
    if not keys:
        raise ValueError(f"no segment for the name {name!r}")
    tokens = []
    for key in keys:
        for t in segments[key].tokens:
            tokens.append(dataclasses.replace(t, meta={**(t.meta or {}), "segment": key}))
    return Hypothesis(tuple(tokens), source=name)


def cut(hypothesis: Hypothesis, start: float, end: float) -> Hypothesis:
    """The tokens whose midpoint is in [start, end). A numeric `meta` span is limited to the window."""
    kept = []
    for t in hypothesis.tokens:
        if t.start is None or t.end is None:
            raise ValueError(f"token {t.value!r} has no times")
        if start <= (t.start + t.end) / 2 < end:
            kept.append(t)
    meta = None if hypothesis.meta is None else dict(hypothesis.meta)
    if meta is not None:
        if _is_number(meta.get("start")):
            meta["start"] = max(meta["start"], start)
        if _is_number(meta.get("end")):
            meta["end"] = min(meta["end"], end)
    return dataclasses.replace(hypothesis, tokens=tuple(kept), meta=meta)


ALTERNATION_TAGS = ("<ALT_BEGIN>", "<ALT>", "<ALT_END>")


def read_ctm(path, *, encoding: str = "utf-8-sig") -> dict[tuple[str, str], Hypothesis]:
    """Read a CTM file (`F C BT DUR WORD [CONF]`) into one `Hypothesis` for each (waveform, channel).

    The source of each hypothesis is the file stem. The end of a token is `BT + DUR`, added as decimals."""
    stem = Path(path).stem
    tokens: dict[tuple[str, str], list[Token]] = {}
    last: dict[tuple[str, str], tuple[Decimal, str]] = {}  # begin time of the previous record, as a number and as text
    with io.StringIO(_read_text(path, encoding), newline="") as f:
        for number, line in enumerate(f, 1):
            fields = _fields(line)
            if not fields or fields[0].startswith(";;"):
                continue
            if len(fields) not in (5, 6):
                raise ValueError(f"{path}, line {number}: expected 5 or 6 fields, got {len(fields)}")
            if fields[4] in ALTERNATION_TAGS:
                raise ValueError(
                    f"{path}, line {number}: alternation tag {fields[4]}; tags are for reference files and are not supported"
                )
            begin = _decimal(fields[2], path, number, "begin time")
            duration = _decimal(fields[3], path, number, "duration")
            if duration < 0:
                raise ValueError(f"{path}, line {number}: negative duration {fields[3]}")
            conf = None
            if len(fields) == 6:
                try:
                    conf = float(fields[5])
                except ValueError:
                    conf = math.nan
                if not math.isfinite(conf):
                    raise ValueError(f"{path}, line {number}: confidence must be a finite number, got {fields[5]!r}")
            key = (fields[0], fields[1])
            if key in last and begin < last[key][0]:
                raise ValueError(
                    f"{path}, line {number}: begin time {fields[2]} is before {last[key][1]}, "
                    "the begin time of the previous record of the same waveform and channel"
                )
            last[key] = (begin, fields[2])
            try:
                end = float(begin + duration)
            except DecimalException:
                end = math.inf
            if not math.isfinite(end):
                raise ValueError(f"{path}, line {number}: the end time, begin time plus duration, must be a finite number")
            tokens.setdefault(key, []).append(Token(fields[4], float(begin), end, conf))
    return {key: Hypothesis(tuple(rows), source=stem) for key, rows in tokens.items()}


def _decimal(text: str, path, number: int, what: str) -> Decimal:
    try:
        value = Decimal(text)
        ok = math.isfinite(float(value))
    except (DecimalException, OverflowError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{path}, line {number}: {what} must be a finite number, got {text!r}")
    return value


def write_ctm(path, items: Mapping[tuple[str, str], Result | Hypothesis | Sequence[Token]], *, decimals: int = 3) -> None:
    """Write one record `F C BT DUR WORD [CONF]` for each token of each (waveform, channel) item.

    Times have `decimals` decimals: the begin time and the end are rounded, and the duration is their difference.
    A token without times, or a name with ASCII white space, raises `ValueError`."""
    lines = []
    for (waveform, channel), item in items.items():
        for name in (waveform, channel):
            _check_name(name, "waveform and channel")
            if name.startswith(";;"):
                raise ValueError(f"waveform and channel {name!r} starts with ';;', the comment mark")
        for token in item.tokens if isinstance(item, (Result, Hypothesis)) else item:
            word = str(token.value)
            _check_name(word, "word")
            if word in ALTERNATION_TAGS:
                raise ValueError(f"word {word}: alternation tag; tags are for reference files and are not written")
            if token.start is None or token.end is None:
                raise ValueError(f"token {word!r} of {waveform} {channel} has no times")
            if token.end < token.start:
                raise ValueError(f"token {word!r} of {waveform} {channel} ends before it starts")
            start, end = float(round(token.start, decimals)), float(round(token.end, decimals))
            line = f"{waveform} {channel} {start:.{decimals}f} {end - start:.{decimals}f} {word}"
            lines.append(line if token.conf is None else f"{line} {float(token.conf)!r}")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.writelines(line + "\n" for line in lines)


def _check_name(text: str, what: str) -> None:
    if not text or _ASCII_SPACE.search(text):
        raise ValueError(f"{what} {text!r} is empty or contains white space")


RTTM_NA = "<NA>"


def read_rttm(source, *, encoding: str = "utf-8-sig") -> dict[str, list[Interval]]:
    """Read the SPEAKER lines of an RTTM file into the intervals of each file id, in file order.

    `source` is a path or an iterable of lines. The label of an interval is the speaker name (field 8). Other record
    types and `;;` comment lines are skipped. A file id with two channels raises `ValueError`.
    """
    if isinstance(source, (str, os.PathLike)):
        where = str(source)
        lines = io.StringIO(_read_text(source, encoding), newline="")
    else:
        where, lines = "rttm", source
    out: dict[str, list[Interval]] = {}
    channels: dict[str, str] = {}
    for number, line in enumerate(lines, 1):
        fields = _fields(line.removeprefix("\ufeff") if number == 1 else line)
        if not fields or fields[0] != "SPEAKER":
            continue
        if len(fields) < 8:
            raise ValueError(f"{where}, line {number}: expected at least 8 fields, got {len(fields)}")
        file_id, channel = fields[1], fields[2]
        if channels.setdefault(file_id, channel) != channel:
            raise ValueError(f"{where}, line {number}: file {file_id} has the channels {channels[file_id]} and {channel}")
        begin, duration = _decimal(fields[3], where, number, "onset"), _decimal(fields[4], where, number, "duration")
        try:
            end = float(begin + duration)
            out.setdefault(file_id, []).append(Interval(float(begin), end, fields[7]))
        except (ValueError, DecimalException):
            raise ValueError(f"{where}, line {number}: the duration must be greater than 0 and the end finite") from None
    return out


def write_rttm(path, items: Mapping[str, Labelling | Iterable[Interval]], *, decimals: int = 3, channel: str = "1") -> None:
    """Write one SPEAKER line for each interval of each file id.

    Times have `decimals` decimals: the onset and the end are rounded, and the duration is their difference.
    A name with ASCII white space, or an interval that rounds to no duration, raises `ValueError`.
    """
    _check_name(channel, "channel")
    lines = []
    for file_id, item in items.items():
        _check_name(file_id, "file id")
        for iv in item.intervals if isinstance(item, Labelling) else item:
            name = str(iv.label)
            _check_name(name, "speaker name")
            start, end = float(round(iv.start, decimals)), float(round(iv.end, decimals))
            if end <= start:
                raise ValueError(f"interval {iv} of {file_id} has no duration with {decimals} decimals")
            lines.append(
                f"SPEAKER {file_id} {channel} {start:.{decimals}f} {end - start:.{decimals}f} "
                f"{RTTM_NA} {RTTM_NA} {name} {RTTM_NA} {RTTM_NA}"
            )
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.writelines(line + "\n" for line in lines)


_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _finite(text: str | None) -> float | None:
    """The float of a decimal number in ASCII, or None."""
    if text is None or not _NUMBER.fullmatch(text):
        return None
    x = float(text)
    return x if math.isfinite(x) else None


def _check_unit(unit: str) -> None:
    if unit not in ("line", "page"):
        raise ValueError(f"unit must be 'line' or 'page', got {unit!r}")


def _hypotheses(pages: list[list[list[Token]]], unit: str) -> list[Hypothesis]:
    if unit == "page":
        return [Hypothesis(tuple(t for line in lines for t in line), meta={"page": p}) for p, lines in enumerate(pages)]
    return [
        Hypothesis(tuple(line), meta={"page": p, "line": n})
        for p, lines in enumerate(pages)
        for n, line in enumerate(lines)
    ]


_HOCR_LINES = frozenset({"ocr_line", "ocrx_line", "ocr_header", "ocr_footer", "ocr_caption", "ocr_textfloat"})
_HTML_VOID = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)


def _hocr_properties(title: str) -> dict[str, str]:
    """Split a title into properties as in hOCR 1.2 section 2.4: `;` between properties, white space after the key."""
    parts, current, quoted = [], [], False
    for ch in title:
        if ch == '"':
            quoted = not quoted
        if ch == ";" and not quoted:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    if quoted:
        raise ValueError(f"hOCR title has an unclosed double quote: {title!r}")
    parts.append("".join(current))
    properties: dict[str, str] = {}
    for part in parts:
        fields = part.split(None, 1)
        if not fields:
            continue
        key, value = fields[0], fields[1].strip() if len(fields) == 2 else ""
        if key in ("bbox", "x_wconf") and key in properties:
            raise ValueError(f"hOCR title repeats {key}: {title!r}")
        properties[key] = value
    return properties


class _HocrParser(HTMLParser):
    """Collects pages of lines of `(value, conf, bbox)` rows."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pages: list[list[list[tuple]]] = []
        self.line_marks: list[list[bool]] = []  # per page, per line: the line holds another line
        self.stack: list[tuple[str, str | None, tuple | None]] = []
        self.open_lines: list[tuple[list, int]] = []
        self.word: tuple[str, list[str]] | None = None

    def _page(self) -> int:
        if not self.pages:
            self.pages.append([])
            self.line_marks.append([])
        return len(self.pages) - 1

    def _new_line(self) -> tuple[list, int]:
        page = self._page()
        row: list = []
        self.pages[page].append(row)
        self.line_marks[page].append(False)
        return row, len(self.pages[page]) - 1

    def handle_starttag(self, tag, attrs):
        if tag in _HTML_VOID:
            return
        kind = None
        if self.word is None:
            classes = [c for c in (dict(attrs).get("class") or "").split() if c.startswith(("ocr_", "ocrx_"))]
            if len(classes) == 1:
                name = classes[0]
                kind = "page" if name == "ocr_page" else "line" if name in _HOCR_LINES else "word" if name == "ocrx_word" else None
        line = None
        if kind == "page":
            self.pages.append([])
            self.line_marks.append([])
            self.open_lines = []
        elif kind == "line":
            if self.open_lines:
                index = self.open_lines[-1][1]
                self.line_marks[len(self.pages) - 1][index] = True
            line = self._new_line()
            self.open_lines.append(line)
        elif kind == "word":
            self.word = (dict(attrs).get("title") or "", [])
        self.stack.append((tag, kind, line))

    def handle_endtag(self, tag):
        for depth in range(len(self.stack) - 1, -1, -1):
            if self.stack[depth][0] == tag:
                while len(self.stack) > depth:
                    self._close(*self.stack.pop()[1:])
                return

    def _close(self, kind, line):
        if kind == "word":
            self._finish_word()
        elif kind == "line":
            self.open_lines = [o for o in self.open_lines if o is not line]

    def handle_data(self, data):
        if self.word is not None:
            self.word[1].append(data)

    def unknown_decl(self, data):
        if self.word is not None and data.startswith("CDATA["):
            self.word[1].append(data[6:])

    def _finish_word(self):
        title, parts = self.word
        self.word = None
        text = "".join(parts).strip()
        if not text:
            return
        properties = _hocr_properties(title)
        bbox = None
        if "bbox" in properties:
            fields = properties["bbox"].split()
            if len(fields) != 4 or not all(f.isascii() and f.isdigit() for f in fields):
                raise ValueError(f"hOCR word {text!r}: bbox must be 4 non-negative integers, got {properties['bbox']!r}")
            bbox = tuple(int(f) for f in fields)
        conf = None
        if "x_wconf" in properties:
            value = _finite(properties["x_wconf"])
            if value is None or not 0 <= value <= 100:
                raise ValueError(f"hOCR word {text!r}: x_wconf must be a number from 0 to 100, got {properties['x_wconf']!r}")
            conf = value / 100
        row = self.open_lines[-1][0] if self.open_lines else self._new_line()[0]
        row.append((text, conf, bbox))

    def finish(self) -> list[list[list[Token]]]:
        self.close()
        while self.stack:
            self._close(*self.stack.pop()[1:])
        pages = []
        for p, (lines, marks) in enumerate(zip(self.pages, self.line_marks)):
            kept = [row for row, holds_line in zip(lines, marks) if row or not holds_line]
            pages.append(
                [
                    [Token(v, conf=c, meta={"bbox": b, "page": p, "line": n}) for v, c, b in row]
                    for n, row in enumerate(kept)
                ]
            )
        return pages


_TEXT_OF_FILE = 'the text of the file, not its path, for example Path(p).read_text(encoding="utf-8")'


def read_crowd(
    text: str,
    item: str = "INPUT:audio",
    answer: str = "OUTPUT:transcription",
    worker: str = "ASSIGNMENT:worker_id",
    tokenizer: Callable[[str], Iterable[str]] = str.split,
) -> dict[str, list[Hypothesis]]:
    """Read a tab-separated file of crowd answers into `{item: [Hypothesis, ...]}`.

    The first line names the columns. The source of each `Hypothesis` is the worker; the answers of an item
    keep file order. A field in quotes can hold a quote (written twice), a tab or a line break, as in the
    files of CrowdSpeech. A quote inside an unquoted field is text. A blank line is skipped.
    A CSV error is a `ValueError` with the line number. One leading BOM is not part of the first column name.
    """
    if not isinstance(text, str):
        raise TypeError(f"read_crowd takes {_TEXT_OF_FILE}, not {type(text).__name__}")
    rows = csv.reader(io.StringIO(text.removeprefix("\ufeff")), delimiter="\t", strict=True)

    def next_row():
        try:
            return next(rows, None)
        except csv.Error as e:
            raise ValueError(f"line {rows.line_num}: {e}") from None

    header = next_row()
    if not header:
        raise ValueError("no header line")
    for name in set(header):
        if header.count(name) > 1:
            raise ValueError(f"the column {name!r} is in the header more than once")
    columns = []
    for name in (item, answer, worker):
        if name not in header:
            hint = "" if "\n" in text else f"; read_crowd takes {_TEXT_OF_FILE}"
            raise ValueError(f"no column {name!r} in the header {header!r}{hint}")
        columns.append(header.index(name))
    items: dict[str, list[Hypothesis]] = {}
    while (fields := next_row()) is not None:
        if not fields:
            continue
        if len(fields) != len(header):
            raise ValueError(f"line {rows.line_num}: expected {len(header)} fields, got {len(fields)}")
        key, words, who = (fields[i] for i in columns)
        items.setdefault(key, []).append(Hypothesis.of(words, source=who, tokenizer=tokenizer))
    return items


def read_hocr(text: str, unit: str = "line") -> list[Hypothesis]:
    """Read hOCR 1.2 text into one `Hypothesis` for each line (`unit="line"`) or page (`unit="page"`).

    A token is an `ocrx_word` with its `x_wconf / 100` and `meta` `{"bbox", "page", "line"}`."""
    _check_unit(unit)
    if not isinstance(text, str):
        raise TypeError(f"read_hocr takes {_TEXT_OF_FILE}, not {type(text).__name__}")
    parser = _HocrParser()
    parser.feed(text)
    pages = parser.finish()
    if not pages:
        raise ValueError(f"no hOCR page, line or word in the text; give {_TEXT_OF_FILE}: {text[:60]!r}")
    return _hypotheses(pages, unit)


_ALTO_NAMESPACES = tuple(f"http://www.loc.gov/standards/alto/ns-v{v}#" for v in (2, 3, 4))


def read_alto(text: str, unit: str = "line", hyphen: str = "keep") -> list[Hypothesis]:
    """Read ALTO v2, v3 or v4 text into one `Hypothesis` for each line (`unit="line"`) or page (`unit="page"`).

    A token is a `String` with its `WC` and `meta` `{"bbox", "unit", "page", "line"}`. With `hyphen="join"`,
    a `HypPart1` string gives its `SUBS_CONTENT` and the next `HypPart2` string gives no token."""
    _check_unit(unit)
    if hyphen not in ("keep", "join"):
        raise ValueError(f"hyphen must be 'keep' or 'join', got {hyphen!r}")
    if isinstance(text, os.PathLike):
        raise TypeError(f"read_alto takes {_TEXT_OF_FILE}, not {type(text).__name__}")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        # a path has no "<" (`C:\...` fails after the first character); other text fails at the first one
        no_tag = ("<" if isinstance(text, str) else b"<") not in text
        hint = f"; give {_TEXT_OF_FILE}" if no_tag or error.position == (1, 0) else ""
        raise ValueError(f"invalid ALTO XML: {error}{hint}") from None
    namespace, _, local = root.tag[1:].rpartition("}") if root.tag.startswith("{") else ("", "", root.tag)
    if local != "alto" or (namespace and namespace not in _ALTO_NAMESPACES):
        raise ValueError(f"the root of an ALTO file is alto in the namespace v2, v3 or v4 or in none, got {root.tag!r}")
    prefix = f"{{{namespace}}}" if namespace else ""
    unit_element = root.find(f"{prefix}Description/{prefix}MeasurementUnit")
    measurement = (unit_element.text or "").strip() or None if unit_element is not None else None
    pages: list[list[list[Token]]] = []
    pending_part2 = False
    for p, page in enumerate(root.iter(f"{prefix}Page")):
        lines = []
        for n, line in enumerate(page.iter(f"{prefix}TextLine")):
            row = []
            for string in line.findall(f"{prefix}String"):
                value = string.get("CONTENT")
                if value is None:
                    raise ValueError("ALTO String has no CONTENT")
                subs = string.get("SUBS_TYPE")
                if hyphen == "join":
                    if subs == "HypPart2" and pending_part2:
                        pending_part2 = False
                        continue
                    if subs == "HypPart1":
                        value = string.get("SUBS_CONTENT")
                        if not value:
                            raise ValueError(f"ALTO String {string.get('CONTENT')!r} is a HypPart1 with no SUBS_CONTENT")
                if not value.strip():
                    continue
                pending_part2 = subs == "HypPart1"
                row.append(_alto_token(string, value, measurement, p, n))
            lines.append(row)
        pages.append(lines)
    return _hypotheses(pages, unit)


def _alto_token(string, value: str, measurement: str | None, page: int, line: int) -> Token:
    conf = None
    if string.get("WC") is not None:
        conf = _finite(string.get("WC"))
        if conf is None or not 0 <= conf <= 1:
            raise ValueError(f"ALTO String {value!r}: WC must be a number from 0 to 1, got {string.get('WC')!r}")
    numbers = {}
    for name in ("HPOS", "VPOS", "WIDTH", "HEIGHT"):
        raw = string.get(name)
        if raw is not None and _finite(raw) is None:
            raise ValueError(f"ALTO String {value!r}: {name} must be a number, got {raw!r}")
        numbers[name] = raw
    bbox = None
    if all(v is not None for v in numbers.values()):
        left, top = Decimal(numbers["HPOS"]), Decimal(numbers["VPOS"])
        bbox = (float(left), float(top), float(left + Decimal(numbers["WIDTH"])), float(top + Decimal(numbers["HEIGHT"])))
    return Token(value, conf=conf, meta={"bbox": bbox, "unit": measurement, "page": page, "line": line})
