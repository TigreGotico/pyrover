"""Readers for segment files, Vosk JSON, CTM and RTTM, writers for CTM and RTTM, and time-based joins and cuts."""
from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, DecimalException
from pathlib import Path

from pyrover.intervals import Interval, Labelling
from pyrover.result import Result
from pyrover.tokens import _is_number
from pyrover.tokens import Hypothesis, Token

Key = tuple[str, float]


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
    with open(path, encoding="utf-8-sig", newline="") as f:
        for number, line in enumerate(f, 1):
            line = line.removesuffix("\n").removesuffix("\r")
            if not line:
                continue
            fields = line.split(sep, n_split)
            if len(fields) != n_split + 1:
                raise ValueError(f"{path}, line {number}: expected {n_split + 1} fields, got {len(fields)}")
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


def read_vosk(path) -> Hypothesis:
    """Read the Vosk JSON of one recording: one object with `words`, or final results with `result`."""
    stem = Path(path).stem
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.split("\n") if line.strip()]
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
    with open(path, encoding="utf-8-sig", newline="") as f:
        data = json.load(f)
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
    with open(path, encoding=encoding, newline="") as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith(";;"):
                continue
            fields = line.split()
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
    A token without times, or a name with white space, raises `ValueError`."""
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
            if token.conf is not None and not _is_number(token.conf):
                raise ValueError(f"token {word!r} of {waveform} {channel}: confidence must be a finite real number")
            if token.start is None or token.end is None:
                raise ValueError(f"token {word!r} of {waveform} {channel} has no times")
            if token.end < token.start:
                raise ValueError(f"token {word!r} of {waveform} {channel} ends before it starts")
            start, end = round(token.start, decimals), round(token.end, decimals)
            line = f"{waveform} {channel} {start:.{decimals}f} {end - start:.{decimals}f} {word}"
            lines.append(line if token.conf is None else f"{line} {token.conf!r}")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.writelines(line + "\n" for line in lines)


def _check_name(text: str, what: str) -> None:
    if not text or any(c.isspace() for c in text):
        raise ValueError(f"{what} {text!r} is empty or contains white space")


RTTM_NA = "<NA>"


def read_rttm(source, *, encoding: str = "utf-8-sig") -> dict[str, list[Interval]]:
    """Read the SPEAKER lines of an RTTM file into the intervals of each file id, in file order.

    `source` is a path or an iterable of lines. The label of an interval is the speaker name (field 8). Other record
    types and `;;` comment lines are skipped. A file id with two channels raises `ValueError`.
    """
    if isinstance(source, (str, os.PathLike)):
        where = str(source)
        with open(source, encoding=encoding, newline="") as f:
            lines = f.read().split("\n")
    else:
        where, lines = "rttm", source
    out: dict[str, list[Interval]] = {}
    channels: dict[str, str] = {}
    for number, line in enumerate(lines, 1):
        fields = line.split()
        if not fields or fields[0].startswith(";;") or fields[0] != "SPEAKER":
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
    A name with white space, or an interval that rounds to no duration, raises `ValueError`.
    """
    _check_name(channel, "channel")
    lines = []
    for file_id, item in items.items():
        _check_name(file_id, "file id")
        for iv in item.intervals if isinstance(item, Labelling) else item:
            name = str(iv.label)
            _check_name(name, "speaker name")
            start, end = round(iv.start, decimals), round(iv.end, decimals)
            if end <= start:
                raise ValueError(f"interval {iv} of {file_id} has no duration with {decimals} decimals")
            lines.append(
                f"SPEAKER {file_id} {channel} {start:.{decimals}f} {end - start:.{decimals}f} "
                f"{RTTM_NA} {RTTM_NA} {name} {RTTM_NA} {RTTM_NA}"
            )
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.writelines(line + "\n" for line in lines)
