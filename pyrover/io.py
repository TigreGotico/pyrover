"""Readers for segment files and Vosk JSON, and time-based joins and cuts."""
from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from pathlib import Path

from pyrover.rover import _is_number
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
                tokens = _spread(words, start, end, key)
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


def _vosk_word(w, path, index: int, previous: Token | None) -> Token:
    if not isinstance(w, dict):
        raise ValueError(f"{path}: word {index}: expected a JSON object, found {type(w).__name__}")
    missing = [k for k in ("word", "start", "end") if k not in w]
    if missing:
        raise ValueError(f"{path}: word {index}: missing the key {missing[0]!r}")
    if not isinstance(w["word"], str):
        raise ValueError(f"{path}: word {index}: word must be a string, found {w['word']!r}")
    for field in ("start", "end"):
        if not _is_number(w[field]):
            raise ValueError(f"{path}: word {index}: {field} must be a finite number, found {w[field]!r}")
    if "conf" in w and not _is_number(w["conf"]):
        raise ValueError(f"{path}: word {index}: conf must be a finite number, found {w['conf']!r}")
    if w["start"] > w["end"]:
        raise ValueError(f"{path}: word {index} needs finite times with start <= end")
    if previous is not None and w["start"] < previous.start:
        raise ValueError(f"{path}: the start of word {index} is before the start of word {index - 1}")
    return Token(w["word"], w["start"], w["end"], w.get("conf"))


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
    tokens = []
    for i, w in enumerate(words):
        tokens.append(_vosk_word(w, path, i, tokens[-1] if tokens else None))
    return Hypothesis(tuple(tokens), source=source, meta=meta)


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
