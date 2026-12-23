"""Shared by the bench scripts: the result files in docs/data and the tables of the docs pages."""
from __future__ import annotations

import hashlib
import json
import math
import re
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pyrover
from pyrover.bootstrap import paired_bootstrap

DATA = Path(__file__).resolve().parent.parent / "docs" / "data"
B, ALPHA = 2000, 0.025  # ALPHA is cut from each tail, so the interval is a two-sided 95 % interval


def load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def save(name: str, data) -> None:
    """Write docs/data/<name>.json with each list of numbers on one line."""
    text = re.sub(r"\[[^][{}]*\]", lambda m: " ".join(m.group().split()), json.dumps(data, indent=1))
    (DATA / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list:
    """The values of a JSON-lines file, none when it does not exist. A stop can cut the last line: that line
    goes, from the file too, so the next line that is appended stays whole."""
    if not path.exists():
        return []
    data = path.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    if len(whole) < len(data):
        path.write_bytes(whole)
    return [json.loads(line) for line in whole.splitlines()]


def write_whole(path: Path, text: str) -> None:
    """Write the file so that a stop leaves the old content or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def in_order(function, tasks, jobs: int, context=None):
    """The results of `function` over `tasks` in `jobs` processes, in the order of the tasks, as they come.
    A worker process that dies, for example killed for its memory, stops the run."""
    if jobs <= 1:
        yield from map(function, tasks)
        return
    try:
        with ProcessPoolExecutor(jobs, mp_context=context) as pool:
            yield from pool.map(function, tasks)
    except BrokenProcessPool:
        raise SystemExit("a worker process died. Start the same command again with --jobs 1: it goes on from the disk") from None


def code_digest(*scripts) -> str:
    """A hash of the source of pyrover and of the scripts."""
    digest = hashlib.sha256()
    for path in [*sorted(Path(pyrover.__file__).parent.rglob("*.py")), *map(Path, scripts)]:
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def resume(path: Path, key, function, tasks: list, jobs: int, context=None) -> list:
    """`in_order` with each result kept as a line of <path>.<hash of key>.jsonl, so a second start computes only the
    rest. The key names everything that the results depend on."""
    path = path.with_name(f"{path.name}.{hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]}.jsonl")
    done = read_jsonl(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for result in in_order(function, tasks[len(done):], jobs, context):
            f.write(json.dumps(result) + "\n")
            f.flush()
            done.append(result)
            print(f"  {path.name}: {len(done)}/{len(tasks)}", flush=True)
    return done


def against(counts, base, seed: int, samples: int = B) -> dict:
    """The rate of `counts` minus the rate of `base`, with the paired 95 % interval. A count is (units, errors)."""
    pair = paired_bootstrap(counts, base, B=samples, alpha=ALPHA, seed=seed)
    return {"delta": pair.delta, "low": pair.low, "high": pair.high}


def difference(d: dict, digits: int = 2, scale: float = 100) -> str:
    delta, low, high = (f"{scale * d[k]:+.{digits}f}" for k in ("delta", "low", "high"))
    return f"{delta} [{low}, {high}]"


def mean(values) -> float:
    """The same float on every Python version, which `sum` of floats does not give."""
    values = list(values)
    return math.fsum(values) / len(values)


def table(header: list[str], align: str, rows) -> str:
    """A markdown table. `align` has one letter for each column: l or r."""
    marks = [{"l": ":---", "r": "---:"}[a] for a in align]
    return "\n".join("|" + "|".join(f" {cell} " if cell != "" else " " for cell in row) + "|" for row in [header, marks, *rows])


def report(tables: dict[str, str]) -> None:
    for name, text in tables.items():
        print(f"## {name}\n\n{text}\n")
