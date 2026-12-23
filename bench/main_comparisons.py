"""The Holm correction over the main comparisons of all runs, from the result files.

Run: python bench/main_comparisons.py [--data docs/data]     or --dry for invented p-values
Each run writes {"main_comparisons": {class: record}} into its result file (`significance.comparison`).
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from significance import LEVEL, MAIN, holm


def collect(data: Path) -> dict[str, dict]:
    """The record of each class in the result files of `data`. An unknown class or a class in two files is an error."""
    found = {}
    for path in sorted(data.glob("*.json")):
        content = json.loads(path.read_text(encoding="utf-8"))
        records = content.get("main_comparisons", {}) if isinstance(content, dict) else {}
        for name, record in records.items():
            if name not in MAIN:
                raise ValueError(f"{path.name}: {name} is not a main comparison of the plan")
            if name in found:
                raise ValueError(f"{path.name}: {name} is also in {found[name]['file']}")
            found[name] = record | {"file": path.name}
    return found


def report(found: dict[str, dict]) -> str:
    decisions = holm({name: r["p"] for name, r in found.items()}, len(MAIN))
    missing = [name for name in MAIN if name not in found]
    lines = [f"Holm at {LEVEL} over {len(MAIN)} main comparisons, {len(found)} with a result"]
    if missing:
        lines.append(f"NOT FINAL: no decision is final, {len(missing)} comparisons are missing: {', '.join(missing)}")
    for name in MAIN:
        if name not in found:
            continue
        r = found[name]
        adjusted, rejected = decisions[name]
        decision = ("lower error" if r["delta"] < 0 else "higher error") if rejected else "no difference shown"
        lines.append(f"{name} against {r['against']}: {r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}] "
                     f"{r['groups']} groups, p {r['p']:.6f}, Holm p {adjusted:.6f}: {decision}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent / "docs" / "data")
    ap.add_argument("--dry", action="store_true", help="invented result files in a temporary folder")
    args = ap.parse_args(argv)
    if not args.dry:
        print(report(collect(args.data)))
        return
    with tempfile.TemporaryDirectory() as tmp:
        record = {"against": "ROVER()", "groups": 30, "delta": -1.0, "low": -1.5, "high": -0.5, "p": 0.001}
        (Path(tmp) / "a.json").write_text(json.dumps({"main_comparisons": {"MBRDecoding": record}}))
        (Path(tmp) / "b.json").write_text(json.dumps({"main_comparisons": {"LMROVER": record | {"p": 0.5}}}))
        print(report(collect(Path(tmp))))


if __name__ == "__main__":
    main()
