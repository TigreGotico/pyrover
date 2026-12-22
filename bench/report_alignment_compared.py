"""Build the alignment comparison page from its two committed result files.

Run: python bench/report_alignment_compared.py
     python bench/report_alignment_compared.py --check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from report_public import NAMES

from pyrover.bootstrap import paired_bootstrap

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data" / "alignment-compared.json"
PUBLIC = ROOT / "docs" / "data" / "alignment-public.json"
PAGE = ROOT / "docs" / "algorithms" / "alignment-compared.md"
B, ALPHA = 2000, 0.025
LABELS = {
    "progressive": "Progressive (`ROVER`)",
    "iterative": "Iterative (`IterativeROVER`)",
    "star": "Star (`StarROVER`)",
    "poa": "POA, heaviest link (`POAROVER`)",
    "poa_vote": "POA, plain vote (`ROVER(aligner=POAligner())`)",
}
HEADER = ("Aligner | Errors | WER (%) | Difference (points) | 95 % interval | Sum of pairs | Order sensitivity (%) |",
          ":--- | ---: | ---: | ---: | :--- | ---: | ---: |")


def difference(row: dict, name: str) -> tuple[float, float, float]:
    """WER of `name` minus WER of `progressive` in points, with the ends of the paired 95 % interval."""
    if "difference" in row[name]:
        return tuple(row[name]["difference"])
    pair = paired_bootstrap(*(list(zip(row["words"], row[n]["errors"])) for n in (name, "progressive")), B=B, alpha=ALPHA, seed=0)
    return 100 * pair.delta, 100 * pair.low, 100 * pair.high


def lines(row: dict):
    """One table line for each aligner, without the first bar."""
    n, words = row.get("utterances", len(row["words"])), sum(row["words"])
    for name, label in LABELS.items():
        x = row[name]
        change = "| | |"
        if name != "progressive":
            delta, low, high = difference(row, name)
            change = f"| {delta:+.2f} | [{low:+.2f}, {high:+.2f}] |"
        yield (f"{label} | {sum(x['errors'])} | {100 * sum(x['errors']) / words:.2f} {change} "
               f"{sum(x['sum_of_pairs']) / n:.2f} | {100 * sum(x['changed']) / row.get('sampled', n):.1f} |")


def table(row: dict) -> str:
    return "\n".join(f"| {line}" for line in (*HEADER, *lines(row)))


def public_table(public: dict) -> str:
    head = [f"| Set | Sources | {HEADER[0]}", f"| :--- | ---: | {HEADER[1]}"]
    return "\n".join(head + [f"| {name} | {public[s]['sources']} | {line}" for s, name in NAMES.items() for line in lines(public[s])])


def render(data: dict, public: dict) -> str:
    """The page, with its tables between the markers replaced."""
    page = PAGE.read_text(encoding="utf-8")
    tables = {channel: table(row) for channel, row in data.items()} | {"public": public_table(public)}
    for name, text in tables.items():
        start, end = f"<!-- table:{name} -->\n", f"<!-- end:{name} -->"
        head, rest = page.split(start)
        page = head + start + text + "\n" + end + rest.split(end)[1]
    return page


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = render(*(json.loads(path.read_text(encoding="utf-8")) for path in (DATA, PUBLIC)))
    if not args.check:
        PAGE.write_text(expected, encoding="utf-8")
    elif PAGE.read_text(encoding="utf-8") != expected:
        raise SystemExit(f"{PAGE} differs from the data; run bench/report_alignment_compared.py")
    print(f"{PAGE} matches {DATA} and {PUBLIC}")


if __name__ == "__main__":
    main()
