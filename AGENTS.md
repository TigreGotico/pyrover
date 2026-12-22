# AGENTS.md

pyrover combines several token sequences for the same input into one: it aligns them into a slot network, then votes slot by slot. The core has no dependencies and no knowledge of words, audio or a language.

## Map

| Path | Holds |
| :--- | :--- |
| `pyrover/tokens.py` | `Token`, `Hypothesis` |
| `pyrover/network.py` | `Slot`, `Network` |
| `pyrover/costs.py`, `pyrover/align.py` | Alignment costs, the DP, the aligners |
| `pyrover/voting.py` | Voters and the tie chain |
| `pyrover/result.py`, `pyrover/policies.py` | `Decision`, `Result`, policies |
| `pyrover/rover.py` | `ROVER` and the network-vote classes |
| `pyrover/cross.py` | `cross_posteriors`: model scores of each hypothesis to `weights=` |
| `pyrover/metrics.py`, `pyrover/io.py` | Edit counts, alignment, class counts, oracle WER, readers and writers |
| `pyrover/intervals.py` | `Interval`, `Labelling`, `IntervalVote`, `DOVER`, `DOVERLap`, `interval_error` |
| `pyrover/tune.py` | `tune.select`: cross-validated choice of sources and parameters |
| `docs/contract.md` | The architecture contract. Read it before you change any module |
| `docs/sources.md` | Every source that a docs page cites |

## Setup and tests

```bash
uv venv
uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/pytest tests/
```

CI runs the suite on Python 3.11 to 3.14 (`.github/workflows/build-tests.yml`).

## Rules that the tests enforce

- The package imports no third-party module (`tests/test_no_third_party_imports.py`). `dependencies = []` stays empty.
- The result is the same for any `PYTHONHASHSEED`. No result depends on the iteration order of a `set`.
- The engine never changes a token value. Normalisation is a caller hook.
- Every algorithm class is in `pyrover.catalogue()` and has a docs page that cites a source from `docs/sources.md`, or says "original to pyrover".

## Rules for contributors

- Test data is invented or public.
- Expected values in tests come from hand arithmetic or an independent implementation, never from the output of the code under test.
- A behaviour that helps one kind of data and hurts another is an option that is off by default.
