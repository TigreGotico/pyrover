# AGENTS.md

pyrover combines several token sequences for the same input into one: it aligns them into a slot network, then votes slot by slot. The core has no dependencies and no knowledge of words, audio or a language.

## Map

| Path | Holds |
| :--- | :--- |
| `pyrover/__init__.py` | The top level: the algorithm classes and the types that a caller needs for them. Every other public name is only in its module, in the `__all__` of the module |
| `pyrover/algorithms.py` | The table of the algorithm classes that `catalogue()` returns: source, family, needs. The command line reads it |
| `pyrover/tokens.py`, `pyrover/network.py` | `Token`, `Hypothesis`, `Slot`, `Network` |
| `pyrover/costs.py`, `pyrover/align.py`, `pyrover/poa.py` | Alignment costs, the DP, the aligners, partial order alignment |
| `pyrover/voting.py` | Voters and the tie chain |
| `pyrover/result.py`, `pyrover/policies.py`, `pyrover/gaps.py` | `Decision`, `Result`, policies, member gaps |
| `pyrover/rover.py` | `ROVER` and the network-vote classes |
| `pyrover/crowdkit.py`, `pyrover/splitmerge.py`, `pyrover/lvrover.py` | `CrowdKitROVER`, `SplitMergeROVER`, `LVROVER` |
| `pyrover/cn.py`, `pyrover/nbest.py`, `pyrover/mbr.py`, `pyrover/lm.py` | Confusion networks, N-best lists, minimum Bayes risk decoding, language models |
| `pyrover/reliability.py`, `pyrover/dawid_skene.py`, `pyrover/naive_bayes.py`, `pyrover/irover.py` | Classes that learn from many items |
| `pyrover/labels.py`, `pyrover/stacked.py` | Label sequences |
| `pyrover/frames.py` | `FrameROVER`: the vote on time frames, with no alignment |
| `pyrover/chars.py`, `pyrover/mt.py` | Characters; translations and `ter` |
| `pyrover/intervals.py` | `Interval`, `Labelling`, `IntervalVote`, `DOVER`, `MultiAnchorDOVER`, `GlobalMappingDOVER`, `DOVERLap`, `interval_error` |
| `pyrover/selection.py`, `pyrover/oracle.py` | The `Select` classes, `OracleROVER` |
| `pyrover/cross.py`, `pyrover/llm.py`, `pyrover/calibrate.py` | Source weights from model scores, sample weights, calibrated confidences |
| `pyrover/tune.py` | `tune.select`: cross-validated choice of sources and parameters |
| `pyrover/edits.py`, `pyrover/metrics.py`, `pyrover/bootstrap.py`, `pyrover/diagnostics.py` | Edit distance, edit counts and WER, intervals, source agreement |
| `pyrover/io.py`, `pyrover/cli.py`, `pyrover/settings.py` | Readers and writers, the `pyrover` command, `describe` |
| `pyrover/sim.py` | Synthetic sources for tests and measurements |
| `bench/`, `docs/data/`, `docs/img/plot_results.py` | Measurement scripts, their result files, and the figures made from them. `tests/test_results.py` compares the docs with the files. Most simulated data that several files use is in `bench/generators.py`. The tests import from `bench/`, and no file in `bench/` imports from `tests/` |
| `docs/index.md`, `docs/guide/` | The home page and the guide: short pages from zero, each building on the one before. `docs/guide/example.py` has their data |
| `docs/pages.md` | All docs pages in groups |
| `docs/design.md` | The short list of promises to a user |
| `docs/contract.md` | The architecture contract. Read it before you change any module |
| `docs/sources.md` | Every source that a docs page cites |

## Setup and tests

```bash
uv venv
uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/pytest tests/                          # the default run, without the slow tests
.venv/bin/pytest tests/ -m slow                  # only the slow tests
.venv/bin/pytest tests/ -m "slow or not slow"    # every test: CI runs this. Run it before a release
```

The marker `slow` is for a long check: thousands of random cases, every seed of a simulation, every row of a large reference file. Most of them keep a small fixed sample in the default run. A few run only with `slow`, because a small sample does not show what they check. Write a check with two sizes as one test with a parameter for the size, `@pytest.mark.parametrize("cases", [100, slow(1000)])`, with `slow` from `tests/helpers.py`. When you name a slow test on the command line, add `-m slow`.

The default run is for your own work. CI is the full gate: it runs every test, the slow ones included, on Python 3.11 to 3.14 (`.github/workflows/build-tests.yml`).

## Rules that the tests enforce

- The package imports no third-party module (`tests/test_no_third_party_imports.py`). `dependencies = []` stays empty.
- The result is the same for any `PYTHONHASHSEED`. No result depends on the iteration order of a `set`.
- The engine never changes a token value. Normalisation is a caller hook.
- `pyrover.__all__` holds the classes of `catalogue()` and the types that `tests/test_public_names.py` lists. Each module has a sorted `__all__`, and each docs example imports a name from a place that has it in `__all__`.
- An `__all__` holds only names that a user needs: to call them, to extend the library (an own voter, cost, select class, aligner or policy), or to read a result. A name that only another module imports is not in it.
- `docs/api.md` has one row with a link for each public name, and `docs/pages.md` has one row for each docs page (`tests/test_entry_pages.py`).
- A page of the guide has one idea, stays under 600 words, and ends with a link to the next page (`tests/test_entry_pages.py`). Exact rules and rare cases go to the reference pages.
- Each docs page starts with a paragraph `**In short.**` in plain words (`tests/test_entry_pages.py`), then the smallest example or the main facts, then the detail. A class page has `## Example`, `## When to use it`, the label line and `## Details` in this order (`tests/test_class_labels.py`).
- Every Python example of the docs runs, unless it is marked `no-run`, and its stated output is the real output (`tests/test_examples.py`).
- Every algorithm class has a row in `pyrover/algorithms.py`, with needs that a run of the class confirms, a row in the same group of `docs/pages.md`, and a docs page that cites a source from `docs/sources.md`, or says "original to pyrover".

## Rules for contributors

- Test data is invented or public.
- Expected values in tests come from hand arithmetic or an independent implementation, never from the output of the code under test.
- A behaviour that helps one kind of data and hurts another is an option that is off by default.
