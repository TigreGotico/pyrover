import errno
import glob
import io
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import pyrover
import pyrover.cli as cli
from pyrover import tune
from pyrover.algorithms import FAMILIES, Algorithm, catalogue
from pyrover.cli import _grid, _params, _parser, accepted_classes, fit_classes, main
from pyrover.io import read_ctm, read_segments
from pyrover.version import VERSION_STR

DOC = Path(__file__).resolve().parent.parent / "docs" / "cli.md"


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def write(tmp_path, **files):
    for name, text in files.items():
        (tmp_path / name.replace("_", ".", 1)).write_text(text, encoding="utf-8")


@pytest.fixture
def abc(tmp_path):
    write(
        tmp_path,
        a_txt="the cat sat\nhello world\n",
        b_txt="the cat sad\nhello word\n",
        c_txt="a cat sat\nhello world\n",
    )
    return tmp_path


def error_line(code, out, err):
    assert code == 2
    assert out == ""
    assert err.startswith("pyrover: error: ")
    assert err.count("\n") == 1
    return err


def main_args(*argv):
    return _parser().parse_args(list(argv))


# combine

def test_combine_text_majority(abc, capsys):
    code, out, err = run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt")
    assert (code, out, err) == (0, "the cat sat\nhello world\n", "")


def test_combine_weights_change_the_vote(abc, capsys):
    # b weighs 3 against 1 and 1: the cat sad has 3 votes against 2 for sat; word has 3 against 2 for world
    code, out, _ = run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--weights", "1,3,1")
    assert (code, out) == (0, "the cat sad\nhello word\n")


def test_combine_class_selection(abc, capsys):
    code, out, _ = run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--class", "MajoritySelect")
    # no answer is the same in all 3 files for line 1; for line 2 "hello world" has 2 of 3
    assert code == 0
    assert out.splitlines()[1] == "hello world"


def test_combine_output_file(abc, capsys):
    target = abc / "out.txt"
    code, out, _ = run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--output", target)
    assert (code, out) == (0, "")
    assert target.read_text() == "the cat sat\nhello world\n"


def test_combine_names_are_the_sources(abc, capsys):
    code, out, _ = run(capsys, "diagnose", abc / "a.txt", abc / "b.txt", "--names", "first,second")
    assert code == 0
    assert out.splitlines()[1].split()[:2] == ["first", "second"]
    code, out, _ = run(capsys, "diagnose", abc / "a.txt", abc / "b.txt")
    assert out.splitlines()[1].split()[:2] == ["a", "b"]


def test_names_count(abc, capsys):
    error_line(*run(capsys, "combine", abc / "a.txt", abc / "b.txt", "--names", "x"))


def test_combine_segments_round_trip(tmp_path, capsys):
    write(
        tmp_path,
        s1_tsv="kitchen\t0.5\t2.0\tput the red cup\ngarden\t0.0\t1.5\tbig tree\n",
        s2_tsv="kitchen\t0.5\t2.1\tput the red cap\ngarden\t0.0\t1.5\tbig tree\n",
        s3_tsv="kitchen\t0.5\t2.0\tput a red cup\n",
    )
    code, out, _ = run(capsys, "combine", tmp_path / "s1.tsv", tmp_path / "s2.tsv", tmp_path / "s3.tsv", "--format", "segments")
    assert code == 0
    (tmp_path / "out.tsv").write_text(out)
    got = read_segments(tmp_path / "out.tsv")
    assert sorted(got) == [("garden", 0.0), ("kitchen", 0.5)]
    assert [t.value for t in got[("kitchen", 0.5)].tokens] == ["put", "the", "red", "cup"]
    assert [t.value for t in got[("garden", 0.0)].tokens] == ["big", "tree"]
    assert got[("kitchen", 0.5)].meta == {"start": 0.5, "end": 2.1}
    assert got[("garden", 0.0)].meta == {"start": 0.0, "end": 1.5}


def test_segments_key_missing_in_two_files_is_empty_there(tmp_path, capsys):
    # garden is in s1 only: 1 vote for "big", 2 empty outputs vote for no word
    write(
        tmp_path,
        s1_tsv="kitchen\t0.5\t2.0\tgo\ngarden\t0.0\t1.5\tbig\n",
        s2_tsv="kitchen\t0.5\t2.0\tgo\n",
        s3_tsv="kitchen\t0.5\t2.0\tgo\n",
    )
    code, out, _ = run(capsys, "combine", tmp_path / "s1.tsv", tmp_path / "s2.tsv", tmp_path / "s3.tsv", "--format", "segments")
    assert (code, out) == (0, "garden\t0.0\t1.5\t\nkitchen\t0.5\t2.0\tgo\n")


def test_segments_key_only_in_a_later_file_is_an_item(tmp_path, capsys):
    write(tmp_path, s1_tsv="k\t0.0\t1.0\tgo\n", s2_tsv="k\t0.0\t1.0\tgo\ng\t2.0\t3.0\tyes\n", s3_tsv="k\t0.0\t1.0\tgo\ng\t2.0\t3.0\tyes\n")
    code, out, _ = run(capsys, "combine", tmp_path / "s1.tsv", tmp_path / "s2.tsv", tmp_path / "s3.tsv", "--format", "segments")
    assert (code, out) == (0, "g\t2.0\t3.0\tyes\nk\t0.0\t1.0\tgo\n")


def test_combine_ctm_round_trip(tmp_path, capsys):
    write(
        tmp_path,
        x_ctm="m1 1 0.00 0.30 the\nm1 1 0.30 0.30 cat\nm2 1 1.00 0.50 dog\n",
        y_ctm="m1 1 0.00 0.30 the\nm1 1 0.30 0.30 hat\n",
        z_ctm="m1 1 0.00 0.25 a\nm1 1 0.30 0.30 cat\n",
    )
    code, out, _ = run(capsys, "combine", tmp_path / "x.ctm", tmp_path / "y.ctm", tmp_path / "z.ctm", "--format", "ctm")
    assert code == 0
    (tmp_path / "out.ctm").write_text(out)
    got = read_ctm(tmp_path / "out.ctm")
    # m2 is in x only: 1 vote for "dog" against 2 empty outputs
    assert list(got) == [("m1", "1")]
    assert [(t.value, t.start, t.end) for t in got[("m1", "1")].tokens] == [("the", 0.0, 0.3), ("cat", 0.3, 0.6)]


# errors

def test_unequal_line_counts_name_the_files(tmp_path, capsys):
    write(tmp_path, a_txt="x\ny\n", b_txt="x\n")
    err = error_line(*run(capsys, "combine", tmp_path / "a.txt", tmp_path / "b.txt"))
    assert f"{tmp_path / 'a.txt'} has 2" in err and f"{tmp_path / 'b.txt'} has 1" in err


def test_unknown_class(abc, capsys):
    err = error_line(*run(capsys, "combine", abc / "a.txt", "--class", "NoSuchROVER"))
    assert "unknown class NoSuchROVER" in err


@pytest.mark.parametrize("name, needs, advice", [
    ("IROVER", "a fit on items with references", "pyrover tune runs it, or use it from Python"),
    ("AgreementROVER", "a fit on items without references", "use it from Python"),
    ("ClassAwareROVER", "a definition of the token classes and a fit on items with references", "use it from Python"),
    ("WeightedROVER", "one weight for each source", "use it from Python"),
    ("LMROVER", "a language model", "use it from Python"),
    ("RASA", "an embedding function and a fit on items without references", "use it from Python"),
    ("AcousticROVER", "a function that scores the candidates", "use it from Python"),
    ("OracleSelect", "the reference of each item", "use it from Python"),
    ("NBestROVER", "N-best lists as sources", "use it from Python"),
    ("DOVER", "labelled intervals as sources", "use it from Python"),
    ("MaxConfidenceROVER", "a confidence on each token", "use --format ctm, with a file that has them"),
    ("FrameROVER", "a start and an end on each token", "use --format ctm, with a file that has them"),
])
def test_a_refused_class_names_its_needs(abc, capsys, name, needs, advice):
    err = error_line(*run(capsys, "combine", abc / "a.txt", "--class", name))
    assert err.startswith(f"pyrover: error: class {name} needs {needs}: {advice}; accepted classes for text: ROVER, ")


def test_missing_file(abc, capsys):
    err = error_line(*run(capsys, "combine", abc / "a.txt", abc / "nothing.txt"))
    assert "nothing.txt" in err


@pytest.mark.parametrize("weights", ["1,1", "1,1,1,1", "1,x,1", "1,0,1", "1,-2,1", "1,nan,1", "1,inf,1"])
def test_bad_weights(abc, capsys, weights):
    err = error_line(*run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--weights", weights))
    assert "--weights" in err


def test_default_class_is_rover():
    assert main_args("combine", "x.txt").cls == "ROVER"


def test_bad_data_in_a_file(tmp_path, capsys):
    write(tmp_path, s_tsv="kitchen\tx\t2.0\tgo\n")
    err = error_line(*run(capsys, "combine", tmp_path / "s.tsv", "--format", "segments"))
    assert "line 1" in err


def test_usage_errors_are_one_line(abc, capsys):
    error_line(*run(capsys, "combine", abc / "a.txt", "--format", "xml"))
    error_line(*run(capsys, "combine"))
    error_line(*run(capsys))
    error_line(*run(capsys, "frobnicate"))


# score

def test_score(abc, capsys):
    # line 1: 2 hits and 1 substitution; line 2: 1 hit and 1 substitution; 5 words, 2 errors = 40 %
    code, out, _ = run(capsys, "score", abc / "a.txt", abc / "b.txt")
    assert code == 0
    assert [l.split() for l in out.splitlines()] == [
        ["hits", "3"], ["substitutions", "2"], ["deletions", "0"], ["insertions", "0"], ["reference", "words", "5"], ["WER", "(%)", "40.00"],
    ]


def test_score_per_item(abc, capsys):
    code, out, _ = run(capsys, "score", abc / "a.txt", abc / "b.txt", "--per-item")
    assert code == 0
    assert [l.split() for l in out.splitlines()] == [
        ["item", "hits", "sub", "del", "ins", "words", "WER%"],
        ["1", "2", "1", "0", "0", "3", "33.33"],
        ["2", "1", "1", "0", "0", "2", "50.00"],
        ["total", "3", "2", "0", "0", "5", "40.00"],
    ]


def test_score_deletions_and_insertions(tmp_path, capsys):
    write(tmp_path, r_txt="a b c d\n", h_txt="a c d e f\n")
    # b is deleted; e and f are inserted; a, c and d are hits; 4 reference words, 3 errors = 75 %
    code, out, _ = run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt")
    assert [l.split()[-1] for l in out.splitlines()] == ["3", "0", "1", "2", "4", "75.00"]


def test_score_lower(tmp_path, capsys):
    write(tmp_path, r_txt="The Cat\n", h_txt="the cat\n")
    assert run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt")[1].splitlines()[-1].split()[-1] == "100.00"
    assert run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt", "--lower")[1].splitlines()[-1].split()[-1] == "0.00"


def test_score_segments_missing_hyp_item_is_all_deletions(tmp_path, capsys):
    write(tmp_path, r_tsv="k\t0.0\t1.0\ta b\ng\t0.0\t1.0\tc d e\n", h_tsv="k\t0.0\t1.0\ta b\n")
    code, out, _ = run(capsys, "score", tmp_path / "r.tsv", tmp_path / "h.tsv", "--format", "segments", "--per-item")
    assert code == 0
    assert [l.split() for l in out.splitlines()[1:]] == [
        ["g@0.0", "0", "0", "3", "0", "3", "100.00"],
        ["k@0.0", "2", "0", "0", "0", "2", "0.00"],
        ["total", "2", "0", "3", "0", "5", "60.00"],
    ]


def test_score_hyp_item_not_in_ref_is_an_error(tmp_path, capsys):
    write(tmp_path, r_tsv="k\t0.0\t1.0\ta b\n", h_tsv="k\t0.0\t1.0\ta b\ng\t0.0\t1.0\tc\n")
    err = error_line(*run(capsys, "score", tmp_path / "r.tsv", tmp_path / "h.tsv", "--format", "segments"))
    assert "g@0.0" in err


def test_score_ctm(tmp_path, capsys):
    write(tmp_path, r_ctm="m 1 0.0 0.5 a\nm 1 0.5 0.5 b\n", h_ctm="m 1 0.0 0.5 a\nm 1 0.5 0.5 x\n")
    code, out, _ = run(capsys, "score", tmp_path / "r.ctm", tmp_path / "h.ctm", "--format", "ctm", "--per-item")
    assert out.splitlines()[1].split() == ["m:1", "1", "1", "0", "0", "2", "50.00"]


def test_score_unequal_lines(tmp_path, capsys):
    write(tmp_path, r_txt="a\nb\n", h_txt="a\n")
    error_line(*run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt"))


# inspect

def test_inspect(abc, capsys):
    code, out, _ = run(capsys, "inspect", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--item", "1")
    assert (code, out) == (
        0,
        "the cat sat\nthe cat sad\na   cat sat\n"
        "slot 0: the  score 0.666667  flags -\nslot 1: cat  score 1  flags -\nslot 2: sat  score 0.666667  flags -\n",
    )


def test_inspect_tie_flag(tmp_path, capsys):
    write(tmp_path, a_txt="x\n", b_txt="y\n")
    code, out, _ = run(capsys, "inspect", tmp_path / "a.txt", tmp_path / "b.txt", "--item", "1")
    assert code == 0
    assert re.search(r"^slot 0: [xy]  score 0\.5  flags tie$", out, re.M)


def test_inspect_item_by_segment_and_ctm_key(tmp_path, capsys):
    write(tmp_path, a_tsv="k\t1.5\t2.0\tgo on\n", b_tsv="k\t1.5\t2.0\tgo on\n")
    code, out, _ = run(capsys, "inspect", tmp_path / "a.tsv", tmp_path / "b.tsv", "--item", "k@1.5", "--format", "segments")
    assert (code, out) == (0, "go on\ngo on\nslot 0: go  score 1  flags -\nslot 1: on  score 1  flags -\n")
    write(tmp_path, a_ctm="m 1 0.0 0.5 go\n", b_ctm="m 1 0.0 0.5 go\n")
    code, out, _ = run(capsys, "inspect", tmp_path / "a.ctm", tmp_path / "b.ctm", "--item", "m:1", "--format", "ctm")
    assert (code, out) == (0, "go\ngo\nslot 0: go  score 1  flags -\n")


def test_inspect_errors(abc, capsys):
    error_line(*run(capsys, "inspect", abc / "a.txt", abc / "b.txt", "--item", "9"))


@pytest.mark.parametrize("fmt, name", [(fmt, name) for fmt in ("text", "segments", "ctm") for name in catalogue()])
def test_inspect_takes_the_classes_that_make_a_network(tmp_path, capsys, fmt, name):
    write(tmp_path, **{k.replace(".", "_"): v for k, v in ALL_INPUT[fmt].items()})
    item = {"text": "1", "segments": "k@0.0", "ctm": "m1:1"}[fmt]
    code, out, err = run(capsys, "inspect", *(tmp_path / k for k in ALL_INPUT[fmt]), "--format", fmt, "--item", item, "--class", name)
    accepted = (CTM_SET if fmt == "ctm" else TEXT_SET) - NO_NETWORK
    if name in accepted:
        assert (code, err) == (0, "") and "slot 0: " in out
        return
    assert (error_line(code, out, err).startswith(f"pyrover: error: class {name} makes no network to inspect;")) == (name in NO_NETWORK)
    assert set(err.split(f"accepted classes for {fmt}: ")[1].strip().split(", ")) == accepted


def test_the_help_and_the_docs_of_inspect_name_the_classes(capsys):
    shown = re.sub(r"\s+", "", run(capsys, "inspect", "--help")[1])
    assert "MinRiskROVER" in shown and "TimeROVER" in shown
    assert not any(name in shown for name in NO_NETWORK)
    bullet = next(l for l in DOC.read_text(encoding="utf-8").splitlines() if l.startswith("- `inspect`: "))
    assert set(re.findall(r"`(\w+)`", bullet.split("does not take")[1])) == (TEXT_SET | CTM_SET) & NO_NETWORK


@pytest.mark.parametrize("fmt", ["text", "ctm"])
def test_combine_names_tune_for_each_class_with_a_fit(tmp_path, capsys, fmt):
    write(tmp_path, **{k.replace(".", "_"): v for k, v in ALL_INPUT[fmt].items()})
    for name in fit_classes(fmt):
        err = error_line(*run(capsys, "combine", *(tmp_path / k for k in ALL_INPUT[fmt]), "--format", fmt, "--class", name))
        assert "a fit on items with references: pyrover tune runs it, or use it from Python;" in err, name


def test_a_ctm_refuses_a_character_vote_with_a_fit_for_its_output(tmp_path, capsys):
    write(tmp_path, **{k.replace(".", "_"): v for k, v in ALL_INPUT["ctm"].items()})
    files = [tmp_path / k for k in ALL_INPUT["ctm"]]
    err = error_line(*run(capsys, "combine", *files, "--format", "ctm", "--class", "WeightedCharVote"))
    assert "class WeightedCharVote cannot write ctm: the space between two words is a token of its output;" in err


# diagnose

def test_diagnose(abc, capsys):
    # a and b: 2 + 1 hits of 5 + 5 words, 2 * 3 / 10; a and c: 2 + 2 hits, 0.8; b and c: 1 + 1 hits, 0.4
    code, out, _ = run(capsys, "diagnose", abc / "a.txt", abc / "b.txt", abc / "c.txt")
    assert code == 0
    assert [l.split() for l in out.splitlines()] == [
        ["a", "b", "hits", "tokens", "a", "tokens", "b", "agreement"],
        ["a", "b", "3", "5", "5", "0.6000"],
        ["a", "c", "4", "5", "5", "0.8000"],
        ["b", "c", "2", "5", "5", "0.4000"],
    ]


def test_diagnose_with_reference(abc, capsys):
    # reference a: b is wrong on sat and world (2), c on the (1); no word is wrong in both
    code, out, _ = run(capsys, "diagnose", abc / "b.txt", abc / "c.txt", "--ref", abc / "a.txt")
    assert code == 0
    blocks = out.split("\n\n")
    assert blocks[1].splitlines()[1].split() == ["b", "c", "5", "2", "1", "0", "0", "2", "1", "-", "0.0000"]


def test_diagnose_needs_two_files(abc, capsys):
    error_line(*run(capsys, "diagnose", abc / "a.txt"))


def test_diagnose_source_item_not_in_reference(tmp_path, capsys):
    write(tmp_path, r_txt="a\n", a_txt="a\n", b_txt="a\n")
    write(tmp_path, r_tsv="k\t0.0\t1.0\ta\n", a_tsv="k\t0.0\t1.0\ta\ng\t0.0\t1.0\tb\n", b_tsv="k\t0.0\t1.0\ta\n")
    error_line(*run(capsys, "diagnose", tmp_path / "a.tsv", tmp_path / "b.tsv", "--ref", tmp_path / "r.tsv", "--format", "segments"))


# classes and version

TEXT_SET = {
    "ROVER", "SCTKROVER", "StarROVER", "IterativeROVER", "POAROVER", "MinRiskROVER", "CrowdKitROVER", "SplitMergeROVER", "LVROVER",
    "ConfusionNetworkCombination", "MaxPosteriorCombination", "LabelROVER", "CharROVER", "ISRIVote", "CharVote", "TwoLevelROVER", "ConsensusMT", "MultiSkeletonMT", "MBRDecoding", "MBRSelect", "MajoritySelect",
    "WeightedSumSelect", "WeightedAverageSelect", "HybridSelect", "PriorityROVER",
}
NO_NETWORK = {
    "CharVote", "WeightedCharVote", "MajoritySelect", "WeightedSumSelect", "WeightedAverageSelect", "MBRSelect", "ConfidenceSelect", "HybridSelect", "WeightedWordVote", "BAYCOM", "SequenceMajorityVoting", "SequenceMaximumSimilarity",
    "RASA", "HRRASA", "OracleSelect", "FrameROVER", "IntervalVote", "DOVER", "MultiAnchorDOVER", "GlobalMappingDOVER", "DOVERLap",
}
# CharROVER, ISRIVote and CharVote write the space between two words as a token, which a CTM record cannot hold
CTM_SET = (TEXT_SET - {"CharROVER", "ISRIVote", "CharVote"}) | {"AvgConfidenceROVER", "MaxConfidenceROVER", "TimeROVER", "FrameROVER", "ConfidenceSelect"}


@pytest.mark.parametrize("fmt, expected", [("text", TEXT_SET), ("segments", TEXT_SET), ("ctm", CTM_SET)])
def test_accepted_classes(fmt, expected):
    # by hand: these classes build with no argument and need no fit
    assert set(accepted_classes(fmt)) == expected


def test_char_rover_is_refused_for_ctm_because_a_record_has_no_white_space(tmp_path, capsys):
    write(tmp_path, a_ctm="m1 1 0.00 0.30 the 0.90\n", b_ctm="m1 1 0.00 0.30 the 0.80\n")
    err = error_line(*run(capsys, "combine", tmp_path / "a.ctm", tmp_path / "b.ctm", "--format", "ctm", "--class", "CharROVER"))
    assert "class CharROVER cannot write ctm: the space between two words is a token of its output" in err
    assert "TwoLevelROVER" in err.split("accepted classes for ctm:")[1]


@pytest.mark.parametrize("fmt, expected", [("text", TEXT_SET), ("segments", TEXT_SET), ("ctm", CTM_SET)])
def test_classes_of_a_format_have_one_line_each(capsys, fmt, expected):
    code, out, _ = run(capsys, "classes", "--format", fmt)
    assert code == 0
    assert [l.split() for l in out.splitlines()] == [[name, a.source] for name, a in catalogue().items() if name in expected]


def test_classes_without_a_format_prints_every_class_in_its_family(capsys):
    code, out, _ = run(capsys, "classes")
    assert code == 0
    blocks = [block.splitlines() for block in out.split("\n\n")]
    assert [block[0] for block in blocks] == list(FAMILIES.values())
    assert [l.split()[0] for block in blocks for l in block[1:]] == list(catalogue())
    assert blocks[0][1].split() == ["ROVER", "fiscus1997"]
    assert blocks[0][3].split() == ["WeightedROVER", "matusov2006", "weights"]
    assert ["RASA", "li2019", "embed,", "fit-unlabelled"] in [l.split() for l in blocks[8]]


def test_combine_help_lists_the_classes(capsys):
    code, out, _ = run(capsys, "combine", "--help")
    flat = re.sub(r"\s+", "", out)
    assert code == 0
    assert all(name in flat for name in accepted_classes())
    assert "IROVER" not in flat


def test_version_in_process(capsys):
    assert run(capsys, "--version")[:2] == (0, f"pyrover {VERSION_STR}\n")


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "pyrover", "--version"], capture_output=True, text=True)
    assert (r.returncode, r.stdout.strip()) == (0, f"pyrover {VERSION_STR}")


def test_entry_point_is_declared():
    text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    assert '[project.scripts]\npyrover = "pyrover.cli:run"' in text


# a reference in text lines for segments and ctm

# the file holds rec2 before rec10, and the sorted order of the keys is rec10, rec2
CTM = "rec2 1 0.0 0.5 turn\nrec2 1 0.5 0.3 on\nrec10 1 0.0 0.4 stop\n"


def rows(out):
    return [line.split() for line in out.splitlines()]


def test_text_reference_of_ctm(tmp_path, capsys):
    write(tmp_path, out_ctm="utt1 1 0.0 0.5 turn\nutt1 1 0.5 0.3 on\n", ref_txt="turn on\n")
    code, out, err = run(capsys, "score", tmp_path / "ref.txt", tmp_path / "out.ctm", "--format", "ctm", "--reference-format", "text")
    assert (code, err) == (0, "")
    assert rows(out)[0] == ["hits", "2"]
    assert rows(out)[-1] == ["WER", "(%)", "0.00"]


def test_text_reference_takes_the_items_in_sorted_order(tmp_path, capsys):
    # line 1 is rec10 (stop: 1 hit), line 2 is rec2 (turn off against turn on: 1 hit, 1 substitution)
    write(tmp_path, out_ctm=CTM, ref_txt="stop\nturn off\n")
    code, out, err = run(capsys, "score", tmp_path / "ref.txt", tmp_path / "out.ctm", "--format", "ctm", "--reference-format", "text", "--per-item")
    assert code == 0
    assert rows(out)[1:] == [
        ["rec10:1", "1", "0", "0", "0", "1", "0.00"],
        ["rec2:1", "1", "1", "0", "0", "2", "50.00"],
        ["total", "2", "1", "0", "0", "3", "33.33"],
    ]
    assert err.startswith("pyrover: warning: the items of ") and "(line 1: rec10:1)" in err and err.count("\n") == 1


def test_text_reference_of_segments_in_time_order(tmp_path, capsys):
    # 2.0 is before 10.0 as a number, not as text
    write(tmp_path, h_tsv="a\t2.0\t3.0\tone\na\t10.0\t11.0\ttwo\n", ref_txt="one\ntwo\n")
    code, out, err = run(capsys, "score", tmp_path / "ref.txt", tmp_path / "h.tsv", "--format", "segments", "--reference-format", "text")
    assert (code, err) == (0, "")
    assert rows(out)[-1] == ["WER", "(%)", "0.00"]


@pytest.mark.parametrize("text, lines", [("stop\n", 1), ("stop\nturn on\ngo\n", 3), ("", 0)])
def test_text_reference_with_another_number_of_lines(tmp_path, capsys, text, lines):
    write(tmp_path, out_ctm=CTM, ref_txt=text)
    err = error_line(*run(capsys, "score", tmp_path / "ref.txt", tmp_path / "out.ctm", "--format", "ctm", "--reference-format", "text"))
    assert f"ref.txt has {lines} lines" in err and "have 2 items" in err
    assert err.endswith("; --reference-format keyed names each item\n")
    # fewer lines than items: an item with no record cannot be the cause
    assert ("an item that is empty in every ctm file has no record, and is not counted" in err) == (lines > 2)
    assert "is blank" not in err


def test_text_reference_with_a_blank_last_line(tmp_path, capsys):
    write(tmp_path, out_ctm=CTM, ref_txt="stop\nturn on\n\n")
    err = error_line(*run(capsys, "score", tmp_path / "ref.txt", tmp_path / "out.ctm", "--format", "ctm", "--reference-format", "text"))
    assert "ref.txt is blank: if it is not an item, remove it; " in err
    assert err.endswith("; --reference-format keyed names each item\n")


def test_bad_bytes_in_a_keyed_reference_under_a_path_with_fields(tmp_path, capsys):
    (tmp_path / "fields").mkdir()
    (tmp_path / "fields" / "r.txt").write_bytes(b"\xff\n")
    write(tmp_path, out_ctm=CTM)
    err = error_line(*run(capsys, "score", tmp_path / "fields" / "r.txt", tmp_path / "out.ctm", "--format", "ctm", "--reference-format", "keyed"))
    assert "not valid utf-8" in err and "without --reference-format" not in err


def test_keyed_reference(tmp_path, capsys):
    # rec3 has no record: an empty output, 2 deletions. The order of the lines has no effect
    write(tmp_path, out_ctm=CTM, ref_txt="rec3:1 go home\nrec2:1 turn off\n\nrec10:1 stop\n")
    code, out, err = run(capsys, "score", tmp_path / "ref.txt", tmp_path / "out.ctm", "--format", "ctm", "--reference-format", "keyed", "--per-item")
    assert (code, err) == (0, "")
    assert rows(out)[1:] == [
        ["rec10:1", "1", "0", "0", "0", "1", "0.00"],
        ["rec2:1", "1", "1", "0", "0", "2", "50.00"],
        ["rec3:1", "0", "0", "2", "0", "2", "100.00"],
        ["total", "2", "1", "2", "0", "5", "60.00"],
    ]


def test_keyed_reference_of_segments(tmp_path, capsys):
    # the start is a number: 0.50 is the key 0.5. A line with a key and no word is an empty reference: 1 insertion
    write(tmp_path, h_tsv="my@home\t0.5\t2.0\tred cup\nx\t0\t1\tum\n", ref_txt="my@home@0.50\tred cup\nx@0\n")
    code, out, err = run(capsys, "score", tmp_path / "ref.txt", tmp_path / "h.tsv", "--format", "segments", "--reference-format", "keyed")
    assert (code, err) == (0, "")
    assert rows(out)[:5] == [["hits", "2"], ["substitutions", "0"], ["deletions", "0"], ["insertions", "1"], ["reference", "words", "2"]]


@pytest.mark.parametrize("fmt, text, message", [
    ("ctm", "rec2 turn on\n", "line 1: the line must start with the key of an item, waveform:channel, got 'rec2'"),
    ("segments", "a@b turn on\n", "line 1: the line must start with the key of an item, name@start, got 'a@b'"),
    ("segments", "x@nan turn on\n", "line 1: the line must start with the key of an item, name@start, got 'x@nan'"),
    ("segments", "x@inf turn on\n", "line 1: the line must start with the key of an item, name@start, got 'x@inf'"),
    ("ctm", "rec2:1 turn\nrec2:1 on\n", "line 2: repeated key 'rec2:1'"),
    ("ctm", "rec2:1 turn on\n", "item rec10:1 is not in the reference"),
    ("text", "1 turn on\n", "--reference-format keyed needs --format segments or ctm"),
])
def test_keyed_reference_errors(tmp_path, capsys, fmt, text, message):
    hyp = {"ctm": CTM, "segments": "a\t0\t1\tturn\n", "text": "turn on\n"}[fmt]
    write(tmp_path, h_x=hyp, ref_txt=text)
    err = error_line(*run(capsys, "score", tmp_path / "ref.txt", tmp_path / "h.x", "--format", fmt, "--reference-format", "keyed"))
    assert message in err


def test_reference_without_the_option_names_it(tmp_path, capsys):
    write(tmp_path, out_ctm=CTM, ref_txt="turn on\n")
    err = error_line(*run(capsys, "score", tmp_path / "ref.txt", tmp_path / "out.ctm", "--format", "ctm"))
    assert "--reference-format text or keyed" in err


@pytest.mark.parametrize("ref_format, text", [("text", "stop\nturn on\n"), ("keyed", "rec2:1 turn on\nrec10:1 stop\n")])
@pytest.mark.parametrize("command", ["diagnose", "tune"])
def test_reference_format_of_diagnose_and_tune(tmp_path, capsys, command, ref_format, text):
    # the oracle is the same run with the reference in ctm form
    write(tmp_path, a_ctm=CTM, b_ctm=CTM.replace("on", "off"), c_ctm=CTM, ref_ctm=CTM, ref_txt=text)
    argv = [command, tmp_path / "a.ctm", tmp_path / "b.ctm", tmp_path / "c.ctm", "--format", "ctm", "--ref"]
    code, expected, _ = run(capsys, *argv, tmp_path / "ref.ctm")
    assert code == 0
    code, out, _ = run(capsys, *argv, tmp_path / "ref.txt", "--reference-format", ref_format)
    assert (code, out) == (0, expected)


def test_diagnose_reference_format_needs_a_reference(abc, capsys):
    err = error_line(*run(capsys, "diagnose", abc / "a.txt", abc / "b.txt", "--reference-format", "text"))
    assert "--reference-format needs --ref" in err


# the examples of docs/cli.md

def doc_blocks():
    return re.findall(r"```text\n(.*?)```", DOC.read_text(encoding="utf-8"), re.S)


def test_doc_examples(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ran = 0
    for block in doc_blocks():
        first, _, rest = block.partition("\n")
        if first.startswith("# file: "):
            (tmp_path / first.removeprefix("# file: ")).write_text(rest, encoding="utf-8")
    blocks = doc_blocks()
    for block, following in zip(blocks, blocks[1:] + [""]):
        first, _, rest = block.partition("\n")
        if first.startswith("$ pyrover "):
            code = main(shlex.split(first.removeprefix("$ pyrover ")))
            out, err = capsys.readouterr()
            assert code == 0, first
            assert out == rest, first
            assert err == (following if following.startswith("pyrover: warning: ") else ""), first
            ran += 1
    assert ran == 18


# classes that need confidences or times

def test_confidence_class_on_ctm(tmp_path, capsys):
    # y comes first with hat 0.2, x has cat 0.9: one vote each, so the higher confidence wins; ROVER takes the first file
    write(tmp_path, y_ctm="m1 1 0.00 0.30 the 0.50\nm1 1 0.30 0.30 hat 0.20\n", x_ctm="m1 1 0.00 0.30 the 0.50\nm1 1 0.30 0.30 cat 0.90\n")
    files = [tmp_path / "y.ctm", tmp_path / "x.ctm"]
    code, out, _ = run(capsys, "combine", *files, "--format", "ctm", "--class", "MaxConfidenceROVER")
    assert (code, out) == (0, "m1 1 0.000 0.300 the 0.5\nm1 1 0.300 0.300 cat 0.9\n")
    code, out, _ = run(capsys, "combine", *files, "--format", "ctm")
    assert out == "m1 1 0.000 0.300 the 0.5\nm1 1 0.300 0.300 hat 0.2\n"


def test_confidence_class_on_text_names_the_reason(abc, capsys):
    err = error_line(*run(capsys, "combine", abc / "a.txt", "--class", "MaxConfidenceROVER"))
    assert "needs a confidence on each token: use --format ctm" in err
    assert "MaxConfidenceROVER" not in err.split("accepted classes for text:")[1]


# stdout failures

def test_broken_pipe_is_quiet(tmp_path):
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("word one two\n" * 8000)  # 104 kB: more than a pipe holds
    proc = subprocess.Popen(
        [sys.executable, "-m", "pyrover", "combine", str(tmp_path / "a.txt"), str(tmp_path / "b.txt")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout.readline() == b"word one two\n"
    proc.stdout.close()
    err = proc.stderr.read()
    assert (proc.wait(), err) == (0, b"")


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_full_device_is_one_line_error(tmp_path):
    (tmp_path / "a.txt").write_text("a b\n")
    with open("/dev/full", "w") as full:
        r = subprocess.run([sys.executable, "-m", "pyrover", "combine", str(tmp_path / "a.txt")], stdout=full, stderr=subprocess.PIPE, text=True)
    assert r.returncode == 2
    assert r.stderr.startswith("pyrover: error: ") and r.stderr.count("\n") == 1


def test_output_error_on_stdout_is_one_line(abc, capsys, monkeypatch, tmp_path):
    class Broken:
        def __init__(self):
            self.fd = os.open(tmp_path / "sink", os.O_WRONLY | os.O_CREAT)

        def write(self, text):
            raise OSError(5, "Input/output error")

        def fileno(self):
            return self.fd

    monkeypatch.setattr(sys, "stdout", Broken())
    code = main(["combine", str(abc / "a.txt")])
    err = capsys.readouterr().err
    assert code == 2
    assert err == "pyrover: error: cannot write to the standard output: Input/output error\n"


# input details

def test_bom_and_crlf(tmp_path, capsys):
    (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfthe cat\r\nhello\r\n")
    (tmp_path / "b.txt").write_bytes(b"the cat\r\nhello\r\n")
    code, out, _ = run(capsys, "combine", tmp_path / "a.txt", tmp_path / "b.txt")
    assert (code, out) == (0, "the cat\nhello\n")
    code, out, _ = run(capsys, "score", tmp_path / "a.txt", tmp_path / "b.txt")
    assert out.splitlines()[-1].split()[-1] == "0.00"


def test_inspect_null_slot(tmp_path, capsys):
    # 2 of 3 sources have no second word: the null has 2 votes against 1 for y
    write(tmp_path, a_txt="x y\n", b_txt="x\n", c_txt="x\n")
    code, out, _ = run(capsys, "inspect", tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt", "--item", "1")
    assert (code, out) == (
        0,
        "x y\nx *\nx *\nslot 0: x  score 1  flags -\nslot 1: *  score 0.666667  flags -\n",
    )


def test_error_message_with_newlines_is_one_line(abc, capsys, monkeypatch):
    def broken(args):
        raise ValueError("first line\nsecond   line\n")

    monkeypatch.setattr(cli, "_combine", broken)
    code, out, err = run(capsys, "combine", abc / "a.txt")
    assert (code, out, err) == (2, "", "pyrover: error: first line second line\n")


@pytest.mark.parametrize("names", ["a,a,b", "a,,b", ",,", "x,y,x"])
def test_bad_names(abc, capsys, names):
    err = error_line(*run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--names", names))
    assert "--names" in err


def test_score_reference_with_no_words(tmp_path, capsys):
    write(tmp_path, r_txt="\n", h_txt="x y\n", e_txt="\n")
    # 0 reference words and 2 insertions: the WER is inf, as in pyrover.metrics.wer
    assert run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt")[1].splitlines()[-1].split()[-1] == "inf"
    assert pyrover.wer([""], ["x y"]) == float("inf")
    assert run(capsys, "score", tmp_path / "r.txt", tmp_path / "e.txt")[1].splitlines()[-1].split()[-1] == "0.00"


def test_empty_ctm_result_has_no_record(tmp_path, capsys):
    # m1 has 1 vote for "a" and 2 for no word; m2 has 2 votes for "b" and 1 for no word
    write(tmp_path, x_ctm="m1 1 0.0 0.3 a\n", y_ctm="m2 1 0.0 0.3 b\n", z_ctm="m2 1 0.0 0.3 b\n")
    code, out, _ = run(capsys, "combine", tmp_path / "x.ctm", tmp_path / "y.ctm", tmp_path / "z.ctm", "--format", "ctm")
    assert (code, out) == (0, "m2 1 0.000 0.300 b\n")


# every accepted class on every format

ALL_INPUT = {
    "text": {"a.txt": "the cat sat\nhello world\n", "b.txt": "the cat sad\nhello world\n", "c.txt": "a cat sat\nhello world\n"},
    "segments": {
        "a.tsv": "k\t0.0\t1.0\tthe cat\ng\t2.0\t3.0\thello world\n",
        "b.tsv": "k\t0.0\t1.0\tthe cat\ng\t2.0\t3.0\thello world\n",
        "c.tsv": "k\t0.0\t1.0\ta cat\ng\t2.0\t3.0\thello world\n",
    },
    "ctm": {
        "a.ctm": "m1 1 0.00 0.30 the 0.90\nm1 1 0.30 0.30 cat 0.80\n",
        "b.ctm": "m1 1 0.00 0.30 the 0.80\nm1 1 0.30 0.30 cat 0.70\n",
        "c.ctm": "m1 1 0.00 0.30 a 0.60\nm1 1 0.30 0.30 cat 0.90\n",
    },
}


def every_class():
    return [(fmt, name) for fmt in ("text", "segments", "ctm") for name in accepted_classes(fmt)]


@pytest.mark.parametrize("fmt, name", every_class())
def test_every_accepted_class_runs_on_its_format(tmp_path, capsys, fmt, name):
    write(tmp_path, **{k.replace(".", "_"): v for k, v in ALL_INPUT[fmt].items()})
    files = [tmp_path / k for k in ALL_INPUT[fmt]]
    code, out, err = run(capsys, "combine", *files, "--format", fmt, "--class", name)
    assert (code, err) == (0, "")
    (tmp_path / "out").write_text(out)
    if fmt == "text":
        assert len(out.splitlines()) == 2 and out.splitlines()[1] == "hello world"
    elif fmt == "segments":
        assert sorted(read_segments(tmp_path / "out")) == [("g", 2.0), ("k", 0.0)]
    else:
        assert [t.value for t in read_ctm(tmp_path / "out")[("m1", "1")].tokens] == ["the", "cat"]


def test_mbr_select_on_ctm_keeps_the_times_and_confidences_of_the_chosen_file(tmp_path, capsys):
    # x and y say "the cat" (distance 0 to each other, 2 to z); z says "a hat" (distance 2 to x and to y).
    # x and y tie at 2 in total, and the first file wins a tie.
    write(
        tmp_path,
        x_ctm="m1 1 0.10 0.20 the 0.9\nm1 1 0.30 0.20 cat 0.8\n",
        y_ctm="m1 1 0.00 0.30 the 0.7\nm1 1 0.30 0.30 cat 0.6\n",
        z_ctm="m1 1 0.00 0.30 a 0.5\nm1 1 0.30 0.30 hat 0.4\n",
    )
    code, out, _ = run(capsys, "combine", tmp_path / "x.ctm", tmp_path / "y.ctm", tmp_path / "z.ctm", "--format", "ctm", "--class", "MBRSelect")
    assert (code, out) == (0, "m1 1 0.100 0.200 the 0.9\nm1 1 0.300 0.200 cat 0.8\n")


# refusal messages, newlines and stdout without a descriptor

def test_refusal_names_the_reason_and_the_format(abc, capsys):
    err = error_line(*run(capsys, "combine", abc / "a.txt", "--class", "IROVER"))
    assert "class IROVER needs a fit on items with references: pyrover tune runs it, or use it from Python" in err and "accepted classes for text:" in err
    write(abc, a_ctm="m1 1 0.0 0.3 a\n")
    err = error_line(*run(capsys, "combine", abc / "a.ctm", "--format", "ctm", "--class", "IROVER"))
    assert "class IROVER needs a fit on items with references: pyrover tune runs it, or use it from Python" in err and "accepted classes for ctm:" in err
    err = error_line(*run(capsys, "combine", abc / "a.ctm", "--format", "ctm", "--class", "NoSuch"))
    assert "accepted classes for ctm:" in err


def test_reader_error_with_newline_is_one_line(abc, capsys, monkeypatch):
    def broken(path, fmt):
        raise ValueError("a\nb")

    monkeypatch.setattr(cli, "_read", broken)
    assert run(capsys, "combine", abc / "a.txt") == (2, "", "pyrover: error: a b\n")


def test_stdout_without_a_descriptor(abc, capsys, monkeypatch):
    class NoFd(io.StringIO):
        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(sys, "stdout", NoFd())
    assert main(["combine", str(abc / "a.txt")]) == 0

    class NoFdOther(io.StringIO):
        def write(self, text):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(sys, "stdout", NoFdOther())
    code = main(["combine", str(abc / "a.txt")])
    assert code == 2
    assert capsys.readouterr().err == "pyrover: error: cannot write to the standard output: No space left on device\n"


def test_label_rover_votes_by_position_and_refuses_unequal_lengths(tmp_path, capsys):
    write(tmp_path, a_txt="DT NN VB\n", b_txt="DT JJ VB\n", c_txt="DT NN NN\n")
    code, out, _ = run(capsys, "combine", *(tmp_path / f for f in ("a.txt", "b.txt", "c.txt")), "--class", "LabelROVER")
    # by hand: DT 3 votes; NN 2 against JJ 1; VB 2 against NN 1
    assert (code, out) == (0, "DT NN VB\n")
    write(tmp_path, d_txt="DT NN\n")
    code, _, err = run(capsys, "combine", tmp_path / "a.txt", tmp_path / "d.txt", "--class", "LabelROVER")
    assert code == 2 and err.count("\n") == 1 and err.startswith("pyrover: error: ")


@pytest.mark.parametrize("fmt", ["text", "segments", "ctm"])
def test_the_classes_that_take_no_weights(fmt):
    # by hand: LabelROVER weighs the sources by their qualities, and MajoritySelect and CharVote give each source one vote
    none = {name for name, a in accepted_classes(fmt).items() if not a.takes_weights}
    assert none == {"LabelROVER", "MajoritySelect"} | ({"CharVote"} if fmt != "ctm" else set())


def test_weights_with_a_class_that_takes_none_is_one_line(tmp_path, capsys):
    write(tmp_path, a_txt="DT NN\n", b_txt="DT JJ\n")
    err = error_line(*run(capsys, "combine", tmp_path / "a.txt", tmp_path / "b.txt", "--class", "LabelROVER", "--weights", "1,2"))
    assert err == "pyrover: error: class LabelROVER takes no --weights\n"


# tune

@pytest.fixture
def tri(tmp_path):
    # one word on each line; the references of lines 1 to 4 are x, x, x, n
    write(
        tmp_path,
        a_txt="y\nx\nz\nm\n",
        b_txt="x\nz\ny\nn\n",
        c_txt="z\ny\nx\no\n",
        r_txt="x\nx\nx\nn\n",
        g_txt="g1\ng2\ng3\ng4\n",
    )
    return tmp_path


def tri_args(tri, *more):
    return ["tune", tri / "a.txt", tri / "b.txt", tri / "c.txt", "--ref", tri / "r.txt", *more]


def table_rows(out):
    """The data rows of the fold table and the rows of the summary, as lists of cells."""
    fold_part, summary_part, _ = out.split("\n\n")
    return [l.split() for l in fold_part.splitlines()[1:]], summary_part.splitlines()


def test_tune_text_with_groups_and_a_grid(tri, capsys):
    code, out, err = run(capsys, *tri_args(tri, "--groups", tri / "g.txt", "--grid", "order=given,centroid"))
    assert (code, err) == (0, "")
    assert out.splitlines()[0].split() == ["held-out", "groups", "sources", "parameters", "train", "WER", "(%)", "held-out", "WER", "(%)"]
    # The fold order is the order of the SHA-256 digests of repr(group): 'g3' 4e31, 'g4' 5dc6, 'g1' 82ad, 'g2' 9685.
    # Errors of the sources a, b, c on lines 1 to 4: (1,0,1), (0,1,1), (1,1,0), (1,0,1).
    # With 3 different words in a slot, order=given takes the word of the best source; order=centroid takes the word
    # that sorts first (every summed distance is 2): x on lines 1 to 3 (right) and m on line 4 (wrong, the reference is n).
    # g3: train lines 1,2,4 give a 1+0+1=2, b 0+1+0=1, c 1+1+1=3: rank b,a,c. given: top b errs 0+1+0=1; centroid errs 0+0+1=1;
    #     tie goes to the first parameter, given. Train 1/3 = 33.33. Held line 3: b says y, the reference is x: 1/1 = 100.00.
    # g4: train lines 1,2,3: a 1+0+1=2, b 0+1+1=2, c 1+1+0=2: rank a,b,c. given: top a errs 1+0+1=2; centroid errs 0.
    #     Train 0/3 = 0.00. Held line 4: centroid says m, the reference is n: 100.00.
    # g1: train lines 2,3,4: a 0+1+1=2, b 1+1+0=2, c 1+0+1=2: rank a,b,c. given: a errs 0+1+1=2; centroid errs 0+0+1=1.
    #     Train 1/3 = 33.33. Held line 1: centroid says x: 0.00.
    # g2: train lines 1,3,4: a 1+1+1=3, b 0+1+0=1, c 1+0+1=2: rank b,c,a. given: b errs 0+1+0=1; centroid 0+0+1=1: given.
    #     Train 33.33. Held line 2: b says z, the reference is x: 100.00.
    rows, summary = table_rows(out)
    assert rows == [
        ["g3", "b,a,c", "order=given", "33.33", "100.00"],
        ["g4", "a,b,c", "order=centroid", "0.00", "100.00"],
        ["g1", "a,b,c", "order=centroid", "33.33", "0.00"],
        ["g2", "b,c,a", "order=given", "33.33", "100.00"],
    ]
    # held-out: 0+1+1+1 = 3 errors of 4 words = 75.00; in-sample: (1+0+1+1) of 12 words = 25.00
    # best single of each training part on its held-out line: g3 b 1, g4 a 1, g1 a 1, g2 b 1: 4 of 4 = 100.00
    # final: totals a 3, b 2, c 3: rank b,a,c. given: b errs 0+1+1+0 = 2; centroid errs 1: centroid
    assert [" ".join(l.split()) for l in summary] == [
        "held-out WER (%) 75.00",
        "in-sample WER (%) 25.00",
        "best single, held-out WER (%) 100.00",
        "best single system b",
        "final sources b,a,c",
        "final parameters order=centroid",
    ]
    items = [tune.Item([s, t, u], r, g) for s, t, u, r, g in zip("yxzm", "xzyn", "zyxo", "xxxn", ["g1", "g2", "g3", "g4"])]
    direct = tune.select(pyrover.ROVER, items, grid={"order": ["given", "centroid"]})
    assert [(f.held_out_groups, f.sources, f.params) for f in direct.folds] == [
        (("g3",), (1, 0, 2), {"order": "given"}),
        (("g4",), (0, 1, 2), {"order": "centroid"}),
        (("g1",), (0, 1, 2), {"order": "centroid"}),
        (("g2",), (1, 2, 0), {"order": "given"}),
    ]
    assert (direct.held_out_wer, direct.in_sample_wer, direct.best_single_held_out_wer) == (0.75, 0.25, 1.0)
    assert (direct.final.sources, direct.final.params) == ((1, 0, 2), {"order": "centroid"})


def test_tune_names_the_sources_in_the_rows(tri, capsys):
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "g.txt", "--grid", "order=given,centroid", "--names", "p,q,r"))
    rows, summary = table_rows(out)
    # the rows of the case above, with a, b, c named p, q, r
    assert [r[1] for r in rows] == ["q,p,r", "p,q,r", "p,q,r", "q,r,p"]
    assert summary[4].split() == ["final", "sources", "q,p,r"]


def test_tune_each_text_line_is_a_group_without_groups(tri, capsys):
    code, out, _ = run(capsys, *tri_args(tri))
    rows, summary = table_rows(out)
    # digests of repr: 4 -> 4b22, 3 -> 4e07, 1 -> 6b86, 2 -> d473
    assert [r[0] for r in rows] == ["4", "3", "1", "2"]
    assert all(r[2] == "-" for r in rows)


def test_tune_default_without_grid_has_no_parameters(tri, capsys):
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "g.txt"))
    rows, summary = table_rows(out)
    # ROVER() takes the word of the best source in a slot of 3 different words: the order=given choice of the first case.
    # Train errors of given there: g3 1 of 3, g4 2 of 3, g1 2 of 3, g2 1 of 3; the held-out words are all wrong.
    assert [r[1:] for r in rows] == [["b,a,c", "-", "33.33", "100.00"], ["a,b,c", "-", "66.67", "100.00"],
                                     ["a,b,c", "-", "66.67", "100.00"], ["b,c,a", "-", "33.33", "100.00"]]
    assert summary[5].split() == ["final", "parameters", "-"]


def test_tune_segments_group_is_the_recording(tmp_path, capsys):
    # ref: g 0.0 "e f"; k 0.0 "a b"; k 1.0 "c d". s1 errs on k 1.0 only; s2 errs on k 0.0 and g.
    # Digests of repr: 'g' 4d12, 'k' a738: fold g first.
    write(
        tmp_path,
        r_tsv="k\t0.0\t1.0\ta b\nk\t1.0\t2.0\tc d\ng\t0.0\t1.0\te f\n",
        s1_tsv="k\t0.0\t1.0\ta b\nk\t1.0\t2.0\tc x\ng\t0.0\t1.0\te f\n",
        s2_tsv="k\t0.0\t1.0\ta y\nk\t1.0\t2.0\tc d\ng\t0.0\t1.0\tz f\n",
    )
    code, out, err = run(capsys, "tune", tmp_path / "s1.tsv", tmp_path / "s2.tsv", "--ref", tmp_path / "r.tsv", "--format", "segments", "--ks", "2")
    assert (code, err) == (0, "")
    # hold g: train k: s1 0+1=1, s2 1+0=1: rank s1,s2; the vote takes s1 on a tie: 'a b' ok, 'c x' wrong: 1 of 4 = 25.00; held g: 'e f' ok 0.00
    # hold k: train g: s1 0, s2 1: rank s1,s2; vote 'e f' ok: 0.00; held k: 'a b' ok, 'c x' wrong: 1 of 4 = 25.00
    rows, summary = table_rows(out)
    assert rows == [["g", "s1,s2", "-", "25.00", "0.00"], ["k", "s1,s2", "-", "0.00", "25.00"]]
    # held-out 1 of 6 = 16.67; in-sample 1 of 6 = 16.67; best single s1 in both folds: 0 + 1 = 1 of 6 = 16.67
    assert [l.split()[-1] for l in summary] == ["16.67", "16.67", "16.67", "s1", "s1,s2", "-"]


def test_tune_ctm_group_is_the_waveform(tmp_path, capsys):
    # ref: m1/1 a; m2/1 b; m2/2 c. s1 errs on m2/1; s2 errs on m1/1 and m2/2. Digests: 'm1' 0e22, 'm2' 2ed6: m1 first.
    write(
        tmp_path,
        r_ctm="m1 1 0.00 0.30 a\nm2 1 0.00 0.30 b\nm2 2 0.00 0.30 c\n",
        s1_ctm="m1 1 0.00 0.30 a\nm2 1 0.00 0.30 x\nm2 2 0.00 0.30 c\n",
        s2_ctm="m1 1 0.00 0.30 y\nm2 1 0.00 0.30 b\nm2 2 0.00 0.30 z\n",
    )
    code, out, err = run(capsys, "tune", tmp_path / "s1.ctm", tmp_path / "s2.ctm", "--ref", tmp_path / "r.ctm", "--format", "ctm", "--ks", "2")
    assert (code, err) == (0, "")
    # hold m1: train m2: s1 1+0=1, s2 0+1=1: rank s1,s2; tie goes to s1: 'x' wrong, 'c' ok: 1 of 2 = 50.00; held m1: 'a' ok: 0.00
    # hold m2: train m1: s1 0, s2 1: rank s1,s2; 'a' ok: 0.00; held m2: 'x' wrong, 'c' ok: 1 of 2 = 50.00
    rows, summary = table_rows(out)
    assert rows == [["m1", "s1,s2", "-", "50.00", "0.00"], ["m2", "s1,s2", "-", "0.00", "50.00"]]
    # held-out 1 of 3 = 33.33; in-sample 1 of 3 = 33.33; best single s1: 0 + 1 = 1 of 3 = 33.33
    assert [l.split()[-1] for l in summary] == ["33.33", "33.33", "33.33", "s1", "s1,s2", "-"]


def test_tune_fitted_class_runs_on_every_fold(tmp_path, capsys):
    # every source equals the reference, so any fitted vote is exact: 0.00 in every row, and ties go to the first source
    for n in "abc":
        write(tmp_path, **{f"{n}_txt": "the cat sat\nhello world\nsee you\nbye now\n"})
    write(tmp_path, r_txt="the cat sat\nhello world\nsee you\nbye now\n", g_txt="u\nv\nw\nx\n")
    code, out, err = run(
        capsys, "tune", tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt", "--ref", tmp_path / "r.txt",
        "--groups", tmp_path / "g.txt", "--class", "BayesROVER",
    )
    assert (code, err) == (0, "")
    rows, summary = table_rows(out)
    assert len(rows) == 4
    assert sorted(r[0] for r in rows) == ["u", "v", "w", "x"]
    assert all(r[1:] == ["a,b,c", "-", "0.00", "0.00"] for r in rows)
    assert [l.split()[-1] for l in summary] == ["0.00", "0.00", "0.00", "a", "a,b,c", "-"]


def test_tune_empty_reference_error_rate_prints_inf(tmp_path, capsys):
    # the reference lines are empty and a source says one word on line 1: a fold with 0 reference words and 1 error is inf
    write(tmp_path, r_txt="\n\n\n", a_txt="w\n\n\n", b_txt="w\n\n\n", c_txt="\n\n\n")
    code, out, _ = run(capsys, "tune", tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt", "--ref", tmp_path / "r.txt")
    assert code == 0
    # lines 1, 2, 3 are 3 groups with 0 words: the vote of a, b, c on line 1 is 'w' (2 of 3): 1 error on 0 words
    rows, summary = table_rows(out)
    by_group = {r[0]: r for r in rows}
    assert by_group["1"][4] == "inf"
    assert by_group["2"][4] == "0.00"
    assert summary[0].split()[-1] == "inf"


# tune: errors

def tune_error(capsys, tri, *more, files=3):
    names = ["a.txt", "b.txt", "c.txt"][:files]
    return error_line(*run(capsys, "tune", *[tri / n for n in names], "--ref", tri / "r.txt", *more))


def test_tune_one_file(tri, capsys):
    assert "at least 2 files" in tune_error(capsys, tri, files=1)


def test_tune_needs_a_reference(tri, capsys):
    err = error_line(*run(capsys, "tune", tri / "a.txt", tri / "b.txt"))
    assert "--ref" in err


def test_tune_groups_with_the_wrong_line_count(tri, capsys):
    write(tri, g3_txt="g1\ng2\ng3\n")
    err = tune_error(capsys, tri, "--groups", tri / "g3.txt")
    assert "--groups has 3 lines for 4 lines" in err


def test_tune_groups_with_segments(tmp_path, capsys):
    write(tmp_path, r_tsv="k\t0.0\t1.0\ta\n", s1_tsv="k\t0.0\t1.0\ta\n", s2_tsv="k\t0.0\t1.0\tb\n", g_txt="g\n")
    err = error_line(*run(capsys, "tune", tmp_path / "s1.tsv", tmp_path / "s2.tsv", "--ref", tmp_path / "r.tsv", "--format", "segments", "--groups", tmp_path / "g.txt"))
    assert "--groups applies to the text format only" in err


@pytest.mark.parametrize("ks, message", [
    ("2,x", "--ks must be integers separated by commas"),
    ("", "--ks must be integers separated by commas"),
    ("4", "every k must be from 2 to the number of sources (3)"),
    ("1", "every k must be from 2 to the number of sources (3)"),
])
def test_tune_bad_ks(tri, capsys, ks, message):
    assert message in tune_error(capsys, tri, "--groups", tri / "g.txt", "--ks", ks)


def test_tune_two_files_need_ks(tri, capsys):
    assert "no size to try for 2 files: give --ks 2" in tune_error(capsys, tri, "--groups", tri / "g.txt", files=2)
    code, out, _ = run(capsys, "tune", tri / "a.txt", tri / "b.txt", "--ref", tri / "r.txt", "--groups", tri / "g.txt", "--ks", "2")
    assert code == 0


def test_tune_unknown_subsets(tri, capsys):
    assert "--subsets" in tune_error(capsys, tri, "--subsets", "some")


@pytest.mark.parametrize("grid, message", [
    (["order"], "--grid must be NAME=V1,V2,..."),
    (["=1,2"], "--grid must be NAME=V1,V2,..."),
    (["order="], "--grid order has no values"),
    (["order=given", "order=centroid"], "--grid order is given twice"),
    (["nosuch=1,2"], "nosuch"),
])
def test_tune_bad_grid(tri, capsys, grid, message):
    args = [x for g in grid for x in ("--grid", g)]
    assert message in tune_error(capsys, tri, "--groups", tri / "g.txt", *args)


def test_tune_unknown_parameter_is_the_error_of_the_class(tri, capsys):
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--grid", "nosuch=1,2")
    assert "class ROVER has no parameter nosuch" in err


def test_tune_a_bad_value_of_a_parameter_is_one_line(tri, capsys):
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--class", "MinRiskROVER", "--grid", "mbr=2")
    assert "mbr must be in [0, 1]" in err


@pytest.mark.parametrize("name, reason", [
    ("OneCoinROVER", "class OneCoinROVER needs a fit on items without references: use it from Python"),
    ("WeightedROVER", "class WeightedROVER needs one weight for each source: use it from Python"),
    ("AvgConfidenceROVER", "class AvgConfidenceROVER needs a confidence on each token: use --format ctm"),
    ("OracleROVER", "class OracleROVER needs the reference of each item: use it from Python"),
    ("WPDVWordROVER", "class WPDVWordROVER needs a fit on items with references and the words of each item, one for each label: use it from Python"),
    ("NoSuchROVER", "unknown class NoSuchROVER"),
])
def test_tune_refused_class(tri, capsys, name, reason):
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--class", name)
    assert reason in err
    assert "BayesROVER" in err and "IROVER" in err


def test_tune_one_group(tri, capsys):
    write(tri, one_txt="g\ng\ng\ng\n")
    assert "at least 2 groups are needed" in tune_error(capsys, tri, "--groups", tri / "one.txt")


def test_tune_one_fold(tri, capsys):
    assert "folds must be None or at least 2" in tune_error(capsys, tri, "--groups", tri / "g.txt", "--folds", "1")


def test_tune_more_folds_than_groups(tri, capsys):
    assert "4 groups are fewer than 5 folds" in tune_error(capsys, tri, "--groups", tri / "g.txt", "--folds", "5")


def test_tune_folds_group_the_groups(tri, capsys):
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "g.txt", "--folds", "2"))
    rows, _ = table_rows(out)
    # sorted by digest: g3, g4, g1, g2; fold 0 holds positions 0 and 2 (g3, g1), fold 1 holds g4 and g2
    assert [r[0] for r in rows] == ["g3,g1", "g4,g2"]


def test_tune_unequal_lines_and_extra_items(tri, capsys, tmp_path):
    write(tri, short_txt="x\nx\n")
    err = error_line(*run(capsys, "tune", tri / "a.txt", tri / "short.txt", "--ref", tri / "r.txt"))
    assert "unequal numbers of lines" in err
    write(tri, r_tsv="k\t0.0\t1.0\ta\n", s1_tsv="k\t0.0\t1.0\ta\nk\t1.0\t2.0\tb\n", s2_tsv="k\t0.0\t1.0\ta\n")
    err = error_line(*run(capsys, "tune", tri / "s1.tsv", tri / "s2.tsv", "--ref", tri / "r.tsv", "--format", "segments"))
    assert "is not in the reference" in err


def test_tune_names_count(tri, capsys):
    assert "--names gives 2 names for 3 files" in tune_error(capsys, tri, "--groups", tri / "g.txt", "--names", "p,q")


def test_tune_a_group_label_is_cut_at_40_characters(tri, capsys):
    write(tri, long_txt="a" * 45 + "\ng2\ng3\ng4\n")
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "long.txt"))
    labels = [r[0] for r in table_rows(out)[0]]
    assert "a" * 37 + "..." in labels
    assert all(len(l) <= 40 for l in labels)


# tune: defaults, the grid and the classes

def test_tune_parser_defaults():
    args = main_args("tune", "a", "b", "--ref", "r")
    assert (args.cls, args.format, args.subsets) == ("ROVER", None, "prefix")
    assert (args.groups, args.folds, args.ks, args.grid, args.names) == (None, None, None, None, None)
    args = main_args("tune", "a", "b", "--ref", "r", "--grid", "x=1", "--grid", "y=2", "--folds", "3", "--subsets", "all")
    assert (args.grid, args.folds, args.subsets) == (["x=1", "y=2"], 3, "all")


def test_grid_values_are_json_or_plain_text():
    assert _grid(["a=0.5,3,true,null,abc,\"q\"", "b=-1"]) == {"a": [0.5, 3, True, None, "abc", "q"], "b": [-1]}


def test_parameters_print_as_pairs():
    assert _params({}) == "-"
    assert _params({"a": 0.5, "b": True, "c": None, "d": "x", "e": 3}) == "a=0.5,b=true,c=null,d=x,e=3"


FIT_SET = {
    "BayesROVER", "IROVER", "NaiveBayesROVER", "PrecisionRecallROVER", "TagPairROVER", "TagPrecisionROVER", "TotPrecisionROVER",
    "WPDVROVER", "WPDVContextROVER", "MemoryBasedROVER", "WeightedCharVote", "WeightedWordVote", "BAYCOM",
}


@pytest.mark.parametrize("fmt", ["text", "segments", "ctm"])
def test_fit_classes(fmt):
    # by hand: they build with no argument and take fit(sources, references).
    # LabelROVER also fits, but combines with no fit, so it is an accepted class.
    # AgreementROVER and OneCoinROVER take no references; ClassAwareROVER needs classes.
    assert set(fit_classes(fmt)) == FIT_SET - ({"WeightedCharVote"} if fmt == "ctm" else set())  # its output holds spaces
    assert not FIT_SET & set(accepted_classes(fmt))


def test_docs_name_the_fit_classes():
    text = DOC.read_text(encoding="utf-8")
    assert all(name in text.split("## tune")[1].split("## classes")[0] for name in FIT_SET)
    assert "tune.md" in text.split("## tune")[1].split("## classes")[0]


def test_tune_a_group_label_of_40_characters_is_kept(tri, capsys):
    write(tri, long_txt="a" * 40 + "\n" + "b" * 41 + "\ng3\ng4\n")
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "long.txt"))
    labels = [r[0] for r in table_rows(out)[0]]
    assert "a" * 40 in labels
    assert "b" * 37 + "..." in labels


def test_tune_subsets_all_tries_every_subset(tri, capsys):
    # --ks 2: a pair votes with its better-ranked source on a tie, so its errors are the errors of that source.
    # Fold g2: train lines 1, 3, 4, rank b, c, a (b errs 1, c 2, a 3). prefix: the pair b,c with 1 error.
    # all: the pairs {a,b} and {b,c} both have 1 error and the same size, and the sorted tuple (0, 1) of {a,b} is the smaller.
    # The held line 2 gives b's word z for the reference x: 100.00. The train WER is 1 of 3 = 33.33.
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "g.txt", "--ks", "2"))
    assert [r for r in table_rows(out)[0] if r[0] == "g2"] == [["g2", "b,c", "-", "33.33", "100.00"]]
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "g.txt", "--ks", "2", "--subsets", "all"))
    assert [r for r in table_rows(out)[0] if r[0] == "g2"] == [["g2", "b,a", "-", "33.33", "100.00"]]


def test_tune_group_file_with_crlf(tri, capsys):
    (tri / "g.txt").write_bytes(b"g1\r\ng2\r\ng3\r\ng4\r\n")
    code, out, _ = run(capsys, *tri_args(tri, "--groups", tri / "g.txt"))
    assert code == 0 and "\r" not in out
    assert [l.split()[0] for l in out.split("\n\n")[0].splitlines()[1:]] == ["g3", "g4", "g1", "g2"]


# tune: a grid value that the class builds with but cannot run with

def test_tune_grid_value_that_fails_in_combine_is_one_line(tri, capsys):
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--grid", "gaps=3")
    assert "class ROVER refused the --grid values gaps=3: gaps takes a MemberGaps object" in err


def test_tune_error_in_combine_without_a_grid_is_a_traceback(tri, monkeypatch):
    class Broken:
        def combine(self, hyps):
            raise TypeError("broken combine")

    monkeypatch.setattr(cli, "catalogue", lambda: {"ROVER": Algorithm(Broken, "original", "vote", "")})
    with pytest.raises(TypeError, match="broken combine"):
        main(["tune", str(tri / "a.txt"), str(tri / "b.txt"), str(tri / "c.txt"), "--ref", str(tri / "r.txt"), "--groups", str(tri / "g.txt")])


def test_tune_type_error_in_init_of_a_known_name_says_refused(tri, capsys):
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--grid", "policies=1")
    assert "class ROVER refused the --grid values policies=1" in err
    assert "does not take" not in err


def test_tune_unknown_name_says_does_not_take(tri, capsys):
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--grid", "nosuch=1")
    assert "has no parameter nosuch" in err and "refused" not in err


def test_tune_groups_file_with_more_lines_than_the_reference(tri, capsys):
    write(tri, g5_txt="g1\ng2\ng3\ng4\ng5\n")
    assert "--groups has 5 lines for 4 lines" in tune_error(capsys, tri, "--groups", tri / "g5.txt")


def test_tune_grid_value_keeps_the_equal_sign(tri, capsys):
    assert "unknown order 'a=b'" in tune_error(capsys, tri, "--groups", tri / "g.txt", "--grid", "order=a=b")


def test_tune_attribute_error_with_a_grid_is_one_line_and_without_it_propagates(tri, capsys, monkeypatch):
    class Broken:
        def __init__(self, x=0):
            pass

        def combine(self, hyps):
            raise AttributeError("no attribute 'tokens'")

    monkeypatch.setattr(cli, "catalogue", lambda: {"ROVER": Algorithm(Broken, "original", "vote", "")})
    err = tune_error(capsys, tri, "--groups", tri / "g.txt", "--grid", "x=1,2")
    assert "class ROVER failed with the --grid values x=1,2: no attribute 'tokens'" in err
    with pytest.raises(AttributeError):
        main(["tune", str(tri / "a.txt"), str(tri / "b.txt"), str(tri / "c.txt"), "--ref", str(tri / "r.txt"), "--groups", str(tri / "g.txt")])


# a no-break space is part of a word in a segment file and in a CTM file

NBSP_FILES = {
    "segments": ("tsv", "r1\t0\t1\t10\xa0000 a\nr2\t0\t1\t10\xa0000 b\n"),
    "ctm": ("ctm", "r1 1 0 0.5 10\xa0000\nr1 1 0.5 0.5 a\nr2 1 0 0.5 10\xa0000\nr2 1 0.5 0.5 b\n"),
}


@pytest.mark.parametrize("fmt, cls", [("segments", "ROVER"), ("segments", "CharROVER"), ("ctm", "ROVER")])
def test_tune_counts_a_word_with_a_no_break_space_as_one_word(tmp_path, capsys, fmt, cls):
    suffix, text = NBSP_FILES[fmt]
    for name in ("n1", "n2", "nref"):
        (tmp_path / f"{name}.{suffix}").write_text(text, encoding="utf-8")
    code, out, err = run(
        capsys, "tune", tmp_path / f"n1.{suffix}", tmp_path / f"n2.{suffix}", "--ref", tmp_path / f"nref.{suffix}",
        "--format", fmt, "--ks", "2", "--class", cls,
    )
    assert (code, err) == (0, "")
    # the files are equal: the vote and the best single system have no error
    assert [line.split()[-1] for line in out.splitlines() if "held-out WER" in line and "groups" not in line] == ["0.00", "0.00"]


def test_tune_with_a_vote_on_characters_counts_its_errors_in_words(tmp_path, capsys):
    # the vote of equal files is "a cot" and "the cat"; against "a cat" and "the cat" that is 1 error in 4 words
    write(tmp_path, h1_txt="a cot\nthe cat\n", h2_txt="a cot\nthe cat\n", ref_txt="a cat\nthe cat\n")
    code, out, _ = run(capsys, "tune", tmp_path / "h1.txt", tmp_path / "h2.txt", "--ref", tmp_path / "ref.txt", "--ks", "2", "--class", "CharROVER")
    assert code == 0
    assert [line.split()[-1] for line in out.splitlines() if "held-out WER" in line and "groups" not in line] == ["25.00", "25.00"]


# the standard output is UTF-8

@pytest.mark.parametrize("env", [
    {"PYTHONIOENCODING": "cp1252"},
    {"PYTHONIOENCODING": "ascii"},
    {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
], ids=["cp1252", "ascii", "c-locale"])
def test_standard_output_is_utf8(tmp_path, env):
    for name in ("u.txt", "v.txt"):
        (tmp_path / name).write_text("é ő b\n", encoding="utf-8")
    base = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8", "LANG", "LC_ALL", "LC_CTYPE")}
    r = subprocess.run(
        [sys.executable, "-m", "pyrover", "combine", str(tmp_path / "u.txt"), str(tmp_path / "v.txt")],
        capture_output=True, env={**base, **env},
    )
    assert (r.returncode, r.stdout, r.stderr) == (0, "é ő b\n".encode("utf-8"), b"")


def test_a_captured_standard_output_without_an_encoding_still_works(abc, monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert main(["combine", str(abc / "a.txt"), str(abc / "b.txt"), str(abc / "c.txt")]) == 0
    assert out.getvalue() == "the cat sat\nhello world\n"


@pytest.mark.skipif(sys.platform != "linux", reason="needs a file name that is not UTF-8")
def test_a_file_name_that_is_not_utf8_is_written_with_an_escape(tmp_path, capsys):
    odd = tmp_path / os.fsdecode(b"s\xff.txt")
    odd.write_text("a\n")
    (tmp_path / "t.txt").write_text("a\n")
    code, out, err = run(capsys, "diagnose", odd, tmp_path / "t.txt")
    assert (code, err) == (0, "")
    assert "s\\udcff" in out


# two files with one stem

def test_equal_stems_name_the_systems_by_their_paths(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder in ("s1", "s2"):
        Path(folder).mkdir()
        Path(folder, "out.txt").write_text("a b\nc d\n")
    Path("third.txt").write_text("a b\nc d\n")
    code, out, _ = run(capsys, "diagnose", "s1/out.txt", "s2/out.txt", "third.txt")
    assert code == 0
    assert [line.split()[:2] for line in out.splitlines()[1:]] == [
        ["s1/out.txt", "s2/out.txt"], ["s1/out.txt", "third"], ["s2/out.txt", "third"],
    ]
    code, out, _ = run(capsys, "tune", "s1/out.txt", "s2/out.txt", "--ref", "third.txt", "--ks", "2")
    assert code == 0
    assert out.splitlines()[-4].split() == ["final", "sources", "s1/out.txt,s2/out.txt"]


def test_a_path_given_twice_is_still_accepted(abc, capsys):
    code, out, _ = run(capsys, "combine", abc / "a.txt", abc / "a.txt")
    assert (code, out) == (0, "the cat sat\nhello world\n")


# an encoding error names the file and the line

@pytest.mark.parametrize("fmt, data, line", [
    ("text", b"ok\nok\ncaf\xe9\n", 3),
    ("text", b"one\rstill one\ncaf\xe9\n", 2),  # the text format ends a line at a line feed only
    ("segments", b"k\t0\t1\tok\nk\t1\t2\tcaf\xe9\n", 2),
    ("ctm", b"\xef\xbb\xbfm 1 0 1 ok\rm 1 1 1 caf\xe9\n", 2),
])
def test_an_encoding_error_names_the_file_and_the_line(tmp_path, capsys, fmt, data, line):
    path = tmp_path / "lat.txt"
    path.write_bytes(data)
    err = error_line(*run(capsys, "combine", path, "--format", fmt))
    assert f"{path}, line {line}: not valid utf-8" in err


# the names of the systems always differ

@pytest.mark.parametrize("files, names", [
    (["out.txt", "s/out.txt", "out.txt.txt"], ["out.txt", "s/out.txt", "out.txt.txt"]),
    (["out.txt", "out.txt"], ["out.txt", "out.txt#2"]),
    (["a.txt", "a.txt", "s/a.txt"], ["a.txt", "a.txt#2", "s/a.txt"]),
])
def test_the_names_of_the_systems_differ_in_every_case(tmp_path, capsys, monkeypatch, files, names):
    monkeypatch.chdir(tmp_path)
    Path("s").mkdir()
    for f in files:
        Path(f).write_text("a b\n")
    code, out, _ = run(capsys, "diagnose", *files)
    assert code == 0
    pairs = [line.split()[:2] for line in out.splitlines()[1:]]
    assert pairs == [[a, b] for i, a in enumerate(names) for b in names[i + 1:]]


def test_tune_counts_no_word_in_an_empty_output_of_characters(tmp_path, capsys):
    # item r2 has no words in the reference and in the systems: no error, so the held-out WER of its fold is 0
    for name in ("h1", "h2", "ref"):
        (tmp_path / f"{name}.tsv").write_text("r1\t0\t1\ta\nr2\t0\t1\t\n", encoding="utf-8")
    code, out, _ = run(
        capsys, "tune", tmp_path / "h1.tsv", tmp_path / "h2.tsv", "--ref", tmp_path / "ref.tsv",
        "--format", "segments", "--ks", "2", "--class", "CharROVER",
    )
    assert code == 0
    assert [line.split()[-1] for line in out.splitlines() if "held-out WER" in line and "groups" not in line] == ["0.00", "0.00"]
    assert "inf" not in out


# combine with the choice of tune

def printed_command(out):
    """The arguments of the last line that `tune` prints."""
    words = shlex.split(out.splitlines()[-1])
    assert words[0] == "pyrover"
    return words[1:]


@pytest.mark.parametrize("grid, options, expected", [
    # final sources b,a,c in both cases (test_tune_text_with_groups_and_a_grid). On 3 different words, order=given takes
    # the word of the first file, b, and order=centroid takes the word that sorts first.
    ([], ["--class", "ROVER"], "x\nz\ny\nn\n"),
    (["--grid", "order=given,centroid"], ["--class", "ROVER", "--param", "order=centroid"], "x\nx\nx\nm\n"),
])
def test_tune_prints_the_combine_command_of_its_choice(tri, capsys, grid, options, expected):
    _, out, _ = run(capsys, *tri_args(tri, *grid))
    command = printed_command(out)
    assert command == ["combine", *options, "--", str(tri / "b.txt"), str(tri / "a.txt"), str(tri / "c.txt")]
    assert run(capsys, *command) == (0, expected, "")
    items = [tune.Item([s, t, u], r, i) for i, (s, t, u, r) in enumerate(zip("yxzm", "xzyn", "zyxo", "xxxn"), 1)]
    final = tune.select(pyrover.ROVER, items, grid={"order": ["given", "centroid"]} if grid else None).final
    engine = pyrover.ROVER(**final.params)
    assert "".join(engine.combine([it.sources[i] for i in final.sources]).text + "\n" for it in items) == expected


def test_the_printed_command_keeps_the_format_the_names_and_quoted_paths(tmp_path, capsys):
    folder = tmp_path / "my files"
    folder.mkdir()
    write(
        folder,
        r_ctm="m1 1 0.0 0.3 cat\nm2 1 0.0 0.3 cat\n",
        p_ctm="m1 1 0.0 0.3 hat 0.2\nm2 1 0.0 0.3 hat 0.2\n",
        q_ctm="m1 1 0.0 0.3 cat 0.9\nm2 1 0.0 0.3 cat 0.9\n",
    )
    _, out, _ = run(
        capsys, "tune", folder / "p.ctm", folder / "q.ctm", "--ref", folder / "r.ctm", "--format", "ctm", "--ks", "2",
        "--class", "MaxConfidenceROVER", "--grid", "alpha=0.5,1", "--grid", "null_conf=0.25", "--names", "one,two",
    )
    command = printed_command(out)
    # q has no error, so it comes first; both values of alpha are right with q first, and the first value wins
    assert command == [
        "combine", "--class", "MaxConfidenceROVER", "--param", "alpha=0.5", "--param", "null_conf=0.25", "--names=two,one",
        "--format", "ctm", "--", str(folder / "q.ctm"), str(folder / "p.ctm"),
    ]
    assert run(capsys, *command) == (0, "m1 1 0.000 0.300 cat 0.9\nm2 1 0.000 0.300 cat 0.9\n", "")


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
@pytest.mark.parametrize("names", [[], ["--names=y,-x,z"]])
def test_the_printed_command_runs_in_a_shell_with_leading_dashes(tmp_path, capsys, monkeypatch, names):
    monkeypatch.chdir(tmp_path)
    # as in the fixture tri, the final sources are the second file, the first and the third
    for name, words in {"a.txt": "yxzm", "-b.txt": "xzyn", "c.txt": "zyxo", "r.txt": "xxxn"}.items():
        Path(name).write_text("".join(w + "\n" for w in words))
    code, out, _ = run(capsys, "tune", "--ref", "r.txt", *names, "--", "a.txt", "-b.txt", "c.txt")
    assert code == 0
    script = 'pyrover() { "$PYTHON" -m pyrover "$@"; }\n' + out.splitlines()[-1]
    r = subprocess.run(["sh", "-c", script], capture_output=True, text=True, env={**os.environ, "PYTHON": sys.executable})
    assert (r.returncode, r.stdout, r.stderr) == (0, "x\nz\ny\nn\n", "")


@pytest.mark.parametrize("options", [["--class", "StarROVER"], ["--class", "ROVER", "--grid", "order=canonical"]])
def test_the_printed_command_keeps_the_names_of_equal_stems(tmp_path, capsys, monkeypatch, options):
    # zz/out and s have the same words, so the source name orders them: s before zz/out.ctm, and s gives the times.
    # b/out is wrong and not chosen. Without it, zz/out gets the name out, which sorts before s.
    monkeypatch.chdir(tmp_path)
    for path, record in {"zz/out.ctm": "0.1 0.3 cat 0.5", "s.ctm": "0.0 0.3 cat 0.9", "b/out.ctm": "0.0 0.3 hat 0.9", "r.ctm": "0.0 0.3 cat"}.items():
        Path(path).parent.mkdir(exist_ok=True)
        Path(path).write_text(f"m1 1 {record}\nm2 1 {record}\n")
    _, out, _ = run(capsys, "tune", "zz/out.ctm", "s.ctm", "b/out.ctm", "--ref", "r.ctm", "--format", "ctm", "--ks", "2", *options)
    command = printed_command(out)
    assert "--names=zz/out.ctm,s" in command
    assert run(capsys, *command) == (0, "m1 1 0.000 0.300 cat 0.9\nm2 1 0.000 0.300 cat 0.9\n", "")


def test_the_printed_command_gives_one_name_option_for_each_name_with_a_comma(tri, capsys, monkeypatch):
    monkeypatch.chdir(tri)
    _, out, _ = run(capsys, "tune", "a.txt", "b.txt", "c.txt", "--ref", "r.txt", "--name", "p", "--name", "q,x", "--name", "r")
    command = printed_command(out)
    # the final sources are the second file, the first and the third
    assert command == ["combine", "--class", "ROVER", "--name=q,x", "--name=p", "--name=r", "--", "b.txt", "a.txt", "c.txt"]
    assert run(capsys, *command) == (0, "x\nz\ny\nn\n", "")


def test_the_printed_command_keeps_a_path_with_a_comma_that_is_a_name(tri, capsys, monkeypatch):
    monkeypatch.chdir(tri)
    for folder, source in (("p,q", "b.txt"), ("z", "c.txt")):
        Path(folder).mkdir()
        shutil.copy(source, Path(folder, "out.txt"))
    _, out, _ = run(capsys, "tune", "a.txt", "p,q/out.txt", "z/out.txt", "--ref", "r.txt", "--ks", "2")
    command = printed_command(out)
    chosen = command[command.index("--") + 1 :]
    assert chosen == ["p,q/out.txt", "a.txt"]
    # "p,q/out.txt" is the name of that file in the run, because two files have the stem out
    assert [w for w in command if w.startswith("--name")] == ["--name=p,q/out.txt", "--name=a"]
    assert run(capsys, *command)[0] == 0


def test_tune_of_a_fitted_class_prints_no_command(tri, capsys):
    _, out, _ = run(capsys, *tri_args(tri, "--class", "BayesROVER"))
    assert out.splitlines()[-1] == "no combine command: BayesROVER needs a fit, and combine runs no fit"


def test_a_parameter_changes_the_vote(abc, capsys):
    # sat, sad and null have 1 vote each, and ROVER takes sat from the first file; with a null penalty of 5 the null wins
    write(abc, d_txt="the cat\nhello world\n")
    files = [abc / "a.txt", abc / "b.txt", abc / "d.txt"]
    assert run(capsys, "combine", *files)[1].splitlines()[0] == "the cat sat"
    code, out, _ = run(capsys, "combine", *files, "--class", "MinRiskROVER", "--param", "mbr=0", "--param", "null_penalty=5")
    assert (code, out.splitlines()[0]) == (0, "the cat")


@pytest.mark.parametrize("params, message", [
    (["order"], "--param must be NAME=VALUE, got 'order'"),
    (["=1"], "--param must be NAME=VALUE, got '=1'"),
    (["order="], "--param must be NAME=VALUE, got 'order='"),
    (["order=given", "order=centroid"], "--param order is given twice"),
    (["nosuch=1"], "class ROVER has no parameter nosuch"),
    (["order=best"], "unknown order 'best'"),
    (["gaps=3"], "class ROVER refused the --param values gaps=3: gaps takes a MemberGaps object"),
])
@pytest.mark.parametrize("command", [["combine"], ["inspect", "--item", "1"]])
def test_bad_parameters_are_one_line(abc, capsys, command, params, message):
    args = [x for p in params for x in ("--param", p)]
    assert message in error_line(*run(capsys, *command, abc / "a.txt", abc / "b.txt", abc / "c.txt", *args))


@pytest.mark.parametrize("args, message", [
    (["--param", "detokenizer=x"], "detokenizer of class ROVER needs a Python object, which --param and --grid cannot give"),
    (["--param", "aligner=x"], "aligner of class ROVER needs a Python object, which --param and --grid cannot give"),
    (["--class", "StarROVER", "--param", "cost=x"], "cost of class StarROVER needs a Python object, which --param and --grid cannot give"),
    (["--param", "voter=3"], "class ROVER refused the --param values voter=3: voter takes a Voter object"),
])
def test_a_parameter_of_the_wrong_type_is_one_line(abc, capsys, args, message):
    assert message in error_line(*run(capsys, "combine", abc / "a.txt", abc / "b.txt", *args))


def test_weights_given_twice_is_one_line(abc, capsys):
    files = [abc / "a.txt", abc / "b.txt"]
    err = error_line(*run(capsys, "combine", *files, "--weights", "1,3", "--param", "weights=[5,1]"))
    assert "give the weights once: --weights or --param weights=" in err
    # b weighs 3 against 1
    assert run(capsys, "combine", *files, "--param", "weights=[1,3]") == (0, "the cat sad\nhello word\n", "")


def test_a_type_error_without_a_parameter_is_a_defect_and_propagates(abc, monkeypatch):
    def broken(self, hyps, weights=None):
        raise TypeError("defect")

    monkeypatch.setattr(pyrover.ROVER, "combine", broken)
    with pytest.raises(TypeError, match="defect"):
        main(["combine", str(abc / "a.txt")])


def test_inspect_takes_the_parameters(tri, capsys):
    files = [tri / "b.txt", tri / "a.txt", tri / "c.txt"]
    assert "slot 0: z " in run(capsys, "inspect", *files, "--item", "2")[1]
    assert "slot 0: x " in run(capsys, "inspect", *files, "--item", "2", "--param", "order=centroid")[1]


@pytest.mark.parametrize("value", [0.1, -3, True, None, "centroid", "3", "true", "", '"q"', "a b", "a=b", [1, "x"], 1e300, "é"])
def test_a_printed_parameter_reads_back_as_the_same_value(value):
    (pair,) = cli._pairs({"p": value})
    got = cli._given_params([pair])["p"]
    assert (got, type(got)) == (value, type(value))


# items that do not match, and a forgotten format

def warning_line(err):
    assert err.startswith("pyrover: warning: ")
    assert err.count("\n") == 1
    return err


def ctm(*names):
    return "".join(f"{n} 1 0.0 0.5 go\n" for n in names)


def test_waveform_names_that_never_match_give_one_warning(tmp_path, capsys):
    write(tmp_path, a_ctm=ctm("u1", "u2"), b_ctm=ctm("u1.wav", "u2.wav"), c_ctm=ctm("s-1", "s-2"))
    files = [tmp_path / f"{n}.ctm" for n in "abc"]
    code, out, err = run(capsys, "combine", *files, "--format", "ctm")
    assert (code, out) == (0, "")
    warning_line(err)
    assert "6 of 6 items are in one file only" in err
    for path, key in zip(files, ["u1:1", "u1.wav:1", "s-1:1"]):
        assert f"{path} 2 of 2 (a key: '{key}')" in err


def test_one_file_with_other_names_is_found(tmp_path, capsys):
    write(tmp_path, a_ctm=ctm("u1", "u2"), b_ctm=ctm("u1", "u2"), c_ctm=ctm("s-1", "s-2"))
    code, out, err = run(capsys, "combine", *[tmp_path / f"{n}.ctm" for n in "abc"], "--format", "ctm")
    assert (code, out) == (0, "u1 1 0.000 0.500 go\nu2 1 0.000 0.500 go\n")
    assert "2 of 4 items" in warning_line(err)
    assert f"{tmp_path / 'a.ctm'} 0 of 2 (a key: 'u1:1')" in err and f"{tmp_path / 'c.ctm'} 2 of 2 (a key: 's-1:1')" in err


def test_segment_starts_that_differ_give_a_warning(tmp_path, capsys):
    # the first segment starts at 0.0 in both files, the 2 others do not match: 2 of 3 items of each file
    write(tmp_path, a_tsv="k\t0.0\t1.0\tgo\nk\t1.5\t2.0\tgo\nk\t3.0\t4.0\tgo\n", b_tsv="k\t0.0\t1.0\tgo\nk\t1.52\t2.0\tgo\nk\t3.01\t4.0\tgo\n")
    code, out, err = run(capsys, "combine", tmp_path / "a.tsv", tmp_path / "b.tsv", "--format", "segments")
    assert code == 0
    assert "4 of 5 items" in warning_line(err) and "'k@1.5'" in err and "'k@1.52'" in err


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_an_empty_file_of_two_gives_a_warning(tmp_path, capsys, order):
    write(tmp_path, a_ctm="", b_ctm=ctm("u1", "u2"))
    code, _, err = run(capsys, "combine", *[tmp_path / f"{n}.ctm" for n in order], "--format", "ctm")
    assert code == 0
    assert f"no items in {tmp_path / 'a.ctm'}: every item is empty there" in warning_line(err)


@pytest.mark.parametrize("a, b, c", [
    (("u1", "u2", "u3"), ("u1", "u2", "u3"), ("u1", "u2", "u3")),
    (("u1", "u2", "u3"), ("u1", "u3"), ("u1", "u2", "u3")),  # b lacks one item
    (("u1", "u2", "u3"), ("u1",), ("u2",)),  # each file lacks items, and u3 is in one file: 1 of 3
    (("u1", "u2"), ("u1",), ("u1",)),  # exactly half of the items of a
    (("u1", "u2"), ("u1", "u3"), ("u1",)),  # exactly half of the items of a and of b
])
def test_missing_items_give_no_warning(tmp_path, capsys, a, b, c):
    write(tmp_path, a_ctm=ctm(*a), b_ctm=ctm(*b), c_ctm=ctm(*c))
    code, _, err = run(capsys, "combine", *[tmp_path / f"{n}.ctm" for n in "abc"], "--format", "ctm")
    assert (code, err) == (0, "")


def test_the_reference_is_no_match_for_an_item(tmp_path, capsys):
    # the reference has both items, but each system has an item that the other lacks
    write(tmp_path, r_ctm=ctm("u1", "u2"), a_ctm=ctm("u1"), b_ctm=ctm("u2"))
    files = [tmp_path / "a.ctm", tmp_path / "b.ctm", "--ref", tmp_path / "r.ctm", "--format", "ctm"]
    for command in (["tune", *files, "--ks", "2"], ["diagnose", *files]):
        code, _, err = run(capsys, *command)
        assert code == 0
        assert "2 of 2 items" in warning_line(err) and str(tmp_path / "r.ctm") not in err


def test_one_file_has_nothing_to_match(tmp_path, capsys):
    write(tmp_path, a_ctm=ctm("u1"), r_ctm=ctm("u1", "u2", "u3"))
    assert run(capsys, "combine", tmp_path / "a.ctm", "--format", "ctm")[2] == ""
    assert run(capsys, "score", tmp_path / "r.ctm", tmp_path / "a.ctm", "--format", "ctm")[2] == ""


def test_ctm_files_read_as_text_give_a_warning(tmp_path, capsys):
    write(tmp_path, a_ctm="u1 1 0.00 0.30 the 0.9\nu1 1 .3 3e-1 cat 1\n", b_ctm="u1 1 0.00 0.30 the\nu1 1 0.30 0.30 hat\n")
    code, out, err = run(capsys, "combine", tmp_path / "a.ctm", tmp_path / "b.ctm", "--format", "text")
    assert code == 0 and out.count("\n") == 2
    assert "--format ctm" in warning_line(err)
    assert "looks like a CTM record" in err
    assert "--format ctm" in warning_line(run(capsys, "score", tmp_path / "a.ctm", tmp_path / "b.ctm", "--format", "text")[2])


def test_a_record_with_negative_numbers_looks_like_a_ctm(tmp_path, capsys):
    write(tmp_path, a_ctm="u1 1 -0.10 0.30 the -2.5\n")  # a log probability as the confidence
    assert "--format ctm" in warning_line(run(capsys, "combine", tmp_path / "a.ctm", "--format", "text")[2])


@pytest.mark.parametrize("line", ["the cat sat on it", "u1 1 0.00 0.30", "u1 1 0.00 x the", "u1 1 0.00 0.30 the high", "u1 1 0 1 the 1 2", ""])
def test_one_line_that_is_no_record_gives_no_warning(tmp_path, capsys, line):
    write(tmp_path, a_txt=f"u1 1 0.00 0.30 the\n{line}\n", b_txt="u1 1 0.00 0.30 the\nu1 1 0.30 0.30 hat\n")
    code, _, err = run(capsys, "combine", tmp_path / "a.txt", tmp_path / "b.txt")
    assert (code, err) == (0, "")


def test_unequal_ctm_files_read_as_text_name_the_format(tmp_path, capsys):
    write(tmp_path, a_ctm=ctm("u1", "u2"), b_ctm=ctm("u1"), a_txt="x\ny\n", b_txt="x\n")
    assert "--format ctm" in error_line(*run(capsys, "combine", tmp_path / "a.ctm", tmp_path / "b.ctm", "--format", "text"))
    assert "--format" not in error_line(*run(capsys, "combine", tmp_path / "a.txt", tmp_path / "b.txt"))


# Ctrl-C and an output that stops early

def default_sigint():
    """In a child: a shell that starts the tests in the background makes its children ignore SIGINT."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def reader_sleeps(pipe) -> bool:
    """Another process has the pipe open and sleeps. The open is over then, so it sleeps in its read."""
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        pid = int(fd.split("/")[2])
        try:
            if pid != os.getpid() and os.readlink(fd) == os.path.realpath(pipe):
                return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "S"
        except OSError:  # the process or the file is gone
            continue
    return False


def open_for_the_reader(pipe):
    """The write end of a named pipe, given when the command waits in its read of the other end.

    A SIGINT between the open and the read of the command is lost in the read, and the command hangs."""
    deadline = time.monotonic() + 60
    while True:
        try:
            end = open(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK), "w")
            break
        except OSError as e:
            if e.errno != errno.ENXIO or time.monotonic() > deadline:
                raise
        time.sleep(0.05)
    if not os.path.exists("/proc/self/fd"):
        time.sleep(0.5)
        return end
    while not reader_sleeps(pipe):
        assert time.monotonic() < deadline, "the command does not wait in its read"
        time.sleep(0.01)
    return end


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a named pipe")
def test_ctrl_c_is_one_line_and_ends_by_the_signal(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    target = tmp_path / "out.txt"
    proc = subprocess.Popen(
        [sys.executable, "-m", "pyrover", "combine", str(tmp_path / "pipe"), "--output", str(target)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=default_sigint,
    )
    try:
        with open_for_the_reader(tmp_path / "pipe"):
            proc.send_signal(signal.SIGINT)
            out, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    assert (proc.returncode, out, err) == (-signal.SIGINT, b"", b"pyrover: interrupted\n")
    assert not target.exists()


@pytest.mark.skipif(not (hasattr(os, "mkfifo") and shutil.which("bash")), reason="needs a named pipe and bash")
@pytest.mark.parametrize("redirect, shown", [("", b"pyrover: interrupted\n"), ("2>/dev/full", b"")])
def test_one_ctrl_c_stops_a_shell_loop(tmp_path, redirect, shown):
    if redirect and not os.path.exists("/dev/full"):
        pytest.skip("needs /dev/full")
    os.mkfifo(tmp_path / "pipe")
    loop = 'for i in 1 2 3; do "$0" -m pyrover combine "$1" REDIRECT; echo "after $i"; done; echo end'.replace("REDIRECT", redirect)
    proc = subprocess.Popen(
        ["bash", "-c", loop, sys.executable, str(tmp_path / "pipe")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, preexec_fn=default_sigint,
    )
    try:
        with open_for_the_reader(tmp_path / "pipe"):
            os.killpg(proc.pid, signal.SIGINT)  # as a terminal does
            out, err = proc.communicate(timeout=60)
    finally:
        if proc.returncode is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert (proc.returncode, out, err) == (-signal.SIGINT, b"", shown)


def test_ctrl_c_during_the_write_leaves_no_output_file(abc, capsys, monkeypatch):
    class Stopped(io.TextIOWrapper):
        def write(self, text):
            super().write(text[:4])
            self.flush()
            assert os.path.getsize(target) == 4
            raise KeyboardInterrupt

    target = abc / "out.txt"
    monkeypatch.setattr(io, "open", lambda path, mode, *a, **k: Stopped(open(path, "wb"), encoding="utf-8"))
    monkeypatch.setattr(cli, "open", io.open, raising=False)
    with pytest.raises(KeyboardInterrupt):  # `main` lets it through to a Python program
        main(["combine", str(abc / "a.txt"), "--output", str(target)])
    assert not target.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="needs a limit on the file size")
@pytest.mark.parametrize("lines, limit", [(3000, 4096), (1, 4)])  # the error comes in the write, or in the flush
@pytest.mark.parametrize("link", [False, True])
def test_a_failed_write_leaves_no_output_file(tmp_path, lines, limit, link):
    import resource

    (tmp_path / "a.txt").write_text("word one two\n" * lines)
    target = tmp_path / "out.txt"
    if link:
        target.symlink_to(tmp_path / "real.txt")
    r = subprocess.run(
        [sys.executable, "-B", "-m", "pyrover", "combine", str(tmp_path / "a.txt"), "--output", str(target)],
        capture_output=True, text=True, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit)),
    )
    assert r.returncode == 2
    assert r.stderr.startswith(f"pyrover: error: cannot write {target}: ") and r.stderr.count("\n") == 1
    assert not target.exists() and not (tmp_path / "real.txt").exists()


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_a_failed_write_to_a_device_keeps_the_device(abc, capsys, monkeypatch):
    removed = []
    monkeypatch.setattr(os, "unlink", removed.append)
    err = error_line(*run(capsys, "combine", abc / "a.txt", "--output", "/dev/full"))
    assert os.strerror(errno.ENOSPC) in err
    assert removed == []


# one file

@pytest.mark.parametrize("name", sorted(accepted_classes("text")))
def test_one_file_gives_the_words_of_that_file(tmp_path, capsys, name):
    write(tmp_path, a_txt="the cat  sat\n\nhello world\n")
    assert run(capsys, "combine", tmp_path / "a.txt", "--class", name) == (0, "the cat sat\n\nhello world\n", "")


# score --interval

def interval_rows(out):
    return [" ".join(l.split()) for l in out.split("\n\n")[1].splitlines()]


def test_score_interval_resamples_the_lines(tmp_path, capsys):
    # segments (2 words, 0 errors) and (2 words, 1 error): a sample has a WER of 0 or 50 % in 1 case of 4 each
    write(tmp_path, r_txt="a b\nc d\n", h_txt="a b\nc x\n")
    plain = run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt")[1]
    code, out, err = run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt", "--interval")
    assert (code, err) == (0, "")
    assert out.startswith(plain + "\n")
    assert interval_rows(out) == ["95 % interval, low (%) 0.00", "95 % interval, high (%) 50.00", "groups 2"]
    per_item = run(capsys, "score", tmp_path / "r.txt", tmp_path / "h.txt", "--interval", "--per-item")[1]
    assert interval_rows(per_item) == interval_rows(out)


def test_score_interval_with_groups(tmp_path, capsys):
    # one error in each group of 2 words: every sample has a WER of 50 %. The lines alone give 0 and 100 %.
    write(tmp_path, r_txt="a\nb\nc\nd\n", h_txt="a\nx\nc\nx\n", g_txt="p\np\nq\nq\n")
    args = ["score", tmp_path / "r.txt", tmp_path / "h.txt", "--interval"]
    assert interval_rows(run(capsys, *args)[1]) == ["95 % interval, low (%) 0.00", "95 % interval, high (%) 100.00", "groups 4"]
    assert interval_rows(run(capsys, *args, "--groups", tmp_path / "g.txt")[1]) == [
        "95 % interval, low (%) 50.00", "95 % interval, high (%) 50.00", "groups 2",
    ]


def test_score_interval_groups_a_ctm_by_waveform(tmp_path, capsys):
    write(tmp_path, r_ctm="m1 1 0 1 a\nm1 2 0 1 b\nm2 1 0 1 c\nm2 2 0 1 d\n", h_ctm="m1 1 0 1 a\nm1 2 0 1 x\nm2 1 0 1 c\nm2 2 0 1 x\n")
    out = run(capsys, "score", tmp_path / "r.ctm", tmp_path / "h.ctm", "--format", "ctm", "--interval")[1]
    assert interval_rows(out) == ["95 % interval, low (%) 50.00", "95 % interval, high (%) 50.00", "groups 2"]


def test_score_interval_errors(tmp_path, capsys):
    write(tmp_path, r_txt="a\n", h_txt="a\n", g_txt="p\n")
    files = [tmp_path / "r.txt", tmp_path / "h.txt"]
    assert "--interval needs at least 2 groups" in error_line(*run(capsys, "score", *files, "--interval"))
    write(tmp_path, e_txt="\n\n", x_txt="a\n\n")
    assert "the reference length of all segments is 0" in error_line(*run(capsys, "score", tmp_path / "e.txt", tmp_path / "x.txt", "--interval"))
    assert "--groups needs --interval" in error_line(*run(capsys, "score", *files, "--groups", tmp_path / "g.txt"))


# names that are nearly right

@pytest.mark.parametrize("item, message", [
    ("utt01", "no item 'utt01' in the files; the nearest keys are utt01:1"),
    ("utt3:1", "no item 'utt3:1' in the files; the nearest keys are utt03:1"),
    ("zzz", "no item 'zzz' in the files; the first keys are utt01:1, utt02:1, utt03:1"),
])
def test_an_unknown_item_names_the_nearest_keys(tmp_path, capsys, item, message):
    write(tmp_path, a_ctm=ctm("utt01", "utt02", "utt03", "utt04"))
    assert message in error_line(*run(capsys, "inspect", tmp_path / "a.ctm", "--format", "ctm", "--item", item))


def test_an_item_of_empty_files(tmp_path, capsys):
    write(tmp_path, a_txt="")
    assert "no item '1' in the files; they have no items" in error_line(*run(capsys, "inspect", tmp_path / "a.txt", "--item", "1"))


def test_an_unknown_class_names_the_closest(tri, capsys):
    err = error_line(*run(capsys, "combine", tri / "a.txt", "--class", "minriskRover"))
    assert "unknown class minriskRover (did you mean MinRiskROVER?); accepted classes" in err
    assert "unknown class ROVR (did you mean ROVER?)" in tune_error(capsys, tri, "--class", "ROVR")
    assert "did you mean" not in error_line(*run(capsys, "combine", tri / "a.txt", "--class", "xyz"))


# one name for each --name, so that a name can hold a comma


@pytest.mark.parametrize("command", ["diagnose", "inspect", "combine"])
def test_name_takes_a_name_with_a_comma(abc, capsys, command):
    files = [abc / "a.txt", abc / "b.txt", abc / "c.txt"]
    more = ["--item", "1"] if command == "inspect" else []
    code, out, err = run(capsys, command, *files, *more, "--name", "a,b", "--name", "c", "--name=-d")
    assert (code, err) == (0, "")
    if command == "diagnose":  # the pairs of 3 systems
        assert [line.split()[:2] for line in out.splitlines()[1:4]] == [["a,b", "c"], ["a,b", "-d"], ["c", "-d"]]


@pytest.mark.parametrize("options, message", [
    (["--name", "x", "--name", "y"], "--name gives 2 names for 3 files"),
    (["--name", "x", "--name", "x", "--name", "y"], "--name must give each system a different name that is not empty"),
    (["--name", "x", "--name", "", "--name", "y"], "--name must give each system a different name that is not empty"),
    (["--name", "x", "--names", "p,q,r"], "not allowed with argument"),
    (["--name", "p,q,r"], "--name gives 1 names for 3 files"),
])
def test_bad_name_options(abc, capsys, options, message):
    err = error_line(*run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", *options))
    assert message in err


def test_the_tune_table_quotes_a_name_with_a_comma(tri, capsys):
    code, out, _ = run(capsys, *tri_args(tri, "--name", "p", "--name", "q,x", "--name", "r"))
    assert code == 0
    # the final sources are the second file, the first and the third
    assert [line.split()[-1] for line in out.splitlines() if line.startswith("final sources")] == ["'q,x',p,r"]
