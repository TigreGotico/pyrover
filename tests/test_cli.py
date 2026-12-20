import io
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import pyrover
import pyrover.cli as cli
from pyrover.cli import _parser, accepted_classes, main, _probe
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


@pytest.mark.parametrize("name", ["IROVER", "BayesROVER", "WeightedROVER", "LMROVER", "AvgConfidenceROVER", "TimeROVER", "DOVER"])
def test_class_that_needs_a_fit_or_an_argument(abc, capsys, name):
    err = error_line(*run(capsys, "combine", abc / "a.txt", "--class", name))
    assert f"class {name} needs a fit or an argument" in err


def test_missing_file(abc, capsys):
    err = error_line(*run(capsys, "combine", abc / "a.txt", abc / "nothing.txt"))
    assert "nothing.txt" in err


@pytest.mark.parametrize("weights", ["1,1", "1,1,1,1", "1,x,1", "1,0,1", "1,-2,1", "1,nan,1", "1,inf,1"])
def test_bad_weights(abc, capsys, weights):
    err = error_line(*run(capsys, "combine", abc / "a.txt", abc / "b.txt", abc / "c.txt", "--weights", weights))
    assert "--weights" in err


def test_default_class_is_rover():
    assert main_args("combine", "x.txt").cls == "ROVER"
    assert main_args("combine", "x.txt").format == "text"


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
    err = error_line(*run(capsys, "inspect", abc / "a.txt", abc / "b.txt", "--item", "1", "--class", "MBRSelect"))
    assert "no network" in err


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

def probe_ok(name, hyps):
    try:
        getattr(pyrover, name)().combine(hyps)
    except Exception:
        return False
    return True


PLAIN = ["the cat sat", "the cat sad"]
TIMED = [
    pyrover.Hypothesis((pyrover.Token("the", 0.0, 0.3, 0.9), pyrover.Token("cat", 0.3, 0.6, 0.9))),
    pyrover.Hypothesis((pyrover.Token("the", 0.0, 0.3, 0.8), pyrover.Token("hat", 0.3, 0.6, 0.7))),
]
TEXT_SET = {
    "ROVER", "SCTKROVER", "MinRiskROVER", "CrowdKitROVER", "SplitMergeROVER", "LVROVER",
    "ConfusionNetworkCombination", "LabelROVER", "MBRSelect", "MajoritySelect", "HybridSelect",
}
CTM_SET = TEXT_SET | {"AvgConfidenceROVER", "MaxConfidenceROVER", "TimeROVER", "ConfidenceSelect"}


@pytest.mark.parametrize("fmt, hyps, expected", [("text", PLAIN, TEXT_SET), ("segments", PLAIN, TEXT_SET), ("ctm", TIMED, CTM_SET)])
def test_accepted_classes_follow_the_rule(fmt, hyps, expected):
    rule = {name: source for name, source in pyrover.catalogue().items() if probe_ok(name, hyps)}
    assert accepted_classes(fmt) == rule
    # by hand: these classes build with no argument and need no fit
    assert set(rule) == expected


def test_classes_command(capsys):
    code, out, _ = run(capsys, "classes")
    assert code == 0
    assert [l.split() for l in out.splitlines()] == [[n, s] for n, s in accepted_classes().items()]
    assert ["ROVER", "fiscus1997"] in [l.split() for l in out.splitlines()]
    code, out, _ = run(capsys, "classes", "--format", "ctm")
    assert [l.split()[0] for l in out.splitlines()] == [n for n in pyrover.catalogue() if n in CTM_SET]
    assert ["MaxConfidenceROVER", "fiscus1997"] in [l.split() for l in out.splitlines()]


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
    assert '[project.scripts]\npyrover = "pyrover.cli:main"' in text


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
    for block in doc_blocks():
        first, _, rest = block.partition("\n")
        if first.startswith("$ pyrover "):
            code = main(shlex.split(first.removeprefix("$ pyrover ")))
            out = capsys.readouterr().out
            assert code == 0, first
            assert out == rest, first
            ran += 1
    assert ran == 11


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
    assert "confidences or times" in err and "accepted classes for text" in err
    assert "MaxConfidenceROVER" not in err.split("accepted classes for text:")[1]


# stdout failures

def test_broken_pipe_is_quiet(tmp_path):
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("word one two\n" * 30000)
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
    assert "(IROVER needs fit)" in err and "accepted classes for text:" in err
    write(abc, a_ctm="m1 1 0.0 0.3 a\n")
    err = error_line(*run(capsys, "combine", abc / "a.ctm", "--format", "ctm", "--class", "IROVER"))
    assert "(IROVER needs fit)" in err and "accepted classes for ctm:" in err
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
def test_only_label_rover_takes_no_weights(fmt):
    # by hand: LabelROVER weighs the sources by their qualities, every other accepted class takes source weights
    assert set(_probe(fmt == "ctm")[2]) == {"LabelROVER"}


def test_weights_with_a_class_that_takes_none_is_one_line(tmp_path, capsys):
    write(tmp_path, a_txt="DT NN\n", b_txt="DT JJ\n")
    err = error_line(*run(capsys, "combine", tmp_path / "a.txt", tmp_path / "b.txt", "--class", "LabelROVER", "--weights", "1,2"))
    assert "class LabelROVER takes no --weights (" in err
