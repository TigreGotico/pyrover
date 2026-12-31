"""Each message of the command and of the entry functions says what to do."""
from __future__ import annotations

import inspect
import os
import shlex
from pathlib import Path

import pytest

from pyrover import ROVER, MaxConfidenceROVER, ConfidenceSelect, Hypothesis, TimeROVER, Token, wer
from pyrover.cli import _OBJECTS, _PER_SYSTEM, _accepted, accepted_classes, catalogue, fit_classes, main


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def files(tmp_path, monkeypatch, **texts):
    monkeypatch.chdir(tmp_path)
    for name, text in texts.items():
        Path(name.replace("_", ".")).write_text(text)


def error(capsys, *argv) -> str:
    code, out, err = run(capsys, *argv)
    assert (code, out) == (2, "")
    return err.removeprefix("pyrover: error: ").rstrip("\n")


TIMED = "m 1 0.0 0.5 go 0.9\n"
BARE = "m 1 0.0 0.5 go\n"
TEXTS = dict(a_txt="y\nx\nz\nm\n", b_txt="x\nz\ny\nn\n", c_txt="z\ny\nx\no\n", r_txt="x\nx\nx\nn\n")
TUNE = ("tune", "a.txt", "b.txt", "c.txt", "--ref", "r.txt")


# a missing confidence

@pytest.mark.parametrize("name", ["MaxConfidenceROVER", "AvgConfidenceROVER", "ConfidenceSelect"])
def test_a_missing_confidence_names_the_file_and_the_option(tmp_path, capsys, monkeypatch, name):
    files(tmp_path, monkeypatch, w_ctm=TIMED, v_ctm=TIMED, k_ctm=BARE)
    message = error(capsys, "combine", "w.ctm", "v.ctm", "k.ctm", "--format", "ctm", "--class", name, "--names", "w,v,kaldi")
    assert message == "k.ctm (system 'kaldi') has a word without confidence: give a value for such words with --param default_conf=VALUE"


@pytest.mark.parametrize("make", [MaxConfidenceROVER, ConfidenceSelect])
def test_a_missing_confidence_counts_the_source_from_0(make):
    with pytest.raises(ValueError) as e:
        make()(["a", "a"])
    assert str(e.value) == "source 0 has a token without confidence and default_conf is None: give default_conf=VALUE"


# one format for every file of score

@pytest.mark.parametrize("fmt, hyp", [("ctm", "h.ctm"), ("segments", "h.tsv")])
def test_a_text_reference_under_another_format_says_what_works(tmp_path, capsys, monkeypatch, fmt, hyp):
    files(tmp_path, monkeypatch, r_txt="we go to the park with a dog now\n", h_ctm=TIMED, h_tsv="m\t0.0\t0.5\tgo\n")
    message = error(capsys, "score", "r.txt", hyp, "--format", fmt)
    assert message.endswith(
        f"; without --reference-format the reference is read as {fmt} too: "
        f"for a reference in text lines, give --reference-format text or keyed"
    )


def test_a_ctm_hypothesis_with_a_text_reference_says_so(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, r_txt="go\n", h_ctm=TIMED + TIMED)
    assert error(capsys, "score", "r.txt", "h.ctm", "--format", "text") == (
        "the files have unequal numbers of lines: r.txt has 1, h.ctm has 2; the lines of h.ctm look like CTM records: "
        "if it is CTM, give every file as ctm and use --format ctm"
    )


# tune takes --param

def test_tune_takes_a_fixed_parameter_and_prints_it_in_the_command(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, **TEXTS)
    code, out, err = run(capsys, *TUNE, "--param", "segment_bounds=true")
    assert (code, err) == (0, "")
    assert out.splitlines()[-1].startswith("pyrover combine --class ROVER --param segment_bounds=true ")
    assert [line.split()[-1] for line in out.splitlines() if line.startswith("final parameters")] == ["segment_bounds=true"]


def test_tune_refuses_a_name_in_param_and_grid(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, **TEXTS)
    message = error(capsys, *TUNE, "--param", "order=given", "--grid", "order=centroid")
    assert message == "give order once: --param or --grid"


# the best single system

def test_tune_names_the_best_single_system(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, **TEXTS)
    # against x x x n: a has 1 word right, b has 2 (x and n), c has 1
    code, out, _ = run(capsys, *TUNE)
    assert [line.split()[-1] for line in out.splitlines() if line.startswith("best single system")] == ["b"]


# a blank last line

@pytest.mark.parametrize("command", ["combine", "diagnose"])
def test_a_blank_last_line_is_named(tmp_path, capsys, monkeypatch, command):
    files(tmp_path, monkeypatch, a_txt="x\ny\n", b_txt="x\ny\n\n")
    assert error(capsys, command, "a.txt", "b.txt") == (
        "the files have unequal numbers of lines: a.txt has 2, b.txt has 3; the last line of b.txt is blank: "
        "if it is not an item, remove it"
    )


def test_no_blank_hint_for_another_difference(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_txt="x\n", b_txt="x\ny\n\n")
    assert "blank" not in error(capsys, "combine", "a.txt", "b.txt")


# tabs in segment files

def test_a_segment_line_with_spaces_names_the_tab(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_tsv="m 0.0 0.5 go\n")
    assert error(capsys, "combine", "a.tsv", "--format", "segments") == "a.tsv, line 1: expected 4 tab-separated fields, got 1"


def test_segment_files_read_as_text_give_a_warning(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_tsv="u1\t0.0\t3.0\tthe meeting\n", b_tsv="u1\t0.0\t3.0\tthe meeting\n")
    code, out, err = run(capsys, "combine", "a.tsv", "b.tsv")
    assert (code, out) == (0, "u1 0.0 3.0 the meeting\n")
    assert err == (
        "pyrover: warning: every line of the files looks like a segment record, and the format is text: "
        "if the files hold segments, use --format segments\n"
    )


def test_segment_files_with_unequal_lines_give_the_hint(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_tsv="u1\t0.0\t3.0\tgo\n", b_tsv="u1\t0.0\t1.0\tgo\nu1\t1.0\t3.0\ton\n")
    message = error(capsys, "combine", "a.tsv", "b.tsv")
    assert message.endswith("; the lines look like segment records: if they are, use --format segments")


# an unknown parameter

def test_an_unknown_parameter_lists_the_names_and_a_close_one(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, w_ctm=TIMED, v_ctm=TIMED)
    message = error(capsys, "combine", "w.ctm", "v.ctm", "--format", "ctm", "--class", "MaxConfidenceROVER", "--param", "alfa=0.5")
    assert message.startswith("class MaxConfidenceROVER has no parameter alfa (did you mean alpha?); it has: ")
    names = message.split("it has: ")[1].split(", ")
    assert {"alpha", "null_conf", "default_conf", "weights", "order"} <= set(names)
    assert not {"voter", "policies", "tokenizer"} & set(names)


def test_the_listed_parameters_leave_out_what_the_class_refuses(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_txt="x\n")
    message = error(capsys, "combine", "a.txt", "--class", "LVROVER", "--param", "nosuch=1")
    names = message.split("it has: ")[1].split(", ")
    assert "lexicon" in names and not {"order", "cost", "gaps", "voter", "aligner"} & set(names)


# the classes of tune --help

def test_tune_help_lists_the_classes_of_ctm(capsys):
    shown = " ".join(run(capsys, "tune", "--help")[1].split())
    ctm = shown.split("ctm, with confidences and times, adds, with no fit: ")[1]
    assert "MaxConfidenceROVER" in ctm and "TimeROVER" in ctm


# Python: the entry functions

def test_a_source_that_is_none_is_named_by_its_position():
    with pytest.raises(TypeError) as e:
        ROVER()(["a b", None, "a b"])
    assert str(e.value) == 'sources[1] is None: give a text, a list of tokens or a Hypothesis, and "" for no words'


def test_wer_gives_both_lengths():
    with pytest.raises(ValueError) as e:
        wer(["a", "b", "c"], ["a", "b"])
    assert str(e.value) == "references and hypotheses differ in length: references: 3, hypotheses: 2"


def test_time_rover_says_what_to_pass():
    with pytest.raises(ValueError) as e:
        TimeROVER()(["a b", "a c", "a b"])
    assert str(e.value) == (
        "source 1, token 0 ('a') has no times: give each token as Token(word, start, end), or use TimeROVER(untimed=COST)"
    )


# one file given twice

@pytest.mark.parametrize("command", [("combine",), ("inspect", "--item", "1"), ("tune", "--ref", "r.txt", "--ks", "2")])
def test_a_file_given_twice_gives_a_warning(tmp_path, capsys, monkeypatch, command):
    files(tmp_path, monkeypatch, **TEXTS)
    code, _, err = run(capsys, command[0], "a.txt", "b.txt", "./a.txt", *command[1:])
    assert code == 0
    assert err == "pyrover: warning: a.txt and ./a.txt are one file, so that system votes twice; to weigh a system, use combine --weights\n"


# a comma in --names

def test_too_many_names_point_to_name(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, **TEXTS)
    message = error(capsys, "combine", "a.txt", "b.txt", "c.txt", "--names", "whisper,large,wav2vec,kaldi")
    assert message == "--names gives 4 names for 3 files; when a name holds a comma, use --name once for each file"


# one text file that looks like another format

@pytest.mark.parametrize("command", [
    ("score", "r.txt", "h.ctm"), ("diagnose", "h.ctm", "--ref", "r.txt"), ("combine", "r.txt", "h.ctm"),
    ("inspect", "r.txt", "h.ctm", "--item", "1"), ("tune", "h.ctm", "r.txt", "--ref", "r.txt", "--ks", "2"),
])
def test_one_ctm_file_read_as_text_gives_a_warning(tmp_path, capsys, monkeypatch, command):
    files(tmp_path, monkeypatch, r_txt="go\ngo\n", h_ctm=TIMED + TIMED)
    if command[0] == "diagnose":
        command = ("diagnose", "h.ctm", "r.txt", "--ref", "r.txt")
    code, _, err = run(capsys, *command, "--format", "text")
    assert code == 0
    assert (
        "pyrover: warning: every line of h.ctm looks like a CTM record, and the format is text: "
        "if it is CTM, give every file as ctm and use --format ctm\n"
    ) in err


def test_one_segment_file_read_as_text_gives_a_warning(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, r_txt="go\n", h_tsv="u1\t0.0\t3.0\tgo\n")
    code, _, err = run(capsys, "score", "r.txt", "h.tsv")
    assert (code, err) == (0, (
        "pyrover: warning: every line of h.tsv looks like a segment record, and the format is text: "
        "if it holds segments, give every file as segments and use --format segments\n"
    ))


# tune --param: parameters by position, and the effect on the vote

@pytest.mark.parametrize("name, value, cls", [
    ("weights", "[5,1,1]", "ROVER"), ("weights", "[5,1,1]", "WeightedSumSelect"), ("accuracies", "[0.9,0.5,0.5]", "BayesROVER"),
    ("ranking", "[2,1,0]", "WeightedCharVote"), ("skeleton", "0", "ConsensusMT"),
])
def test_tune_refuses_a_parameter_that_counts_systems_by_position(tmp_path, capsys, monkeypatch, name, value, cls):
    files(tmp_path, monkeypatch, a="a\n", b="a\n", c="a\n", r="a\n")
    code, _, err = run(capsys, "tune", "a", "b", "c", "--ref", "r", "--class", cls, "--param", f"{name}={value}")
    assert code == 2
    assert err.startswith(f"pyrover: error: tune cannot take --param {name}: it counts the systems in the order of the files")


def test_tune_refuses_a_confidence_for_each_system(tmp_path, capsys, monkeypatch):
    # The first file has the most errors, so tune puts it last. The first confidence would go to another file.
    reference = "the cat sat\na dog ran\n"
    files(tmp_path, monkeypatch, ref=reference, h1=reference, h2="the cat sit\na dog ran\n", h3="the cut sit\na fog run\n")
    code, _, err = run(
        capsys, "tune", "h3", "h2", "h1", "--ref", "ref", "--class", "PriorityROVER",
        "--param", "alpha=0.1", "--param", "confidences=[0.9,0.5,0.1]",
    )
    assert code == 2
    assert err.startswith("pyrover: error: tune cannot take --param confidences: it counts the systems in the order of the files")


def test_tune_param_changes_the_error_rate_in_the_table(tmp_path, capsys, monkeypatch):
    # Two of three systems say a second word that the reference lacks. The vote keeps it: 1 insertion for 1 word,
    # 100 %. With a null penalty of 10 the empty candidate of that slot wins: 0 %.
    files(tmp_path, monkeypatch, a="a b\na b\n", b="a b\na b\n", c="a\na\n", r="a\na\n")
    command = ("tune", "a", "b", "c", "--ref", "r", "--class", "CrowdKitROVER")
    rates = []
    for extra in ((), ("--param", "null_penalty=10")):
        code, out, err = run(capsys, *command, *extra)
        assert (code, err) == (0, "")
        rates.append([l.split()[-1] for l in out.splitlines() if l.startswith(("held-out WER", "in-sample WER"))])
    assert rates == [["100.00", "100.00"], ["0.00", "0.00"]]


# the parameters that --param takes

# A value that each parameter takes, where its default does not do.
VALID = {
    "accuracies": [0.9, 0.8], "convention": {"t h": "th"}, "default_conf": 0.5, "frame": 0.01, "lexicon": ["a"],
    "ranking": [1, 0], "untimed": 1.0, "weights": [1, 2], "default": 0.5, "threshold": 0.5,
}
CLI_CLASSES = sorted({n for f in ("text", "ctm") for n in (*accepted_classes(f), *fit_classes(f))})


def every_argument() -> set[str]:
    return {
        p.name
        for row in catalogue().values()
        for klass in row.cls.__mro__ if "__init__" in vars(klass)
        for p in inspect.signature(klass.__init__).parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name != "self"
    }


@pytest.mark.parametrize("name", CLI_CLASSES)
def test_the_listed_parameters_are_those_that_param_takes(name):
    cls = catalogue()[name].cls
    listed = _accepted(cls)[1]
    for parameter in listed:
        value = VALID.get(parameter, inspect.signature(cls).parameters.get(parameter))
        if isinstance(value, inspect.Parameter):
            value = value.default
        elif value is None:
            continue
        try:
            cls(**{parameter: value})
        except (TypeError, ValueError) as e:
            assert "unexpected keyword argument" not in str(e), parameter
    for parameter in every_argument() - set(listed) - _OBJECTS:
        with pytest.raises((TypeError, ValueError, AttributeError)):
            cls(**{parameter: VALID.get(parameter, 1)})


def takes(cls, parameter: str, value: list, systems: int) -> bool:
    try:
        cls(**{parameter: value}).combine([Hypothesis([Token("a", 0.0, 1.0, 0.9)])] * systems)
    except (TypeError, ValueError, AttributeError, RuntimeError):  # RuntimeError: IROVER has no fit here
        return False
    return True


def test_tune_refuses_every_list_that_must_have_one_value_for_each_system():
    # Such a list of three values works for three systems and fails for two.
    found = {
        parameter
        for name in CLI_CLASSES
        for cls in [catalogue()[name].cls]
        for parameter in _accepted(cls)[1]
        for value in ([0.9, 0.5, 0.1], [2, 1, 0])
        if takes(cls, parameter, value, 3) and not takes(cls, parameter, value, 2)
    }
    # `tune` refuses `weights` by its own rule. The only class with `system_weights` is not one that the command takes.
    assert found | {"system_weights"} == _PER_SYSTEM | {"weights"}


@pytest.mark.parametrize("name, listed, not_listed", [
    ("BayesROVER", ["order", "segment_bounds", "prior"], ["rover_kwargs"]),
    ("HybridSelect", ["min_agreement"], ["rover", "select"]),
    ("MBRSelect", ["weights"], ["distance"]),
    ("IROVER", ["l2"], ["classifier", "features"]),
])
def test_an_unknown_parameter_lists_what_param_takes(tmp_path, capsys, monkeypatch, name, listed, not_listed):
    files(tmp_path, monkeypatch, a="a\na\n", b="a\na\n", c="a\na\n", r="a\na\n")
    code, _, err = run(capsys, "tune", "a", "b", "c", "--ref", "r", "--class", name, "--param", "nosuch=1")
    assert code == 2
    has = err.strip().split("it has: ")[1].split(", ")
    assert set(listed) <= set(has)
    assert not set(not_listed) & set(has)


def test_a_one_character_name_given_twice_gives_a_warning(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, x="a\n")
    code, _, err = run(capsys, "combine", "x", "x")
    assert (code, err) == (0, "pyrover: warning: x and x are one file, so that system votes twice; to weigh a system, use combine --weights\n")


@pytest.mark.parametrize("cls, param", [("StarROVER", "anchor=3"), ("ROVER", "weights=null")])
def test_tune_takes_a_parameter_that_counts_no_system(tmp_path, capsys, monkeypatch, cls, param):
    # anchor is the size of the n-grams that a long alignment goes through, and null is the default of weights
    files(tmp_path, monkeypatch, a="a\na\n", b="a\na\n", c="a\na\n", r="a\na\n")
    code, out, err = run(capsys, "tune", "a", "b", "c", "--ref", "r", "--class", cls, "--param", param)
    assert (code, err) == (0, "")
    assert f"--param {param} " in out.splitlines()[-1]


NOTHING_TO_SET = [name for name in CLI_CLASSES if not _accepted(catalogue()[name].cls)[1]]


def test_the_classes_with_nothing_to_set():
    assert NOTHING_TO_SET == ["CharVote", "MajoritySelect"]


@pytest.mark.parametrize("command", [
    ("combine", "a", "b", "c", "--param", "ordr=1"),
    ("tune", "a", "b", "c", "--ref", "r", "--param", "ordr=1"),
    ("tune", "a", "b", "c", "--ref", "r", "--grid", "ordr=1,2"),
])
@pytest.mark.parametrize("name", NOTHING_TO_SET)
def test_a_class_with_nothing_to_set_says_so(tmp_path, capsys, monkeypatch, name, command):
    files(tmp_path, monkeypatch, a="a\na\n", b="a\na\n", c="a\na\n", r="a\na\n")
    code, _, err = run(capsys, *command, "--class", name)
    assert (code, err) == (
        2, f"pyrover: error: class {name} has no parameter ordr; it has no parameter that --param or --grid can set\n"
    )


# the order of the times in a CTM output

# z starts 0.65 later. With z first, "we" and "have" win with the times of z, and "thursday" has the times of x.
CROSSED = dict(
    x_ctm="r 1 0.00 0.30 we\nr 1 0.30 0.30 have\nr 1 0.60 0.30 thursday\n",
    y_ctm="r 1 0.00 0.30 we\nr 1 0.60 0.30 thursday\n",
    z_ctm="r 1 0.65 0.30 we\nr 1 0.95 0.30 have\nr 1 1.25 0.30 friday\n",
)
OUT_OF_ORDER = "r 1 0.650 0.300 we\nr 1 0.950 0.300 have\nr 1 0.600 0.300 thursday\n"


@pytest.mark.parametrize("output", ["o.ctm", None])
def test_a_ctm_output_with_times_out_of_order_gives_one_warning(tmp_path, capsys, monkeypatch, output):
    files(tmp_path, monkeypatch, **CROSSED)
    command = ["combine", "z.ctm", "x.ctm", "y.ctm", "--format", "ctm"]
    code, out, err = run(capsys, *command, *(["--output", output] if output else []))
    assert (code, Path(output).read_text() if output else out) == (0, OUT_OF_ORDER)
    assert err == (
        f"pyrover: warning: {output or 'the output'}, line 3: begin time 0.600 is before 0.950, the begin time of the previous "
        "record, and a CTM reader can refuse that: the times of the files cross; --class TimeROVER keeps the time order more often\n"
    )


def test_time_rover_can_write_times_out_of_order_too(tmp_path, capsys, monkeypatch):
    # The word of x costs 0.4 with the first word of y and 0.5 with the second. The word of y that stays alone costs its
    # length, 0.2 or 0.1, so both alignments cost 0.6, and the tie goes to the second. That slot has the times of x.
    files(tmp_path, monkeypatch, x_ctm="r 1 0.3 0.5 go\n", y_ctm="r 1 0.5 0.1 go\nr 1 0.7 0.2 go\n", z_ctm="r 1 0.5 0.2 go\n")
    code, out, err = run(capsys, "combine", "x.ctm", "y.ctm", "z.ctm", "--format", "ctm", "--class", "TimeROVER")
    assert (code, out) == (0, "r 1 0.500 0.100 go\nr 1 0.300 0.500 go\n")
    assert err == (
        "pyrover: warning: the output, line 2: begin time 0.300 is before 0.500, the begin time of the previous record, "
        "and a CTM reader can refuse that: the times of the files cross\n"
    )


def test_the_time_order_is_that_of_each_waveform_and_channel(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_ctm="r 1 5.0 0.5 go\nr 2 1.0 0.5 on\ns 1 0.0 0.5 up\ns 1 0.0 0.5 up\n")
    assert run(capsys, "combine", "a.ctm", "--format", "ctm")[2] == ""


# an output that is an input

@pytest.mark.parametrize("output", ["a.txt", "./a.txt", "link.txt", "hard.txt"])
def test_the_output_cannot_be_an_input(tmp_path, capsys, monkeypatch, output):
    files(tmp_path, monkeypatch, b_txt="x y\n", a_txt="x z\n")
    os.symlink("a.txt", "link.txt")
    os.link("a.txt", "hard.txt")
    assert error(capsys, "combine", "b.txt", "a.txt", "--output", output) == f"--output {output} is the input file a.txt: give another path"
    assert Path("a.txt").read_text() == "x z\n"


def test_the_output_can_replace_another_file(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, b_txt="x y\n", o_txt="old\n")
    assert run(capsys, "combine", "b.txt", "--output", "o.txt") == (0, "", "")
    assert Path("o.txt").read_text() == "x y\n"


# a file name with the ending of another format

@pytest.mark.parametrize("command", [
    ("combine", "r.txt", "h.ctm"), ("score", "r.txt", "h.ctm"), ("score", "h.ctm", "r.txt"), ("inspect", "h.ctm", "--item", "1"),
    ("diagnose", "r.txt", "r.txt", "--ref", "h.ctm"), ("tune", "r.txt", "h.ctm", "--ref", "r.txt", "--ks", "2"),
])
def test_a_ctm_name_needs_the_format(tmp_path, capsys, monkeypatch, command):
    files(tmp_path, monkeypatch, r_txt="go\ngo\n", h_ctm=";; a comment\n" + TIMED)
    assert error(capsys, *command) == (
        "h.ctm has the ending .ctm, and without --format every file is read as text: "
        "give --format ctm, or --format text if each line is one item"
    )


@pytest.mark.parametrize("name", ["h.stm", "h.rttm", "H.RTTM"])
def test_a_name_of_a_format_that_the_command_does_not_read(tmp_path, capsys, monkeypatch, name):
    files(tmp_path, monkeypatch, **{name: "go\n"})
    assert error(capsys, "combine", name) == (
        f"{name} has the ending {name[1:].lower()}, and without --format every file is read as text: "
        "give a format that pyrover reads here (text, segments or ctm), or --format text if each line is one item"
    )
    assert run(capsys, "combine", name, "--format", "text") == (0, "go\n", "")


def test_the_command_of_tune_keeps_the_text_format_of_a_ctm_name(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_ctm=TEXTS["a_txt"], b_ctm=TEXTS["b_txt"], r_txt=TEXTS["r_txt"])
    command = run(capsys, "tune", "a.ctm", "b.ctm", "--ref", "r.txt", "--ks", "2", "--format", "text")[1].splitlines()[-1]
    assert "--format text" in command
    assert run(capsys, *shlex.split(command)[1:])[0] == 0


# a CTM file with no items

@pytest.mark.parametrize("command", [
    ("combine", "a.ctm", "b.ctm", "e.ctm"), ("combine", "e.ctm"), ("score", "a.ctm", "e.ctm"), ("diagnose", "a.ctm", "e.ctm"),
])
def test_a_ctm_file_with_no_items_gives_one_warning(tmp_path, capsys, monkeypatch, command):
    files(tmp_path, monkeypatch, a_ctm=TIMED, b_ctm=TIMED, e_ctm=";; no speech\n")
    code, _, err = run(capsys, *command, "--format", "ctm")
    assert (code, err) == (0, "pyrover: warning: no items in e.ctm: every item is empty there\n")


# one recording is one group

@pytest.mark.parametrize("command", [
    ("tune", "a.ctm", "b.ctm", "--ref", "r.ctm", "--ks", "2"), ("score", "r.ctm", "a.ctm", "--interval"),
])
def test_one_recording_is_one_group(tmp_path, capsys, monkeypatch, command):
    files(tmp_path, monkeypatch, a_ctm=TIMED, b_ctm=TIMED, r_ctm=TIMED)
    assert error(capsys, *command, "--format", "ctm") == "at least 2 groups are needed, and one recording is one group: r.ctm has m"


# a command or an option with a wrong name

def test_no_command_lists_the_commands(capsys):
    assert error(capsys) == "give a command: combine, score, inspect, diagnose, tune, classes; pyrover --help describes them"


@pytest.mark.parametrize("arguments, message", [
    (["combine", "a.txt", "--formt", "ctm"], "unrecognized arguments: --formt ctm (did you mean --format?)"),
    (["combine", "a.txt", "--weigths=1"], "unrecognized arguments: --weigths=1 (did you mean --weights?)"),
    (["--versoin"], "unrecognized arguments: --versoin (did you mean --version?)"),
    (["combine", "a.txt", "--qqqq"], "unrecognized arguments: --qqqq"),
    (["classes", "ctm"], "unrecognized arguments: ctm"),
])
def test_a_wrong_option_gives_a_close_one(capsys, arguments, message):
    assert error(capsys, *arguments) == message


def test_a_parameter_that_needs_an_object_says_so(tmp_path, capsys, monkeypatch):
    files(tmp_path, monkeypatch, a_txt="x\n", b_txt="x\n")
    assert error(capsys, "combine", "a.txt", "--param", "voter=ConfidenceVoter") == (
        "voter of class ROVER needs a Python object, which --param and --grid cannot give: use the class from Python"
    )
    # a class that refuses the parameter says that instead
    message = error(capsys, "combine", "a.txt", "--class", "MinRiskROVER", "--param", "voter=x")
    assert message.startswith("class MinRiskROVER refused the --param values voter=x: MinRiskROVER sets its own voter")


# Python: a source of bytes

@pytest.mark.parametrize("source", [b"a b", bytearray(b"a b")])
def test_a_source_of_bytes_is_refused(source):
    with pytest.raises(TypeError) as e:
        ROVER().combine(["a b", source])
    assert str(e.value) == f"sources[1] is {type(source).__name__}, which would vote on numbers: decode it to a str"
