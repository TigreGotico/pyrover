"""Tests of bench/download.py and of the partial results of bench/results.py."""
from __future__ import annotations

import io
import os
import urllib.error

import pytest

from helpers import bench

download = bench("download")
results = bench("results")

HELLO = "git:ce013625030ba8dba906f756967f9e9ca394464a"  # `echo hello | git hash-object --stdin`


def test_the_checksum_of_git(tmp_path):
    (tmp_path / "a").write_bytes(b"hello\n")
    download.check(tmp_path / "a", 6, HELLO)
    with pytest.raises(SystemExit, match="not the published file"):
        download.check(tmp_path / "a", 6, HELLO[:-1] + "0")


def serve(monkeypatch, answers):
    """urlopen gives the answers in turn: bytes, or an exception to raise. Returns the waits and the time limits."""
    waits, limits = [], []

    def urlopen(url, timeout=None):
        limits.append(timeout)
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", waits.append)
    return waits, limits


def error(code):
    return urllib.error.HTTPError("u", code, "no", {}, None)


def test_a_server_that_fails_is_asked_again_after_longer_waits(tmp_path, monkeypatch):
    waits, limits = serve(monkeypatch, [error(503), TimeoutError(), b"hel", b"hello\n"])
    download.fetch(tmp_path, {"a": ("u", 6, HELLO)})
    assert waits == [30, 60, 120]
    assert limits == [120] * 4
    assert (tmp_path / "a").read_bytes() == b"hello\n"


def test_the_waits_end_and_cover_25_minutes(tmp_path, monkeypatch):
    waits, _ = serve(monkeypatch, [error(503)] * 7)
    with pytest.raises(SystemExit, match="Start the same command again"):
        download.fetch(tmp_path, {"a": ("u", 6, HELLO)})
    assert sum(waits) == 1530


@pytest.mark.parametrize("code", [403, 404])
def test_a_missing_or_refused_file_is_not_asked_again(tmp_path, monkeypatch, code):
    waits, _ = serve(monkeypatch, [error(code)])
    with pytest.raises(SystemExit, match=f"https://example.org/a: HTTP Error {code}"):
        download.fetch(tmp_path, {"a": ("https://example.org/a", 6, HELLO)})
    assert waits == []


def test_a_second_start_computes_only_the_rest(tmp_path):
    seen = []

    def double(x):
        seen.append(x)
        if x == 3 and len(seen) == 3:
            raise KeyboardInterrupt
        return 2 * x

    with pytest.raises(KeyboardInterrupt):
        results.resume(tmp_path / "r", "key", double, [1, 2, 3, 4], 1)
    assert results.resume(tmp_path / "r", "key", double, [1, 2, 3, 4], 1) == [2, 4, 6, 8]
    assert seen == [1, 2, 3, 3, 4]
    assert results.resume(tmp_path / "r", "other", double, [1], 1) == [2]
    assert seen[-1] == 1


def test_the_message_of_a_killed_worker_names_one_job():
    with pytest.raises(SystemExit, match="--jobs 1"):
        list(results.in_order(os._exit, [1, 1], 2))


def test_the_checksum_of_sha256(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    # the digest of "abc" in FIPS 180-2, appendix B.1
    assert download.checksum(path, "sha256") == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
