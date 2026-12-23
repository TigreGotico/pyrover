"""Downloads of the bench scripts: each file is checked by its size and checksum.

A checksum is "md5:HEX", "sha256:HEX" or "git:HEX", the SHA-1 that git gives the content of a file. A file that is there and right
stays. A server that does not answer is asked again after the waits of WAITS, 25 minutes in total.
"""
from __future__ import annotations

import hashlib
import http.client
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT = 120  # seconds without a byte
WAITS = (30, 60, 120, 240, 480, 600)


def md5(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def checksum(path: Path, kind: str) -> str:
    if kind == "md5":
        return f"md5:{md5(path)}"
    if kind == "sha256":
        with open(path, "rb") as f:
            return f"sha256:{hashlib.file_digest(f, 'sha256').hexdigest()}"
    content = path.read_bytes()
    return "git:" + hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def right(path: Path, size: int, expected: str) -> bool:
    return path.stat().st_size == size and checksum(path, expected.partition(":")[0]) == expected


def check(path: Path, size: int, expected: str) -> None:
    if not right(path, size, expected):
        raise SystemExit(f"{path}: not the published file (expected {size} bytes, {expected})")


def _get(url: str, part: Path, size: int) -> None:
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as source, open(part, "wb") as target:
                shutil.copyfileobj(source, target)
            if part.stat().st_size >= size:
                return
            problem = f"the answer ended after {part.stat().st_size} of {size} bytes"
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise SystemExit(f"{url}: {error}") from None
            problem = error
        except (OSError, http.client.HTTPException) as error:
            problem = error
        if wait is None:
            raise SystemExit(f"{url}: {problem}. Start the same command again later")
        print(f"{url}: {problem}. Next try in {wait} s", flush=True)
        time.sleep(wait)


def fetch(folder: Path, files: dict) -> None:
    """Get each file of {name: (url, bytes, checksum)} into the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for n, (name, (url, size, expected)) in enumerate(files.items(), 1):
        path = folder / name
        if path.exists() and right(path, size, expected):
            print(f"{n}/{len(files)} {name}: there", flush=True)
            continue
        part = folder / f"{name}.part"
        _get(url, part, size)
        check(part, size, expected)
        part.replace(path)
        print(f"{n}/{len(files)} {name}: {size} bytes", flush=True)
