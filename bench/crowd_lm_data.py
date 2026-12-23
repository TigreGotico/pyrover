"""The input files of bench/crowd_lm.py: CrowdSpeech and the pruned LibriSpeech 3-gram model, 29 MB.

Run: python bench/crowd_lm_data.py DIR     or --dry for the same steps on invented local files
CrowdSpeech is Zenodo record 5574585 (CC BY 4.0). The model is 3-gram.pruned.3e-7.arpa.gz of OpenSLR 11 (public
domain). The sizes and MD5 sums of CrowdSpeech are those of https://zenodo.org/api/records/5574585. The MD5 sum of
the model is its line in https://www.openslr.org/resources/11/checksum.md5, and its size is the one that the server
of OpenSLR gives. A file that is there and right stays.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

_ZENODO = "https://zenodo.org/api/records/5574585/files/{}/content"
MODEL = "3-gram.pruned.3e-7.arpa.gz"
# name -> (url, bytes, md5)
FILES = {
    name: (_ZENODO.format(name), size, md5)
    for name, size, md5 in (
        ("crowdspeech-dev-clean-crowd.tsv", 3469829, "e1891905ac533e2b46e4c503e142b575"),
        ("crowdspeech-dev-clean-gt.txt", 490070, "1e3f2e61677e2f8047e0da89f7db72b0"),
        ("crowdspeech-dev-other-crowd.tsv", 3356749, "f7eca7edd3c18587354b10121f52e591"),
        ("crowdspeech-dev-other-gt.txt", 479640, "e61e89f0842f7979b46dec4f3741e4cf"),
        ("crowdspeech-test-clean-crowd.tsv", 3364479, "c8a83fd0cb6b158f51baf6ed1cb310c3"),
        ("crowdspeech-test-clean-gt.txt", 479539, "11184e82f9ddbb6eeb47aca0c57638ac"),
        ("crowdspeech-test-other-crowd.tsv", 3463680, "acc5cc260329036e0797ee6aa325518e"),
        ("crowdspeech-test-other-gt.txt", 495011, "78bf9a414a73682648427f8b1ead1156"),
    )
} | {MODEL: (f"https://www.openslr.org/resources/11/{MODEL}", 13654242, "8f67ec741827742eee05799ab7605b50")}


def md5(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def check(path: Path, size: int, digest: str) -> None:
    if path.stat().st_size != size or md5(path) != digest:
        raise SystemExit(f"{path}: not the published file (expected {size} bytes, md5 {digest})")


def fetch(folder: Path, files: dict = FILES) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n, (name, (url, size, digest)) in enumerate(files.items(), 1):
        path = folder / name
        if path.exists() and path.stat().st_size == size and md5(path) == digest:
            print(f"{n}/{len(files)} {name}: there")
            continue
        part = folder / f"{name}.part"
        with urllib.request.urlopen(url) as source, open(part, "wb") as target:
            shutil.copyfileobj(source, target)
        check(part, size, digest)
        part.replace(path)
        print(f"{n}/{len(files)} {name}: {size} bytes")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--dry", action="store_true", help="invented files in a temporary folder, no network")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.txt"
            source.write_bytes(b"invented\n")
            files = {"a.txt": (source.as_uri(), 9, md5(source))}
            fetch(Path(tmp) / "out", files)
            fetch(Path(tmp) / "out", files)
    elif args.folder:
        fetch(args.folder)
    else:
        ap.error("give the folder for the files")


if __name__ == "__main__":
    main()
