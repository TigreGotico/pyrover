"""The input files of bench/crowd_lm.py: CrowdSpeech and the pruned LibriSpeech 3-gram model, 29 MB.

Run: python bench/crowd_lm_data.py DIR     or --dry for the same steps on invented local files
CrowdSpeech is Zenodo record 5574585 (CC BY 4.0). The model is 3-gram.pruned.3e-7.arpa.gz of OpenSLR 11 (public
domain). The sizes and MD5 sums of CrowdSpeech are those of https://zenodo.org/api/records/5574585. The MD5 sum of
the model is its line in https://www.openslr.org/resources/11/checksum.md5, and its size is the one that the server
of OpenSLR gives.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from download import fetch, md5

_ZENODO = "https://zenodo.org/api/records/5574585/files/{}/content"
MODEL = "3-gram.pruned.3e-7.arpa.gz"
# name -> (url, bytes, md5)
FILES = {
    name: (_ZENODO.format(name), size, f"md5:{digest}")
    for name, size, digest in (
        ("crowdspeech-dev-clean-crowd.tsv", 3469829, "e1891905ac533e2b46e4c503e142b575"),
        ("crowdspeech-dev-clean-gt.txt", 490070, "1e3f2e61677e2f8047e0da89f7db72b0"),
        ("crowdspeech-dev-other-crowd.tsv", 3356749, "f7eca7edd3c18587354b10121f52e591"),
        ("crowdspeech-dev-other-gt.txt", 479640, "e61e89f0842f7979b46dec4f3741e4cf"),
        ("crowdspeech-test-clean-crowd.tsv", 3364479, "c8a83fd0cb6b158f51baf6ed1cb310c3"),
        ("crowdspeech-test-clean-gt.txt", 479539, "11184e82f9ddbb6eeb47aca0c57638ac"),
        ("crowdspeech-test-other-crowd.tsv", 3463680, "acc5cc260329036e0797ee6aa325518e"),
        ("crowdspeech-test-other-gt.txt", 495011, "78bf9a414a73682648427f8b1ead1156"),
    )
} | {MODEL: (f"https://www.openslr.org/resources/11/{MODEL}", 13654242, "md5:8f67ec741827742eee05799ab7605b50")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--dry", action="store_true", help="invented files in a temporary folder, no network")
    args = ap.parse_args(argv)
    if args.dry:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.txt"
            source.write_bytes(b"invented\n")
            files = {"a.txt": (source.as_uri(), 9, f"md5:{md5(source)}")}
            fetch(Path(tmp) / "out", files)
            fetch(Path(tmp) / "out", files)
    elif args.folder:
        fetch(args.folder, FILES)
    else:
        ap.error("give the folder for the files")


if __name__ == "__main__":
    main()
