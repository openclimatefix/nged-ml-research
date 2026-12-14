"""Experiment 807: rewrite a facts json compactly, so it fits under the 500 KB hook limit.

`write_facts` writes two-space-indented json. This script reads that file, writes the same object
with no whitespace between tokens (`json.dumps` with `separators=(",", ":")`), and checks that
`json.loads` of the output equals `json.loads` of the input. It prints the size and SHA-256 of both
files. It changes no value and keeps the key order.

Run it as `.venv/bin/python e00807_compact_facts.py INPUT OUTPUT`, where OUTPUT differs from INPUT.
"""

import hashlib
import json
import sys
from pathlib import Path


def compact(*, source: Path, target: Path) -> None:
    """Write `source`'s json object compactly to `target` and verify the two parse equal."""
    if source.resolve() == target.resolve():
        raise ValueError("The output must differ from the input.")
    original = json.loads(source.read_text())
    target.write_text(json.dumps(original, separators=(",", ":")))
    if json.loads(target.read_text()) != original:
        raise ValueError(f"{target} does not parse to the same object as {source}.")
    for path in (source, target):
        data = path.read_bytes()
        print(f"{path}: {len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    compact(source=Path(sys.argv[1]), target=Path(sys.argv[2]))
