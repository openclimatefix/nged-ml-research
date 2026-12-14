"""Experiment 776: copy the finished GSP bundle and add the manifest field production reads (CPU).

Production's `scripts/deploy/verify_bundle.py` requires each of `holidays` and `pvlib` to be either
recorded in `library_versions` or named in `libraries_not_applicable`. The bundle that
`e00776_finalise.py` finishes records neither. The GSP network's input columns use both libraries
(`pvlib` for the sun columns, `holidays` for the calendar columns), so this script copies the
bundle to a new folder and records the versions that research's and production's lock files both
hold. It also checks that `library_versions` names torch 2.15.0 and that every file still matches
the SHA-256 in the manifest. It copies every weight file unchanged, so nothing is refitted or
re-exported.

Usage: python e00776_prod_ready.py SOURCE_BUNDLE_DIR TARGET_BUNDLE_DIR
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Final

LIBRARY_VERSIONS: Final[dict[str, str]] = {"holidays": "0.107", "pvlib": "0.16.1"}
REQUIRED_TORCH: Final[str] = "2.15.0"


def main() -> None:
    """Copy the bundle and patch the manifest of the copy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args()
    source, target = Path(args.source).resolve(), Path(args.target).resolve()
    assert not target.exists(), f"{target} exists; refusing to overwrite"
    shutil.copytree(source, target)
    path = target / "manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["library_versions"]["torch"] == REQUIRED_TORCH, manifest["library_versions"]
    manifest["library_versions"].update(LIBRARY_VERSIONS)
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == digest, name
    print("wrote", path, "with library_versions", manifest["library_versions"])


if __name__ == "__main__":
    main()
