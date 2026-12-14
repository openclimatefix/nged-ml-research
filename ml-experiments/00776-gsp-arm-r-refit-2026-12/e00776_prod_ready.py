"""Experiment 776: copy the finished GSP bundle and record the libraries production checks (CPU).

Production's `scripts/deploy/verify_bundle.py` requires each of `holidays` and `pvlib` to be either
recorded in `library_versions` or named in `libraries_not_applicable`. The bundle that
`e00776_finalise.py` finishes records neither. The GSP network's input columns use both libraries
(`pvlib` for the sun columns, `holidays` for the calendar columns), so this script copies the
bundle to a new folder and records the two versions that the research commit named in the manifest
locked, read from that commit's `uv.lock` with `git show`. It checks that `library_versions` names
torch 2.15.0 and that every file still matches the SHA-256 in the manifest. It copies every weight
file unchanged, so nothing is refitted or re-exported.

The script builds the copy in a sibling folder and renames it into place, so the target folder is
either absent or complete. A rerun with a target that already verifies changes nothing.

Usage: python e00776_prod_ready.py [SOURCE_BUNDLE_DIR [TARGET_BUNDLE_DIR]]
Run it from the research checkout. The defaults are `bundle/2026-12` and
`bundle_prod_ready/2026-12` in experiment 776's folder under `DATA_PATH_INTERNAL`.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Final

from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00776-gsp-arm-r-refit-2026-12"
LIBRARIES: Final[tuple[str, ...]] = ("holidays", "pvlib")
REQUIRED_TORCH: Final[str] = "2.15.0"


def locked_version(*, commit: str, library: str) -> str:
    """Return the version of `library` in the `uv.lock` of the research commit `commit`.

    Args:
        commit: A commit of the research repository that the current directory belongs to.
        library: The name of a package in the lock file.

    Returns:
        The locked version string.

    Raises:
        ValueError: If the lock file at the commit has no entry for the library.
    """
    lock = subprocess.run(
        ["git", "show", f"{commit}:uv.lock"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    match = re.search(rf'^name = "{library}"\nversion = "([^"]+)"', lock, flags=re.MULTILINE)
    if match is None:
        msg = f"uv.lock at {commit} has no entry for {library}"
        raise ValueError(msg)
    return match.group(1)


def check_files(*, bundle: Path, manifest: dict[str, Any]) -> None:
    """Raise if a file of the bundle differs from the SHA-256 in its manifest.

    Args:
        bundle: The bundle folder.
        manifest: The parsed `manifest.json` of the bundle.

    Raises:
        ValueError: If a listed file is missing or its digest differs.
    """
    for name, digest in manifest["sha256"].items():
        path = bundle / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            msg = f"{path} is missing or differs from the SHA-256 in the manifest"
            raise ValueError(msg)


def expected_versions(*, manifest: dict[str, Any]) -> dict[str, str]:
    """Return `library_versions` of the manifest with the locked `holidays` and `pvlib` added.

    Args:
        manifest: The parsed manifest of the source bundle.

    Returns:
        The full `library_versions` mapping of the new bundle.

    Raises:
        ValueError: If the manifest does not record torch 2.15.0.
    """
    versions: dict[str, str] = dict(manifest["library_versions"])
    if versions.get("torch") != REQUIRED_TORCH:
        msg = f"the manifest records torch {versions.get('torch')}, not {REQUIRED_TORCH}"
        raise ValueError(msg)
    commit = manifest["research_git"]["commit"]
    for library in LIBRARIES:
        versions[library] = locked_version(commit=commit, library=library)
    return versions


def main() -> None:
    """Copy the bundle and patch the manifest of the copy, or confirm that a copy is done."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=EXPERIMENT_DIR / "bundle/2026-12")
    parser.add_argument(
        "target", nargs="?", type=Path, default=EXPERIMENT_DIR / "bundle_prod_ready/2026-12"
    )
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if target == source or source in target.parents or target in source.parents:
        msg = f"the target {target} and the source {source} must not contain each other"
        raise ValueError(msg)
    source_manifest = json.loads((source / "manifest.json").read_text())
    check_files(bundle=source, manifest=source_manifest)
    versions = expected_versions(manifest=source_manifest)
    if target.exists():
        target_manifest = json.loads((target / "manifest.json").read_text())
        check_files(bundle=target, manifest=target_manifest)
        if target_manifest["library_versions"] != versions:
            msg = f"{target} verifies but records other versions; delete it and rerun"
            raise ValueError(msg)
        print(target, "already holds the patched bundle; nothing changed")
        return
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    shutil.copytree(source, partial)
    manifest = json.loads((partial / "manifest.json").read_text())
    manifest["library_versions"] = versions
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    check_files(bundle=partial, manifest=manifest)
    partial.rename(target)
    print("wrote", target / "manifest.json", "with library_versions", versions)


if __name__ == "__main__":
    main()
