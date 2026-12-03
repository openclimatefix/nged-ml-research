# ruff: noqa: PLR0912, PLR0915
"""Experiment 741: prove that a renamed bundle holds the same numbers as its source bundle.

Usage: `python e00741_verify.py --src BUNDLE_727 --new BUNDLE_741`. The script does not import
`e00741_rename.py`, so a fault in the rename cannot hide itself. It checks five properties:

1. Every file of the source bundle, apart from `manifest.json`, `config.json`, `README.md`, and
   `reference_check.py`, exists in the new bundle at the renamed path with the same SHA-256, and the
   new bundle holds no other file apart from those four.
2. `config.json` holds the same JSON values, types, and key order as the source, once the source's
   key `components.step5` and `shared.network_name` are renamed.
3. `manifest.json` holds the same JSON values, types, and key order as the source, once the
   source's component key, kind, file paths, and network name are renamed, apart from `sha256` and
   the new `rename_reexport` section. `README.md` and `reference_check.py` have the hashes that
   `rename_reexport.code_sha256` records for this folder's copies at export time (stage 2 changed
   this folder's copies).
4. The `sha256` listing of the new manifest covers every file and matches the files on disk.
5. No file name, no key or value in the component sections of `config.json` and `manifest.json`,
   and neither `network_name` still contains `step5`.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Final

OLD: Final = "step5"
NEW: Final = "primary_substation_nn_v1"
NOT_COPIED: Final = frozenset({"manifest.json", "config.json", "README.md", "reference_check.py"})
MANIFEST_FIELDS_ALLOWED_TO_DIFFER: Final = frozenset({"sha256", "rename_reexport"})


def sha256(*, path: Path) -> str:
    """Return the hex SHA-256 of a file.

    Args:
        path: The file to hash.

    Returns:
        The digest as lower-case hex.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rename_text(*, text: str) -> str:
    """Rename the component's folders in one bundle-relative path.

    Args:
        text: A path relative to the bundle root.

    Returns:
        The path with `components/step5` and `fixtures/step5` renamed.
    """
    return text.replace(f"components/{OLD}", f"components/{NEW}").replace(
        f"fixtures/{OLD}", f"fixtures/{NEW}"
    )


def files_of(*, root: Path) -> dict[str, Path]:
    """Return every file under `root`, keyed by its path relative to `root`.

    Args:
        root: A bundle directory.

    Returns:
        A dict from the `/`-separated relative path to the absolute path.
    """
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def expected_manifest(*, old: dict[str, Any]) -> dict[str, Any]:
    """Apply the agreed renames to the source manifest, independently of the rename script.

    Args:
        old: The source bundle's `manifest.json`.

    Returns:
        The manifest the new bundle should hold, without the fields allowed to differ.
    """
    want = json.loads(json.dumps(old))
    component = want["components"].pop(OLD)
    assert not want["components"], want["components"]
    assert component["kind"] == "demand_network_step5"
    component["kind"] = NEW
    component["files"] = json.loads(rename_text(text=json.dumps(component["files"])))
    want["components"][NEW] = component
    want["network_name"] = NEW
    return {k: v for k, v in want.items() if k not in MANIFEST_FIELDS_ALLOWED_TO_DIFFER}


def main() -> None:
    """Run the five checks, print a summary, and exit with status 1 on any failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--new", required=True)
    args = parser.parse_args()
    src, new = Path(args.src).resolve(), Path(args.new).resolve()
    failures: list[str] = []

    old_files, new_files = files_of(root=src), files_of(root=new)
    copied = {rename_text(text=k): v for k, v in old_files.items() if k not in NOT_COPIED}
    extra = set(new_files) - set(copied) - NOT_COPIED
    missing = set(copied) - set(new_files)
    failures += [f"missing in new bundle: {p}" for p in sorted(missing)]
    failures += [f"unexpected file in new bundle: {p}" for p in sorted(extra)]
    n_bytes = 0
    n_identical = 0
    for relative, old_path in sorted(copied.items()):
        if relative in missing:
            continue
        if sha256(path=old_path) == sha256(path=new_files[relative]):
            n_identical += 1
            n_bytes += old_path.stat().st_size
        else:
            failures.append(f"bytes differ: {relative}")
    by_suffix: dict[str, int] = {}
    for relative in copied:
        suffix = Path(relative).suffix
        by_suffix[suffix] = by_suffix.get(suffix, 0) + 1

    old_config = json.loads((src / "config.json").read_text())
    new_config = json.loads((new / "config.json").read_text())
    want_config = json.loads(json.dumps(old_config))
    want_config["components"] = {NEW: want_config["components"].pop(OLD)}
    want_config["shared"]["network_name"] = NEW
    if json.dumps(new_config) != json.dumps(want_config):
        failures.append("config.json values differ beyond the renames")

    old_manifest = json.loads((src / "manifest.json").read_text())
    new_manifest = json.loads((new / "manifest.json").read_text())
    got = {k: v for k, v in new_manifest.items() if k not in MANIFEST_FIELDS_ALLOWED_TO_DIFFER}
    if json.dumps(got) != json.dumps(expected_manifest(old=old_manifest)):
        failures.append("manifest.json values differ beyond the renames")
    shipped_code = new_manifest["rename_reexport"]["code_sha256"]
    for shipped, source in (("README.md", "bundle_readme.md"), ("reference_check.py", None)):
        if sha256(path=new / shipped) != shipped_code[source or shipped]:
            failures.append(f"{shipped} differs from the copy that rename_reexport hashed")
    for relative, digest in old_manifest["sha256"].items():
        target = rename_text(text=relative)
        if relative not in NOT_COPIED and new_manifest["sha256"].get(target) != digest:
            failures.append(f"manifest hash of a copied file differs: {target}")

    listed = new_manifest["sha256"]
    on_disk = set(new_files) - {"manifest.json"}
    if set(listed) != on_disk:
        failures.append(f"sha256 listing differs from disk: {sorted(set(listed) ^ on_disk)}")
    failures += [
        f"hash mismatch: {name}"
        for name, digest in listed.items()
        if name in new_files and sha256(path=new_files[name]) != digest
    ]

    failures += [f"old name in path: {p}" for p in new_files if OLD in p]
    if OLD in json.dumps(new_config["components"]) or OLD in new_config["shared"]["network_name"]:
        failures.append("config.json still contains step5")
    if OLD in json.dumps(new_manifest["components"]) or OLD in new_manifest["network_name"]:
        failures.append("manifest components or network_name still contain step5")

    print(
        f"{n_identical} of {len(copied)} copied files byte-identical ({n_bytes / 2**20:.1f} MiB; "
        f"by type {dict(sorted(by_suffix.items()))})"
    )
    print("OK: all five checks pass" if not failures else f"{len(failures)} failures")
    for failure in failures:
        print("FAIL:", failure)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
