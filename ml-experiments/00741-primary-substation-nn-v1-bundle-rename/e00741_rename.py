"""Experiment 741: re-export a format 2 bundle with the component named `primary_substation_nn_v1`.

Usage: `python e00741_rename.py --src BUNDLE --out OUT` (`OUT` must be
`<00741 data folder>/bundles/<arm>/<month>`, and `BUNDLE` an experiment 727 bundle). The script
copies every weight, standardiser, knot, and fixture file byte for byte, and changes only names:

- the folders `components/step5` and `fixtures/step5` become `components/primary_substation_nn_v1`
  and `fixtures/primary_substation_nn_v1`;
- in `config.json` and `manifest.json`, the key `components.step5` becomes
  `components.primary_substation_nn_v1`, and `network_name` (under `shared` in `config.json`, at
  the top level of `manifest.json`) becomes `primary_substation_nn_v1`;
- in `manifest.json`, the recipe kind `demand_network_step5` becomes `primary_substation_nn_v1`, and
  every file path under `components.<name>.files` points at the renamed folders;
- `README.md` and `reference_check.py` are this folder's copies at `STAGE_1_COMMIT`, which use the
  new component name and the stage 1 column names.

The manifest keeps the source bundle's research commit, refit, export checks, source paths, and
`code_sha256`, and gains a `rename_reexport` section, which holds the SHA-256 of this folder's code.
The SHA-256 of every file is recomputed.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

HERE: Final = Path(__file__).resolve().parent
STAGE_1_COMMIT: Final = "30d9efad64e0e7d24ac4cb93b4e6d628df061993"
"""The commit whose `bundle_readme.md` and `reference_check.py` stage 1 ships.

Stage 2 (`e00741_rename_columns.py`) changed this folder's copies to the column names of stage 2, so
stage 1 reads the copies that match its own `config.json` from git at this commit.
"""
OLD_NAME: Final = "step5"
NEW_NAME: Final = "primary_substation_nn_v1"
OLD_KIND: Final = "demand_network_step5"
NEW_KIND: Final = "primary_substation_nn_v1"
REWRITTEN_FILES: Final = ("manifest.json", "config.json", "README.md", "reference_check.py")
STAGE_1_SHIPPED: Final = ("bundle_readme.md", "reference_check.py")
REPO_ROOT: Final = HERE.parent.parent
SOURCE_CODE_FILES: Final = (
    "e00741_rename.py",
    "e00741_verify.py",
    "reference_check.py",
    "bundle_readme.md",
)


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


def stage_1_file(*, name: str) -> bytes:
    """Return a file of this folder as it was at `STAGE_1_COMMIT`.

    Args:
        name: A file name in this folder, one of `STAGE_1_SHIPPED`.

    Returns:
        The file's bytes at that commit.
    """
    assert name in STAGE_1_SHIPPED, name
    relative = HERE.relative_to(REPO_ROOT).as_posix()
    return subprocess.run(
        ["git", "show", f"{STAGE_1_COMMIT}:{relative}/{name}"],
        check=True,
        capture_output=True,
        cwd=REPO_ROOT,
    ).stdout


def write_json(*, obj: object, path: Path) -> None:
    """Write `obj` as indented JSON with a trailing newline, as experiment 727 does.

    Args:
        obj: A JSON-serialisable object.
        path: The file to write.
    """
    path.write_text(json.dumps(obj, indent=1) + "\n")


def git_state() -> dict[str, Any]:
    """Return the research repository's commit and whether tracked files differ from it.

    Returns:
        The commit hash, the count of modified tracked files, and the count of untracked files.
    """
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True, cwd=HERE
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], check=True, capture_output=True, text=True, cwd=HERE
    ).stdout.splitlines()
    return {
        "commit": commit,
        "dirty_tracked_files": sum(not line.startswith("??") for line in status),
        "untracked_files": sum(line.startswith("??") for line in status),
    }


def renamed_path(*, relative: str) -> str:
    """Return a bundle-relative path with the component folder renamed.

    Args:
        relative: A path relative to the bundle root, with `/` separators.

    Returns:
        The path with a leading `components/step5` or `fixtures/step5` renamed, or else unchanged.
    """
    for top in ("components", "fixtures"):
        prefix = f"{top}/{OLD_NAME}"
        if relative == prefix or relative.startswith(prefix + "/"):
            return f"{top}/{NEW_NAME}" + relative[len(prefix) :]
    return relative


def renamed_config(*, config: dict[str, Any]) -> dict[str, Any]:
    """Return `config.json` with the component key and the network name renamed.

    Args:
        config: The source bundle's `config.json`.

    Returns:
        A new dict, with the component's section unchanged and in the same position.
    """
    assert config["shared"]["network_name"] == OLD_NAME, config["shared"]["network_name"]
    assert list(config["components"]) == [OLD_NAME], list(config["components"])
    out = {**config, "components": {NEW_NAME: config["components"][OLD_NAME]}}
    out["shared"] = {**config["shared"], "network_name": NEW_NAME}
    return out


def renamed_files(*, files: dict[str, Any]) -> dict[str, Any]:
    """Return a component's file listing with every path renamed.

    Args:
        files: The `components.step5.files` section of the source manifest.

    Returns:
        The same keys, with each path (or list of paths) passed through `renamed_path`.
    """
    out: dict[str, Any] = {}
    for key, value in files.items():
        if isinstance(value, list):
            out[key] = [renamed_path(relative=v) for v in value]
        else:
            out[key] = renamed_path(relative=value)
    return out


def renamed_manifest(*, manifest: dict[str, Any]) -> dict[str, Any]:
    """Return `manifest.json` with the component key, kind, file paths, and network name renamed.

    Args:
        manifest: The source bundle's `manifest.json`.

    Returns:
        A new dict without `sha256`; every other field is unchanged and in the same position.
    """
    assert manifest["bundle_format_version"] == "2", manifest["bundle_format_version"]
    assert manifest["network_name"] == OLD_NAME, manifest["network_name"]
    assert list(manifest["components"]) == [OLD_NAME], list(manifest["components"])
    component = manifest["components"][OLD_NAME]
    assert component["kind"] == OLD_KIND, component["kind"]
    new_component = {
        key: (
            NEW_KIND if key == "kind" else renamed_files(files=value) if key == "files" else value
        )
        for key, value in component.items()
    }
    out: dict[str, Any] = {}
    for key, value in manifest.items():
        if key == "sha256":
            continue
        if key == "network_name":
            out[key] = NEW_NAME
        elif key == "components":
            out[key] = {NEW_NAME: new_component}
        else:
            out[key] = value
    return out


def main() -> None:
    """Build the renamed bundle from an experiment 727 bundle."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="an experiment 727 format 2 bundle")
    parser.add_argument("--out", required=True, help="<00741 folder>/bundles/<arm>/<month>")
    args = parser.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    old_manifest = json.loads((src / "manifest.json").read_text())
    assert out.parent.parent.parent.name.startswith("00741-"), (
        f"--out must be <00741 folder>/bundles/<arm>/<month>: {out}"
    )
    assert out.parent.name == old_manifest["arm"], (out.parent.name, old_manifest["arm"])
    assert out.name == old_manifest["refit_month"], (out.name, old_manifest["refit_month"])
    if out.exists():
        print("skip: output exists", out)
        return
    final, out = out, out.with_name(out.name + ".partial")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    copied = 0
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        relative = path.relative_to(src).as_posix()
        if relative in REWRITTEN_FILES:
            continue
        target = out / renamed_path(relative=relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        copied += 1

    config = json.loads((src / "config.json").read_text())
    write_json(obj=renamed_config(config=config), path=out / "config.json")
    for name, target in (
        ("bundle_readme.md", "README.md"),
        ("reference_check.py", "reference_check.py"),
    ):
        (out / target).write_bytes(stage_1_file(name=name))

    manifest = renamed_manifest(manifest=old_manifest)
    manifest["rename_reexport"] = {
        "renamed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_bundle": str(src),
        "source_manifest_sha256": sha256(path=src / "manifest.json"),
        "renames": {
            f"components/{OLD_NAME}/": f"components/{NEW_NAME}/",
            f"fixtures/{OLD_NAME}/": f"fixtures/{NEW_NAME}/",
            f"components.{OLD_NAME}": f"components.{NEW_NAME}",
            f"kind {OLD_KIND}": f"kind {NEW_KIND}",
            f"network_name {OLD_NAME}": f"network_name {NEW_NAME}",
        },
        "note": (
            "Weights, standardisers, offset knots, expected-weather rows, primaries, and fixtures"
            " are byte copies of the source bundle; config.json values are unchanged apart from"
            " the component key and shared.network_name. Paths under source_chain_paths and"
            " export_checks name research folders on disk and keep their original names."
        ),
        "code_sha256": {
            name: hashlib.sha256(stage_1_file(name=name)).hexdigest()
            if name in STAGE_1_SHIPPED
            else sha256(path=HERE / name)
            for name in SOURCE_CODE_FILES
        },
        "git": git_state(),
    }
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest["sha256"] = {p.relative_to(out).as_posix(): sha256(path=p) for p in files}
    write_json(obj=manifest, path=out / "manifest.json")
    out.rename(final)
    print("bundle written", final, f"{copied} files copied byte for byte,", len(files) + 1, "files")


if __name__ == "__main__":
    main()
