"""Experiment 741, stage 2: rename the grid index and the B1 columns in a renamed bundle.

Usage: `python e00741_rename_columns.py --src BUNDLE --out OUT`, where `BUNDLE` is a bundle that
`e00741_rename.py` wrote and `OUT` is `<00741 data folder>/bundles_column_renames/<arm>/<month>`.

Research calls the half-hourly time axis (half-hour 0 is 2019-09-01 00:00 UTC) the grid, and the 14
thermal-lag and solar-gain columns B1. The bundle calls them the half-hour index and
`trailing_weather`. The script renames, and changes no value:

- the JSON keys and values listed in `CONFIG_KEYS`, `COMPONENT_KEYS`, `TEXT_REPLACEMENTS`,
  `COLUMN_NAMES`, and `COLUMN_GROUPS`, in `config.json`, `columns.json`, `standardisers.json`, and
  `manifest.json`;
- the Parquet columns listed in `PARQUET_COLUMNS`, in every fixture and in
  `expected_weather_rows.parquet`. A renamed Parquet file is read and written with Polars (zstd);
  every other file is copied byte for byte.

File paths, the class string in `weights_index.json` (research code's own signature), and the
free-text export history in `manifest.json` keep their names. `README.md` and `reference_check.py`
are this folder's copies, which use the new names. The SHA-256 of every file is recomputed.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import polars as pl

HERE: Final = Path(__file__).resolve().parent
COMPONENT: Final = "primary_substation_nn_v1"
COMPONENT_DIR: Final = f"components/{COMPONENT}"
CONFIG_KEYS: Final = {
    "grid_start_utc": "half_hour_index_start_utc",
    "grid_step_minutes": "half_hour_index_step_minutes",
}
COMPONENT_KEYS: Final = {
    "lag_grid_index_columns": "lag_half_hour_index_columns",
    "n_b1": "n_trailing_weather",
    "b1_constants": "trailing_weather_constants",
}
SLICE_KEYS: Final = {"b1": "trailing_weather"}
STANDARDISER_KEYS: Final = {"b1": "trailing_weather"}
MANIFEST_SOURCE_KEYS: Final = {"b1_statistics": "trailing_weather_statistics"}
TEXT_REPLACEMENTS: Final = {
    "lags.rule": (
        ("grid steps of 30 min", "half-hour index steps of 30 min"),
        ("at the lag's grid index", "at the lag's half-hour index"),
    ),
    "expected_weather.rule": (
        ("at each lag's own grid index", "at each lag's own half-hour index"),
        ("with the 14 B1 slots set to 0", "with the 14 trailing_weather slots set to 0"),
    ),
}
COLUMN_NAMES: Final = {
    "day_lag_grid_index": "day_lag_half_hour_index",
    "week_lag_grid_index": "week_lag_half_hour_index",
}
COLUMN_GROUPS: Final = {"lag_grid_index": "lag_half_hour_index", "b1": "trailing_weather"}
PARQUET_COLUMNS: Final = {
    "grid_index": "half_hour_index",
    "grid_time": "half_hour_index_time",
    "target_grid_index": "target_half_hour_index",
    "origin_grid_index": "origin_half_hour_index",
    "raw__day_lag_grid_index": "raw__day_lag_half_hour_index",
    "raw__week_lag_grid_index": "raw__week_lag_half_hour_index",
    "std__day_lag_grid_index": "std__day_lag_half_hour_index",
    "std__week_lag_grid_index": "std__week_lag_half_hour_index",
}
REWRITTEN_JSON: Final = (
    "manifest.json",
    "config.json",
    f"{COMPONENT_DIR}/columns.json",
    f"{COMPONENT_DIR}/standardisers.json",
)
REPLACED_FILES: Final = ("README.md", "reference_check.py")
SOURCE_CODE_FILES: Final = (
    "e00741_rename_columns.py",
    "e00741_verify_columns.py",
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


def rename_keys(*, obj: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """Return `obj` with the keys in `names` renamed, in the same position.

    Args:
        obj: A JSON object.
        names: Old key to new key; every old key must be present.

    Returns:
        A new dict with the same values.
    """
    missing = set(names) - set(obj)
    assert not missing, f"keys not found: {sorted(missing)}"
    return {names.get(key, key): value for key, value in obj.items()}


def replace_text(*, text: str, replacements: tuple[tuple[str, str], ...]) -> str:
    """Return `text` with each phrase replaced exactly once.

    Args:
        text: A free-text rule from `config.json`.
        replacements: (old phrase, new phrase) pairs; each old phrase must occur exactly once.

    Returns:
        The text with the replacements applied.
    """
    for old, new in replacements:
        assert text.count(old) == 1, f"{old!r} occurs {text.count(old)} times"
        text = text.replace(old, new)
    return text


def renamed_config(*, config: dict[str, Any]) -> dict[str, Any]:
    """Return `config.json` with the grid and B1 names renamed.

    Args:
        config: The source bundle's `config.json`.

    Returns:
        A new dict with every value unchanged apart from the two rule texts.
    """
    out = dict(config)
    out["shared"] = rename_keys(obj=config["shared"], names=CONFIG_KEYS)
    component = rename_keys(obj=config["components"][COMPONENT], names=COMPONENT_KEYS)
    component["column_slices"] = rename_keys(obj=component["column_slices"], names=SLICE_KEYS)
    for path, replacements in TEXT_REPLACEMENTS.items():
        section, key = path.split(".")
        component[section] = {
            **component[section],
            key: replace_text(text=component[section][key], replacements=replacements),
        }
    out["components"] = {COMPONENT: component}
    return out


def renamed_columns(*, columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return `columns.json` with the grid-index names and the two groups renamed.

    Args:
        columns: The source bundle's `columns.json`.

    Returns:
        A new list, in the same order, with every other field unchanged.
    """
    out = []
    for column in columns:
        new = dict(column)
        new["name"] = COLUMN_NAMES.get(column["name"], column["name"])
        new["group"] = COLUMN_GROUPS.get(column["group"], column["group"])
        out.append(new)
    assert sum(c["name"] in COLUMN_NAMES for c in columns) == len(COLUMN_NAMES)
    return out


def renamed_manifest(*, manifest: dict[str, Any]) -> dict[str, Any]:
    """Return `manifest.json` with `source_chain_paths.b1_statistics` renamed and no `sha256`.

    Args:
        manifest: The source bundle's `manifest.json`.

    Returns:
        A new dict; every value is unchanged.
    """
    out = {key: value for key, value in manifest.items() if key != "sha256"}
    out["source_chain_paths"] = rename_keys(
        obj=manifest["source_chain_paths"], names=MANIFEST_SOURCE_KEYS
    )
    return out


def rename_parquet(*, src: Path, out: Path) -> list[str]:
    """Write `src` to `out` with the columns in `PARQUET_COLUMNS` renamed, or copy it unchanged.

    Args:
        src: A Parquet file of the source bundle.
        out: The file to write.

    Returns:
        The old names of the columns renamed; empty when the file was copied byte for byte.
    """
    names = [name for name in pl.read_parquet_schema(src) if name in PARQUET_COLUMNS]
    if not names:
        shutil.copyfile(src, out)
        return []
    frame = pl.read_parquet(src)
    frame.rename({name: PARQUET_COLUMNS[name] for name in names}).write_parquet(
        out, compression="zstd"
    )
    return names


def main() -> None:
    """Build the stage 2 bundle from a stage 1 bundle of experiment 741."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="a bundle written by e00741_rename.py")
    parser.add_argument(
        "--out", required=True, help="<00741 folder>/bundles_column_renames/<arm>/<month>"
    )
    args = parser.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    old_manifest = json.loads((src / "manifest.json").read_text())
    assert "rename_reexport" in old_manifest, "--src must be a bundle written by e00741_rename.py"
    assert out.parent.parent.name == "bundles_column_renames", out
    assert out.parent.parent.parent.name.startswith("00741-"), out
    assert out.parent.name == old_manifest["arm"], (out.parent.name, old_manifest["arm"])
    assert out.name == old_manifest["refit_month"], (out.name, old_manifest["refit_month"])
    if out.exists():
        print("skip: output exists", out)
        return
    final, out = out, out.with_name(out.name + ".partial")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    renamed_parquet_columns: dict[str, list[str]] = {}
    copied = 0
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        relative = path.relative_to(src).as_posix()
        if relative in REWRITTEN_JSON or relative in REPLACED_FILES:
            continue
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            names = rename_parquet(src=path, out=target)
            if names:
                renamed_parquet_columns[relative] = names
                continue
        else:
            shutil.copyfile(path, target)
        copied += 1

    write_json(
        obj=renamed_config(config=json.loads((src / "config.json").read_text())),
        path=out / "config.json",
    )
    write_json(
        obj=renamed_columns(columns=json.loads((src / COMPONENT_DIR / "columns.json").read_text())),
        path=out / COMPONENT_DIR / "columns.json",
    )
    write_json(
        obj=rename_keys(
            obj=json.loads((src / COMPONENT_DIR / "standardisers.json").read_text()),
            names=STANDARDISER_KEYS,
        ),
        path=out / COMPONENT_DIR / "standardisers.json",
    )
    shutil.copyfile(HERE / "bundle_readme.md", out / "README.md")
    shutil.copyfile(HERE / "reference_check.py", out / "reference_check.py")

    manifest = renamed_manifest(manifest=old_manifest)
    manifest["column_rename_reexport"] = {
        "renamed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_bundle": str(src),
        "source_manifest_sha256": sha256(path=src / "manifest.json"),
        "renames": {
            "config.json shared": CONFIG_KEYS,
            f"config.json components.{COMPONENT}": COMPONENT_KEYS,
            f"config.json components.{COMPONENT}.column_slices": SLICE_KEYS,
            f"config.json components.{COMPONENT} rule texts": {
                path: dict(pairs) for path, pairs in TEXT_REPLACEMENTS.items()
            },
            "columns.json name": COLUMN_NAMES,
            "columns.json group": COLUMN_GROUPS,
            "standardisers.json": STANDARDISER_KEYS,
            "manifest.json source_chain_paths": MANIFEST_SOURCE_KEYS,
            "parquet columns": PARQUET_COLUMNS,
        },
        "parquet_files_rewritten": renamed_parquet_columns,
        "note": (
            "Research calls the half-hour index the grid index, and the trailing_weather columns"
            " B1. Every value is unchanged; Parquet files with a renamed column are rewritten by"
            " Polars with zstd compression, and every other file apart from the four rewritten"
            " JSON files, README.md, and reference_check.py is a byte copy of the source bundle."
        ),
        "code_sha256": {name: sha256(path=HERE / name) for name in SOURCE_CODE_FILES},
        "git": git_state(),
    }
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest["sha256"] = {p.relative_to(out).as_posix(): sha256(path=p) for p in files}
    write_json(obj=manifest, path=out / "manifest.json")
    out.rename(final)
    print(
        "bundle written",
        final,
        f"{copied} files copied byte for byte, {len(renamed_parquet_columns)} Parquet files"
        f" rewritten, {len(files) + 1} files",
    )


if __name__ == "__main__":
    main()
