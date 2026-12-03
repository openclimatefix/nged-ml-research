# ruff: noqa: PLR0912, PLR0915
"""Experiment 741, stage 2: prove that the column-renamed bundle holds the same numbers.

Usage: `python e00741_verify_columns.py --src STAGE_1_BUNDLE --new STAGE_2_BUNDLE`. The script does
not import `e00741_rename_columns.py`: it applies the agreed renames to the stage 1 bundle by its
own code and compares. It checks six properties:

1. Both bundles hold the same file paths.
2. Every file apart from the four rewritten JSON files, the Parquet files with a renamed column,
   `README.md`, `reference_check.py`, and `manifest.json` has the SHA-256 of its stage 1 file.
3. Every Parquet file with a renamed column holds the same columns in the same order, with the
   agreed names, the same dtypes, the same nulls, and bit-identical values.
4. `config.json`, `columns.json`, `standardisers.json`, and `manifest.json` hold the same JSON
   values, types, and key order as stage 1 once the renames are applied (`manifest.json` apart from
   `sha256` and the new `column_rename_reexport`). `README.md` and `reference_check.py` equal this
   folder's copies.
5. The `sha256` listing of the new manifest covers every file and matches the files on disk.
6. No JSON key of the four rewritten files and no Parquet column still uses `grid` or `b1`, and no
   string value of the four files uses `grid` or `B1`, apart from `TEXT_ALLOWED_PATHS`,
   `TEXT_ALLOWED_SECTIONS`, and research paths on disk (`TEXT_ALLOWED_PHRASES`).
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Final

import polars as pl

COMPONENT: Final = "primary_substation_nn_v1"
CDIR: Final = f"components/{COMPONENT}"
NOT_COPIED: Final = frozenset(
    {
        "manifest.json",
        "config.json",
        f"{CDIR}/columns.json",
        f"{CDIR}/standardisers.json",
        "README.md",
        "reference_check.py",
    }
)
OLD_NAME_PATTERN: Final = re.compile(r"grid|(^|_)b1($|_)")
OLD_TEXT_PATTERN: Final = re.compile(r"grid|\bB1\b|\bb1\b|(^|_)b1($|_)", re.IGNORECASE)
TEXT_ALLOWED_PATHS: Final = frozenset({"export_checks/format_1_export/input_matrix"})
"""String values that keep an old name on purpose: free-text history of the format 1 export."""
TEXT_ALLOWED_SECTIONS: Final = ("column_rename_reexport", "sha256", "code_sha256")
TEXT_ALLOWED_PHRASES: Final = ("stats/B1/",)
"""Research paths on disk, which keep their folder names."""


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


def parquet_name(*, name: str) -> str:
    """Return the agreed bundle name of a Parquet column.

    Args:
        name: The stage 1 column name.

    Returns:
        The name with `grid_index` and `grid_time` renamed; other names unchanged.
    """
    return name.replace("grid_index", "half_hour_index").replace(
        "grid_time", "half_hour_index_time"
    )


def rekey(*, obj: dict[str, Any], old: str, new: str) -> dict[str, Any]:
    """Return `obj` with key `old` renamed to `new` in place of the old key.

    Args:
        obj: A JSON object that holds `old`.
        old: The key to rename.
        new: Its new name.

    Returns:
        A new dict in the same key order.
    """
    assert old in obj, old
    return {(new if k == old else k): v for k, v in obj.items()}


def expected_config(*, old: dict[str, Any]) -> dict[str, Any]:
    """Apply the agreed renames to the stage 1 `config.json`.

    Args:
        old: The stage 1 `config.json`.

    Returns:
        The `config.json` that stage 2 should hold.
    """
    want = json.loads(json.dumps(old))
    shared = rekey(obj=want["shared"], old="grid_start_utc", new="half_hour_index_start_utc")
    want["shared"] = rekey(obj=shared, old="grid_step_minutes", new="half_hour_index_step_minutes")
    c = want["components"][COMPONENT]
    c = rekey(obj=c, old="lag_grid_index_columns", new="lag_half_hour_index_columns")
    c = rekey(obj=c, old="n_b1", new="n_trailing_weather")
    c = rekey(obj=c, old="b1_constants", new="trailing_weather_constants")
    c["column_slices"] = rekey(obj=c["column_slices"], old="b1", new="trailing_weather")
    c["lags"]["rule"] = (
        c["lags"]["rule"]
        .replace("grid steps of 30 min", "half-hour index steps of 30 min")
        .replace("at the lag's grid index", "at the lag's half-hour index")
    )
    c["expected_weather"]["rule"] = (
        c["expected_weather"]["rule"]
        .replace("at each lag's own grid index", "at each lag's own half-hour index")
        .replace("with the 14 B1 slots set to 0", "with the 14 trailing_weather slots set to 0")
    )
    want["components"][COMPONENT] = c
    return want


def expected_columns(*, old: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the agreed renames to the stage 1 `columns.json`.

    Args:
        old: The stage 1 `columns.json`.

    Returns:
        The `columns.json` that stage 2 should hold.
    """
    want = json.loads(json.dumps(old))
    groups = {"lag_grid_index": "lag_half_hour_index", "b1": "trailing_weather"}
    for column in want:
        column["name"] = column["name"].replace("_lag_grid_index", "_lag_half_hour_index")
        column["group"] = groups.get(column["group"], column["group"])
    return want


def old_text_values(*, obj: object, path: str = "") -> list[str]:
    """Return the paths of string values that still use an old name, apart from the allowed ones.

    Args:
        obj: A parsed JSON value.
        path: The `/`-separated path of `obj` inside its file.

    Returns:
        One entry per offending value, as `path = value`.
    """
    if isinstance(obj, dict):
        return [
            hit
            for key, value in obj.items()
            if not (not path and key in TEXT_ALLOWED_SECTIONS)
            for hit in old_text_values(obj=value, path=f"{path}/{key}".lstrip("/"))
        ]
    if isinstance(obj, list):
        return [h for i, v in enumerate(obj) for h in old_text_values(obj=v, path=f"{path}[{i}]")]
    if (
        isinstance(obj, str)
        and OLD_TEXT_PATTERN.search(obj)
        and path not in TEXT_ALLOWED_PATHS
        and not any(phrase in obj for phrase in TEXT_ALLOWED_PHRASES)
    ):
        return [f"{path} = {obj[:80]}"]
    return []


def json_keys(*, obj: object) -> list[str]:
    """Return every key of every object nested in `obj`.

    Args:
        obj: A parsed JSON value.

    Returns:
        The keys, depth first.
    """
    if isinstance(obj, dict):
        return [k for key, value in obj.items() for k in (key, *json_keys(obj=value))]
    if isinstance(obj, list):
        return [k for value in obj for k in json_keys(obj=value)]
    return []


def compare_parquet(*, old: Path, new: Path) -> list[str]:
    """Compare a stage 1 Parquet file with its column-renamed stage 2 file.

    Args:
        old: The stage 1 file.
        new: The stage 2 file.

    Returns:
        The failures found; empty when every column is equal bit for bit.
    """
    a, b = pl.read_parquet(old), pl.read_parquet(new)
    failures = []
    if [parquet_name(name=n) for n in a.columns] != b.columns:
        return [f"{new.name}: column names or order differ"]
    if a.height != b.height:
        return [f"{new.name}: row counts differ"]
    for name in a.columns:
        sa, sb = a[name], b[parquet_name(name=name)]
        if sa.dtype != sb.dtype:
            failures.append(f"{new.name}:{name}: dtype {sa.dtype} against {sb.dtype}")
            continue
        if not sa.is_null().equals(sb.is_null()):
            failures.append(f"{new.name}:{name}: nulls differ")
            continue
        if sa.dtype.is_float():
            xa, xb = sa.fill_null(0).to_numpy(), sb.fill_null(0).to_numpy()
            if xa.tobytes() != xb.tobytes():
                failures.append(f"{new.name}:{name}: float bits differ")
        elif not sa.equals(sb, check_dtypes=True, check_names=False, null_equal=True):
            failures.append(f"{new.name}:{name}: values differ")
    return failures


def main() -> None:
    """Run the six checks, print a summary, and exit with status 1 on any failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--new", required=True)
    args = parser.parse_args()
    src, new = Path(args.src).resolve(), Path(args.new).resolve()
    here = Path(__file__).resolve().parent
    failures: list[str] = []

    old_files = {p.relative_to(src).as_posix(): p for p in src.rglob("*") if p.is_file()}
    new_files = {p.relative_to(new).as_posix(): p for p in new.rglob("*") if p.is_file()}
    if set(old_files) != set(new_files):
        failures.append(f"file paths differ: {sorted(set(old_files) ^ set(new_files))}")

    identical = 0
    renamed_parquet: dict[str, list[str]] = {}
    n_values = 0
    for relative, old_path in sorted(old_files.items()):
        if relative in NOT_COPIED or relative not in new_files:
            continue
        new_path = new_files[relative]
        if sha256(path=old_path) == sha256(path=new_path):
            identical += 1
            continue
        if old_path.suffix != ".parquet":
            failures.append(f"bytes differ: {relative}")
            continue
        old_columns = list(pl.read_parquet_schema(old_path))
        changed = [n for n in old_columns if parquet_name(name=n) != n]
        if not changed:
            failures.append(f"Parquet file rewritten without a renamed column: {relative}")
            continue
        failures += compare_parquet(old=old_path, new=new_path)
        renamed_parquet[relative] = changed
        frame = pl.read_parquet(old_path)
        n_values += frame.height * frame.width
    for relative, path in new_files.items():
        if path.suffix == ".parquet":
            bad = [n for n in pl.read_parquet_schema(path) if OLD_NAME_PATTERN.search(n)]
            failures += [f"old name in Parquet column {relative}:{n}" for n in bad]

    def load(root: Path, name: str) -> Any:
        return json.loads((root / name).read_text())

    checks = (
        ("config.json", expected_config(old=load(src, "config.json"))),
        (f"{CDIR}/columns.json", expected_columns(old=load(src, f"{CDIR}/columns.json"))),
        (
            f"{CDIR}/standardisers.json",
            rekey(obj=load(src, f"{CDIR}/standardisers.json"), old="b1", new="trailing_weather"),
        ),
    )
    for name, want in checks:
        got = load(new, name)
        if json.dumps(got) != json.dumps(want):
            failures.append(f"{name}: values differ beyond the renames")
        failures += [
            f"old name in {name} key: {k}" for k in json_keys(obj=got) if OLD_NAME_PATTERN.search(k)
        ]
        failures += [f"old name in {name} value: {v}" for v in old_text_values(obj=got)]

    old_manifest, new_manifest = load(src, "manifest.json"), load(new, "manifest.json")
    want = {k: v for k, v in old_manifest.items() if k != "sha256"}
    want["source_chain_paths"] = rekey(
        obj=want["source_chain_paths"], old="b1_statistics", new="trailing_weather_statistics"
    )
    got = {k: v for k, v in new_manifest.items() if k not in {"sha256", "column_rename_reexport"}}
    if json.dumps(got) != json.dumps(want):
        failures.append("manifest.json values differ beyond the renames")
    failures += [
        f"old name in manifest.json key: {k}"
        for k in json_keys(obj=got)
        if OLD_NAME_PATTERN.search(k)
    ]
    failures += [f"old name in manifest.json value: {v}" for v in old_text_values(obj=new_manifest)]
    for shipped, source in (("README.md", "bundle_readme.md"), ("reference_check.py", None)):
        if sha256(path=new / shipped) != sha256(path=here / (source or shipped)):
            failures.append(f"{shipped} differs from this folder's copy")

    listed = new_manifest["sha256"]
    on_disk = set(new_files) - {"manifest.json"}
    if set(listed) != on_disk:
        failures.append(f"sha256 listing differs from disk: {sorted(set(listed) ^ on_disk)}")
    failures += [
        f"hash mismatch: {name}"
        for name, digest in listed.items()
        if name in new_files and sha256(path=new_files[name]) != digest
    ]

    by_type: dict[str, list[str]] = {}
    for relative, names in renamed_parquet.items():
        by_type.setdefault(Path(relative).name, sorted(names))
    print(f"{identical} files byte-identical to stage 1")
    print(
        f"{len(renamed_parquet)} Parquet files rewritten with renamed columns, every column equal"
        f" in dtype, nulls, and bits ({n_values:,} values compared): {by_type}"
    )
    print("config.json, columns.json, standardisers.json, manifest.json compared after renames")
    print("OK: all six checks pass" if not failures else f"{len(failures)} failures")
    for failure in failures:
        print("FAIL:", failure)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
