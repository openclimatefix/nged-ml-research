# ruff: noqa: E501, PT018
"""Experiment 752: the leakage test of the 16 columns (CPU only; runs before any fit).

README. Both parts read the same frozen climatology table `C`, which this script never rebuilds.

- **Part 1 (ENS rows).** It draws 10,000 random rows of the ENS stages (2,500 pairs of a run and a
  Primary, 4 random leads each) from runs between 2022-11-01 and 2026-06-30, spread over every
  refit month. For each pair it deletes every run initialised after the row's run (and never reads
  ERA5), rebuilds the 16 columns with `run_columns`, and requires values identical bit for bit to
  the stored table.
- **Part 2 (stage 1 rows).** It draws 10,000 random grid half-hours from 2019-09-17 to 2026-07-31 and
  Primaries. For each it sets ERA5 after the half-hour to missing, rebuilds the columns with
  `columns_from_series`, and requires values identical bit for bit to the stored stage-1 table.
- **Static checks.** The climatology window ends on 2024-03-31, the stored climatology equals its
  recorded hash, the feature module imports nothing that reads power and names no power variable, and
  the stored files' hashes equal the manifest.

Writes `work/checks/leakage_test.json` (and exits 1 on any failure). Usage:
`python e00752_leakage.py [--rows 10000]`.
"""

import argparse
import ast
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import e00752_build as build
import e00752_features as f
import numpy as np

SEED = 752


def static_checks() -> dict:
    """Return the results of the checks that need no rebuilding."""
    stored = np.load(f.climatology_path())
    assert (
        str(stored["window_last"]) == str(f.CLIM_LAST)
        and f.CLIM_LAST.date().isoformat() == "2024-03-31"
    )
    table = f.load_climatology()  # asserts the sha256
    tree = ast.parse(Path(f.__file__).read_text())
    imports = sorted(
        {
            (node.module or "") if isinstance(node, ast.ImportFrom) else a.name  # ty: ignore[missing-attribute, missing-union-attribute]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for a in (node.names if isinstance(node, ast.Import) else [node])
        }
    )
    assert not any("power" in name for name in imports), imports
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
    }
    assert not any("power" in name.lower() for name in names), [
        n for n in names if "power" in n.lower()
    ]
    manifest = build.check_manifest()
    for name, digest in manifest["files"].items():
        target = f.climatology_path() if name == "climatology.npz" else f.table_dir() / name
        assert build._sha_file(target) == digest, ("a stored file differs from the manifest", name)
    return {
        "climatology_window_last": str(f.CLIM_LAST),
        "climatology_shape": list(table.shape),
        "feature_module_imports": imports,
        "manifest_files_checked": len(manifest["files"]),
    }


def part1(*, rows: int) -> dict:
    """Rebuild ENS rows from runs truncated at the row's run and compare bit for bit."""
    folder = f.table_dir()
    origins, temp = np.load(folder / "runs_origins.npy"), np.load(folder / "runs_temp.npy")
    clim = f.climatology_on_grid(table=f.load_climatology())
    lo = int(
        np.searchsorted(
            origins,
            f.grid_index_of(
                us=np.array([int(datetime(2022, 11, 1, tzinfo=UTC).timestamp() * 1e6)])
            )[0],
        )
    )
    hi = int(
        np.searchsorted(
            origins,
            f.grid_index_of(us=np.array([int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1e6)]))[
                0
            ],
        )
    )
    rng = np.random.default_rng(SEED)
    pairs = rows // 4
    runs = rng.integers(lo, hi, size=pairs)
    prim = rng.integers(0, temp.shape[1], size=pairs)
    tables = [np.load(folder / f"run_table_P{k}.npy", mmap_mode="r") for k in range(temp.shape[1])]
    months: dict[str, int] = {}
    n_checked = n_nan = 0
    started = time.monotonic()
    for r, k in zip(runs, prim, strict=True):
        cut = int(r) + 1
        o, t = origins[:cut], temp[:cut]  # every run initialised after run r is deleted
        proxy = f.proxy_history(origins=o, temp=t)
        got = f.run_columns(run=int(r), origins=o, temp=t, proxy=proxy, clim=clim, k=int(k)).astype(
            np.float32
        )
        steps = rng.integers(0, f.RUN_STEPS, size=4)
        want = np.asarray(tables[int(k)][int(r)])
        assert np.array_equal(got[steps], want[steps], equal_nan=True), (
            int(r),
            int(k),
            steps.tolist(),
        )
        assert np.array_equal(got, want, equal_nan=True), ("a full run differs", int(r), int(k))
        n_checked += len(steps)
        n_nan += int((~np.isfinite(got[steps])).sum())
        day = datetime.fromtimestamp((f.GRID_US + int(origins[r]) * f.STEP_US) / 1e6, UTC)
        months[f"{day:%Y-%m}"] = months.get(f"{day:%Y-%m}", 0) + len(steps)
    return {
        "rows_checked": n_checked,
        "runs_pairs": int(pairs),
        "non_finite_values": n_nan,
        "rows_by_origin_month": dict(sorted(months.items())),
        "seconds": round(time.monotonic() - started, 1),
    }


def part2(*, rows: int) -> dict:
    """Recompute stage-1 rows with ERA5 after the half-hour set to missing, and compare bit for bit."""
    era5 = f.load_era5()
    clim = f.climatology_on_grid(table=f.load_climatology())
    table = np.load(f.table_dir() / "era5_grid_table.npy", mmap_mode="r")
    cal = f.calendar()
    ss = cal.season_start_idx(idx=np.arange(f.N_GRID))
    first = int((datetime(2019, 9, 17, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    last = int((datetime(2026, 7, 31, 23, 30, tzinfo=UTC) - f.GRID_START).total_seconds() // 1800)
    rng = np.random.default_rng(SEED + 1)
    pos = rng.integers(first, last + 1, size=rows)
    prim = rng.integers(0, era5.shape[0], size=rows)
    started = time.monotonic()
    for g, k in zip(pos, prim, strict=True):
        h = era5[int(k), : int(g) + 1].copy()  # ERA5 after the half-hour is removed (not present)
        pad = np.full(f.N_GRID - len(h), np.nan)  # the same grid, with the later half-hours missing
        full = np.concatenate([h, pad])
        got = f.columns_from_series(
            h=full, c=clim[int(k)], day_code=cal.day_code, season_start=ss, p=np.array([int(g)])
        )[0].astype(np.float32)
        assert np.array_equal(got, np.asarray(table[int(k), int(g)]), equal_nan=True), (
            int(g),
            int(k),
        )
    return {"rows_checked": int(rows), "seconds": round(time.monotonic() - started, 1)}


def main() -> None:
    """Run the static checks and both parts, write the result."""
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=10_000)
    p.add_argument("--out", type=Path, default=f.WORK_DIR / "work" / "checks" / "leakage_test.json")
    a = p.parse_args()
    result = {"static": static_checks()}
    print("static checks passed", result["static"], flush=True)
    result["part1_ens_rows"] = part1(rows=a.rows)
    print("part 1 passed", result["part1_ens_rows"], flush=True)
    result["part2_stage1_rows"] = part2(rows=a.rows)
    print("part 2 passed", result["part2_stage1_rows"], flush=True)
    result["passed"] = True
    result["finished_utc"] = datetime.now(UTC).isoformat()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(f"{a.out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(a.out)
    print("LEAKAGE TEST PASSED", a.out)


if __name__ == "__main__":
    main()
