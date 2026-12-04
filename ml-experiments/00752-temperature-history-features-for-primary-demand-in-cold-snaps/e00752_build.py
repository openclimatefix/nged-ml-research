# ruff: noqa: E501
"""Experiment 752: build and check the stored feature tables (CPU only).

README. Writes, under `data/ml-experiments/<this experiment>/work/features/`:

- `climatology.npz` (one folder up): the frozen 16 x 12 x 48 climatology, written once.
- `era5_grid_table.npy`: the stage-1 columns at every grid half-hour, (16, grid, 16) float32 (130 MB).
- `runs_origins.npy` and `run_table_P<k>.npy`: each run's origin grid index and, per Primary, the
  columns of every run, (runs, 702, 16) float32 (99 MB per Primary, 1.6 GB in all).
- `runs_temp.npy`: the runs' ensemble-mean temperature, (runs, 16, 702) float32 (99 MB).
- `table_manifest.json`: the sha256 of every file above, the run count, the missing run dates, and the
  climatology's hash. The fit scripts check the manifest.

Commands (run with `taskset -c 24-29` under a memory-capped scope):

- `climatology`: build the frozen table and print its shape and hash.
- `era5`: build the stage-1 table.
- `runs [--primaries K ...]`: read every run summary and build the run tables (about 1 CPU-minute per
  Primary for every 100 runs; 35 minutes for all 16 Primaries).
- `manifest`: write the manifest.
- `show`: print the first and last values of every column for one row of each source.
"""

import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path

import e00752_features as f
import numpy as np


def _sha_file(path: Path) -> str:
    """Return the sha256 of a file, read in 64 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 26):
            digest.update(block)
    return digest.hexdigest()


def _atomic_save(path: Path, array: np.ndarray) -> None:
    """Write an array to `path` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array)
    tmp.rename(path)


def cmd_climatology() -> None:
    """Build the frozen climatology and print it."""
    era5 = f.load_era5()
    table, digest = f.build_climatology(era5=era5)
    print("climatology", table.shape, "sha256", digest, "window", f.CLIM_FIRST, "to", f.CLIM_LAST)
    assert str(np.load(f.climatology_path())["window_last"]) == str(f.CLIM_LAST)


def cmd_era5() -> None:
    """Build the stage-1 table."""
    era5 = f.load_era5()
    clim = f.climatology_on_grid(table=f.load_climatology())
    out = f.era5_grid_table(era5=era5, clim=clim)
    _atomic_save(f.table_dir() / "era5_grid_table.npy", out)
    print("era5 grid table", out.shape, "non-finite share", float((~np.isfinite(out)).mean()))


def cmd_runs(*, primaries: list[int]) -> None:
    """Read the runs and build the run tables of the named Primaries."""
    ids = f.primaries()["time_series_id"].to_list()
    origins, temp, problems = f.read_runs(ids=ids)
    print("runs", len(origins), "problems", problems)
    clim = f.climatology_on_grid(table=f.load_climatology())
    if not (f.table_dir() / "runs_temp.npy").exists():
        _atomic_save(f.table_dir() / "runs_origins.npy", origins)
        _atomic_save(f.table_dir() / "runs_temp.npy", temp)
    proxy = f.proxy_history(origins=origins, temp=temp)
    for k in primaries:
        path = f.table_dir() / f"run_table_P{k}.npy"
        if path.exists():
            print("exists", path.name)
            continue
        out = np.stack(
            [
                f.run_columns(run=r, origins=origins, temp=temp, proxy=proxy, clim=clim, k=k)
                for r in range(len(origins))
            ]
        ).astype(np.float32)
        _atomic_save(path, out)
        print(
            "Primary",
            k,
            out.shape,
            "non-finite share",
            float((~np.isfinite(out)).mean()),
            flush=True,
        )


def cmd_manifest() -> None:
    """Write the manifest of the stored tables."""
    folder = f.table_dir()
    files = [*sorted(folder.glob("*.npy")), f.climatology_path()]
    origins = np.load(folder / "runs_origins.npy")
    days = {int(o) // f.STEPS_PER_DAY for o in origins}
    first, last = min(days), max(days)
    missing = [d for d in range(first, last + 1) if d not in days]
    payload = {
        "files": {p.name: _sha_file(p) for p in files},
        "n_runs": len(origins),
        "missing_run_days_grid": missing,
        "missing_run_dates": [str((f.GRID_START + timedelta(days=int(d))).date()) for d in missing],
        "climatology_sha256": str(np.load(f.climatology_path())["sha256"]),
    }
    path = folder / "table_manifest.json"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.rename(path)
    print("manifest", path, "runs", len(origins), "missing", payload["missing_run_dates"])


def check_manifest() -> dict:
    """Return the manifest, raising if a stored file's name is absent (the full hash is checked by `leakage`)."""
    path = f.table_dir() / "table_manifest.json"
    payload = json.loads(path.read_text())
    for name in payload["files"]:
        target = f.climatology_path() if name == "climatology.npz" else f.table_dir() / name
        assert target.exists(), ("a manifest file is missing", name)
    return payload


def cmd_show() -> None:
    """Print one row of each source."""
    era5 = np.load(f.table_dir() / "era5_grid_table.npy", mmap_mode="r")
    print("ERA5 row, Primary 0, 2026-01-05 12:00 UTC")
    g = int((f.datetime(2026, 1, 5, 12, tzinfo=f.UTC) - f.GRID_START) / timedelta(minutes=30))
    for name, v in zip(f.TH_COLUMNS, era5[0, g], strict=True):
        print(f"  {name:20s} {v:10.3f}")
    origins = np.load(f.table_dir() / "runs_origins.npy")
    run = int(np.searchsorted(origins, g))
    table = np.load(f.table_dir() / "run_table_P0.npy", mmap_mode="r")
    print(f"ENS row, Primary 0, run {run}, lead 24 h")
    for name, v in zip(f.TH_COLUMNS, table[run, 47], strict=True):
        print(f"  {name:20s} {v:10.3f}")


def main() -> None:
    """Run one command."""
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("climatology", "era5", "runs", "manifest", "show"))
    p.add_argument("--primaries", nargs="*", type=int, default=list(range(16)))
    a = p.parse_args()
    assert os.environ.get("DATA_PATH_INTERNAL"), "set DATA_PATH_INTERNAL"
    {
        "climatology": cmd_climatology,
        "era5": cmd_era5,
        "manifest": cmd_manifest,
        "show": cmd_show,
    }.get(a.command, lambda: cmd_runs(primaries=a.primaries))()


if __name__ == "__main__":
    main()
