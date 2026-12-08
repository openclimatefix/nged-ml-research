"""Find which stored solar file the user read, from private q50 values and q99 peaks.

The query is a private JSON file, `<data folder>/private/identity_query.json`, which this script
only reads and which never goes to git:

```json
{"time_series_id": 0,
 "q50_points": [{"power_fcst_init_time": "<UTC>", "valid_time": "<UTC>", "q50_mw": 0.0}],
 "q99_peaks": [{"power_fcst_init_time": "<UTC>", "date": "<YYYY-MM-DD>", "q99_peak_mw": 0.0,
                "reading_mw": 0.0}]}
```

A candidate file matches when every q50 point agrees to 1e-5 MW and every plotted q99 peak (the
largest q99 of the origin's rows on that UTC date) agrees to the plot's reading precision
(`reading_mw`). Only forecast quantiles are read; no observed power is. The farm, the valid times,
and the values stay in the private report `private/file_identity_report.txt`; the console prints
only each candidate file's name and its two match flags.

The candidates are `solar.parquet` and `solar_calibrated.parquet` in the shared backtest folder,
and every parquet file under the `export/` folders of experiments 742 and 745. If none matches,
the report says so, and the full run waits for the maintainer.

```bash
PYTHONPATH=<666>:<742>:<745>:<775 folder> .venv/bin/python e00775_file_identity.py
```
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00745_common as e745_paths  # ty: ignore[unresolved-import]
import e00775_common as paths
import polars as pl

e745_paths.require_attributes(
    required={
        common: ("OUTPUT_DIR",),
        e742_paths: ("DATA_DIR",),
        e745_paths: ("DATA_DIR", "require_attributes"),
    }
)

QUERY_PATH: Final[Path] = Path(
    os.environ.get("E00775_IDENTITY_QUERY", paths.DATA_DIR / "private" / "identity_query.json")
)
REPORT_PATH: Final[Path] = paths.DATA_DIR / "private" / "file_identity_report.txt"
Q50_TOLERANCE_MW: Final[float] = 1e-5


def candidates() -> list[Path]:
    """Return the candidate files: the shared folder's solar files and the experiments' exports."""
    shared = [common.OUTPUT_DIR / "solar.parquet", common.OUTPUT_DIR / "solar_calibrated.parquet"]
    exported = sorted(
        [
            *(e742_paths.DATA_DIR / "export").glob("*/*.parquet"),
            *(e745_paths.DATA_DIR / "export").glob("*/solar.parquet"),
        ]
    )
    return [p for p in [*shared, *exported] if p.exists()]


def parse(text: str) -> datetime:
    """Return a UTC datetime from an ISO string."""
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def match_file(*, path: Path, query: dict) -> tuple[bool, bool, list[str]]:
    """Return whether the q50 points match, whether the q99 peaks match, and private details."""
    farm = query["time_series_id"]
    frame = (
        pl.scan_parquet(path)
        .filter(pl.col("time_series_id") == farm)
        .select("valid_time", "power_fcst_init_time", "q50", "q99")
        .collect()
    )
    details = []
    q50_ok = True
    for point in query["q50_points"]:
        rows = frame.filter(
            (pl.col("power_fcst_init_time") == parse(point["power_fcst_init_time"]))
            & (pl.col("valid_time") == parse(point["valid_time"]))
        )
        found = float(rows["q50"][0]) if rows.height else None
        ok = found is not None and abs(found - point["q50_mw"]) <= Q50_TOLERANCE_MW
        q50_ok &= ok
        details.append(
            f"q50 point {point['valid_time']}: file {found}, query {point['q50_mw']}, {ok}"
        )
    q99_ok = True
    for peak in query["q99_peaks"]:
        day = datetime.fromisoformat(peak["date"]).date()
        rows = frame.filter(
            (pl.col("power_fcst_init_time") == parse(peak["power_fcst_init_time"]))
            & ((pl.col("valid_time") - pl.duration(minutes=15)).dt.date() == day)
        )
        found = float(rows["q99"].max()) if rows.height else None  # ty: ignore[invalid-argument-type]
        ok = found is not None and abs(found - peak["q99_peak_mw"]) <= peak["reading_mw"]
        q99_ok &= ok
        details.append(f"q99 peak {peak['date']}: file {found}, query {peak['q99_peak_mw']}, {ok}")
    return q50_ok, q99_ok, details


def main() -> None:
    """Check every candidate against the private query and write the private report."""
    if not QUERY_PATH.exists():
        msg = f"{QUERY_PATH} is missing; the maintainer's brief holds the private values"
        raise FileNotFoundError(msg)
    query = json.loads(QUERY_PATH.read_text())
    lines = []
    matches = []
    for path in candidates():
        q50_ok, q99_ok, details = match_file(path=path, query=query)
        print(
            f"{path.parent.name}/{path.name}: q50 match {q50_ok}, q99 peak match {q99_ok}",
            flush=True,
        )
        lines.append(f"{path}: q50 {q50_ok}, q99 {q99_ok}")
        lines.extend(f"    {d}" for d in details)
        if q50_ok and q99_ok:
            matches.append(path)
    lines.append(
        "MATCH: " + ", ".join(str(p) for p in matches) if matches else "NO CANDIDATE FILE MATCHES"
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"{len(matches)} matching file(s); private report written", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
