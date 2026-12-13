r"""Download Sheffield Solar's PV_Live solar generation for Great Britain and its 14 licence areas.

Experiment 802 gives K1 the solar generation that actually happened. PV_Live's national series is
`pes_id` 0, and the 14 licence areas are the GSP groups. Run it for 2020-10-01 to 2026-05-31:

    PYTHONPATH=studies/market_downloads PYTHONUNBUFFERED=1 .venv/bin/python \
        ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/e00802_fetch_pv_live.py

Each (area, month) is one request, written to `_month_cache/` as it arrives, so a crash loses at
most one request and a re-run fetches only what is missing. Pass `--start`, `--end` (inclusive),
and `--output-root` for a small test run. The helpers come from `studies/market_downloads`, which
is why that folder is on `PYTHONPATH`.
"""

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import polars as pl
from fetch_bmu_dispatch import month_chunks
from fetch_system_series import UTC_TIME
from market_common import (
    FETCH_THREADS,
    IncompleteChunkError,
    expected_half_hour_starts,
    fetch_missing_chunks,
    get_json,
    read_chunks,
    summarise_gaps,
    write_lineage,
    write_parquet_atomic,
    write_readme,
)
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SCRIPT_PATH: Final[str] = (
    "ml-experiments/00802-national-demand-gb-part-2b-pvlive-oracle/e00802_fetch_pv_live.py"
)
SOURCE_PAGE: Final[str] = "https://www.solar.sheffield.ac.uk/pvlive/"
API_URL: Final[str] = "https://api.pvlive.uk/pvlive/api/v4/pes/{pes_id}"
PES_LIST_URL: Final[str] = "https://api.pvlive.uk/pvlive/api/v4/pes_list"
NATIONAL_PES_ID: Final[int] = 0
GROUP_PES_IDS: Final[dict[int, str]] = {
    10: "_A",
    11: "_B",
    12: "_C",
    13: "_D",
    14: "_E",
    15: "_F",
    16: "_G",
    17: "_P",
    18: "_N",
    19: "_J",
    20: "_H",
    21: "_K",
    22: "_L",
    23: "_M",
}
"""The 14 licence areas as PV_Live numbers them, mapped to the GSP group letter.

The numbers do not follow the letters. `check_pes_list` compares this table with PV_Live's own
`pes_list` before each run.
"""
AREAS: Final[dict[int, str]] = {NATIONAL_PES_ID: "GB", **GROUP_PES_IDS}
FIRST_DAY: Final[date] = date(2020, 10, 1)
LAST_DAY: Final[date] = date(2026, 5, 31)
HALF_HOUR: Final[timedelta] = timedelta(minutes=30)
REQUEST_TIME: Final[str] = "%Y-%m-%dT%H:%M:%S"
OUTPUT_FOLDER: Final[str] = "00802-national-demand-gb-part-2b-pvlive-oracle"
LICENCE: Final[str] = (
    "PV_Live's page (<https://www.solar.sheffield.ac.uk/pvlive/>) states that PV_Live by Sheffield "
    "Solar is licensed under CC BY 4.0, read on {read_on}. The API needs no key or payment."
)
ATTRIBUTION: Final[str] = (
    "Sheffield Solar PV_Live (<https://www.solar.sheffield.ac.uk/pvlive/>), "
    "licensed under CC BY 4.0."
)
SCHEMA: Final[dict[str, Any]] = {
    "time": UTC_TIME,
    "pes_id": pl.Int16,
    "area": pl.String,
    "generation_mw": pl.Float64,
    "installed_capacity_mwp": pl.Float64,
    "capacity_mwp": pl.Float64,
    "updated_at": UTC_TIME,
}
COLUMN_DOCS: Final[dict[str, str]] = {
    "time": "UTC start of the half-hour. PV_Live labels each half-hour by its end, so this "
    "column is PV_Live's `datetime_gmt` minus 30 minutes.",
    "pes_id": "PV_Live's number for the area (0 is Great Britain).",
    "area": "`GB` for the national series, else the GSP group letter from PV_Live's `pes_list`.",
    "generation_mw": "Estimated solar generation of the area, MW, averaged over the half-hour.",
    "installed_capacity_mwp": "Installed capacity PV_Live assumed for the area, MWp.",
    "capacity_mwp": "The capacity PV_Live normalises against, MWp.",
    "updated_at": "When PV_Live last updated this estimate (UTC).",
}


def check_pes_list() -> None:
    """Raise if PV_Live's own list disagrees with `AREAS`."""
    body = get_json(url=PES_LIST_URL)
    letters = {pes_id: letter for pes_id, letter, _ in body["data"]}
    wrong = {
        pes_id: letters.get(pes_id)
        for pes_id, letter in GROUP_PES_IDS.items()
        if letters.get(pes_id) != letter
    }
    if wrong or NATIONAL_PES_ID not in letters:
        raise ValueError(f"AREAS disagrees with PV_Live's pes_list: {wrong}")
    missing = set(letters) - set(AREAS)
    if missing:
        raise ValueError(f"PV_Live lists areas this script does not fetch: {sorted(missing)}")


def parse_pes_rows(*, body: object, pes_id: int) -> pl.DataFrame:
    """Turn one PV_Live response into the tidy table, shifting each label back to the start.

    Args:
        body: The decoded JSON response.
        pes_id: The area the request asked for.

    Returns:
        The rows, sorted by time.

    Raises:
        TypeError: If the body is not a PV_Live response.
    """
    if not isinstance(body, dict) or "data" not in body:
        raise TypeError(f"PES {pes_id}: expected a PV_Live response, got {str(body)[:200]!r}")
    frame = pl.DataFrame(body["data"], schema=dict.fromkeys(body["meta"], pl.String), orient="row")
    return frame.select(
        time=pl.col("datetime_gmt").str.to_datetime(
            format="%Y-%m-%dT%H:%M:%SZ", time_zone="UTC", time_unit="us"
        )
        - HALF_HOUR,
        pes_id=pl.col("pes_id").cast(pl.Int16),
        area=pl.lit(AREAS[pes_id]),
        generation_mw=pl.col("generation_mw").cast(pl.Float64),
        installed_capacity_mwp=pl.col("installedcapacity_mwp").cast(pl.Float64),
        capacity_mwp=pl.col("capacity_mwp").cast(pl.Float64),
        updated_at=pl.col("updated_gmt").str.to_datetime(
            format="%Y-%m-%dT%H:%M:%SZ", time_zone="UTC", time_unit="us"
        ),
    ).sort("time")


def fetch_chunk(key: str) -> pl.DataFrame:
    """Fetch one `<pes_id>_<first>_<day after last>` chunk and keep the half-hours it names.

    Args:
        key: The chunk key.

    Returns:
        The chunk's rows.

    Raises:
        IncompleteChunkError: If PV_Live returns fewer half-hours than the chunk spans.
    """
    pes_text, first_text, after_text = key.split("_")
    pes_id = int(pes_text)
    first, after = date.fromisoformat(first_text), date.fromisoformat(after_text)
    # PV_Live labels a half-hour by its end, so the half-hours starting in [first, after) carry
    # labels from first + 30 minutes to after, inclusive.
    window_start = datetime(first.year, first.month, first.day, tzinfo=UTC)
    window_end = datetime(after.year, after.month, after.day, tzinfo=UTC)
    body = get_json(
        url=API_URL.format(pes_id=pes_id),
        params=[
            ("start", f"{window_start + HALF_HOUR:{REQUEST_TIME}}"),
            ("end", f"{window_end:{REQUEST_TIME}}"),
            ("extra_fields", "installedcapacity_mwp,capacity_mwp,updated_gmt"),
            ("data_format", "json"),
        ],
    )
    frame = parse_pes_rows(body=body, pes_id=pes_id)
    frame = frame.filter(pl.col("time").is_between(window_start, window_end, closed="left"))
    expected = int((window_end - window_start) / HALF_HOUR)
    if frame["time"].n_unique() < expected:
        raise IncompleteChunkError(
            f"PES {pes_id} chunk {key} has {frame.height} of {expected} rows"
        )
    return frame


def chunk_keys(*, start: date, end: date) -> list[str]:
    """Return one key per area and calendar month of `start..end`.

    Args:
        start: The first day, inclusive.
        end: The last day, inclusive.

    Returns:
        The keys.
    """
    return [f"{pes_id}_{month}" for pes_id in AREAS for month in month_chunks(start=start, end=end)]


def run(*, root: Path, start: date, end: date, threads: int) -> pl.DataFrame:
    """Download the 15 areas, write the parquet, the lineage note, and the README.

    Args:
        root: The folder that receives `pv_live/`.
        start: The first day, inclusive.
        end: The last day, inclusive.
        threads: The number of concurrent requests.

    Returns:
        The combined table.
    """
    check_pes_list()
    output_dir = root / "pv_live"
    cache_dir = output_dir / "_month_cache"
    keys = chunk_keys(start=start, end=end)
    outcome = fetch_missing_chunks(
        cache_dir=cache_dir, keys=keys, fetch=fetch_chunk, label="pv_live", threads=threads
    )
    frame = read_chunks(cache_dir=cache_dir, keys=keys, schema=SCHEMA).sort("pes_id", "time")
    write_parquet_atomic(frame=frame, path=output_dir / "pv_live.parquet")
    expected = expected_half_hour_starts(start=start, end=end)
    checks = {
        area: summarise_gaps(expected=expected, actual=frame.filter(pl.col("area") == area)["time"])
        for area in AREAS.values()
    }
    write_lineage(
        product_dir=output_dir,
        note={
            "source_address": API_URL,
            "window": [start.isoformat(), end.isoformat()],
            "script": SCRIPT_PATH,
            "areas": AREAS,
            "chunks_not_published": sorted(outcome["not_published"]),
            "rows": frame.height,
            "null_counts": dict(zip(frame.columns, frame.null_count().row(0), strict=True)),
            "latest_update": frame["updated_at"].max(),
            "earliest_update": frame["updated_at"].min(),
            "checks": checks,
            "attribution": ATTRIBUTION,
        },
    )
    write_readme(
        product_dir=output_dir,
        title="Sheffield Solar PV_Live solar generation, Great Britain and its 14 licence areas",
        source_page=SOURCE_PAGE,
        script_path=SCRIPT_PATH,
        attribution=ATTRIBUTION,
        cache_hint="_month_cache/",
        licence=LICENCE.format(read_on=datetime.now(UTC).date().isoformat()),
        timestamp_convention=COLUMN_DOCS["time"],
        columns=COLUMN_DOCS,
        row_summary="\n".join(
            f"- {area}: {gaps['distinct_rows']} of {gaps['expected_rows']} half-hours, "
            f"{gaps['missing_count']} missing."
            for area, gaps in checks.items()
        ),
        gotchas=[
            (
                "PV_Live revises its estimates, so a re-download can change values; `updated_at` "
                "says when each value was last revised. Every value here is the latest revision."
            ),
            (
                "PV_Live numbers the areas in a different order from the GSP group letters, so "
                "always join on `area`."
            ),
        ],
        purpose="Public data for experiment 802, which gives K1 the actual solar generation.",
    )
    print(f"pv_live: wrote {frame.height} rows")
    return frame


def main() -> None:
    """Parse the command line and run the download."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ML_EXPERIMENTS_DATA_DIR / OUTPUT_FOLDER / "inputs",
    )
    parser.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    parser.add_argument("--end", type=date.fromisoformat, default=LAST_DAY)
    parser.add_argument("--threads", type=int, default=FETCH_THREADS)
    args = parser.parse_args()
    run(root=args.output_root, start=args.start, end=args.end, threads=args.threads)
    print(f"Finished at {datetime.now(UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
