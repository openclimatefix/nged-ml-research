"""Fetch Sheffield Solar PV_Live regional estimates of embedded solar output for two GSP regions.

PV_Live (<https://www.solar.sheffield.ac.uk/pvlive/>) publishes half-hourly estimates of solar
generation per grid supply point (GSP) region. Experiment 749 uses region `BICF_1` (PV_Live
`gsp_id` 24, series 28) and `WALP_B` (`gsp_id` 298, series 27) in a read-only diagnostic of arm R's
daytime errors. The values are the latest revision at fetch time (ex post), not what was known at
a forecast origin. `datetime_gmt` marks the end of each half-hour period.

Each quarter of each region is one request, cached as its own CSV and skipped when present, so a
rerun resumes. Run:

    .venv/bin/python \
        ml-experiments/00749-gsp-weather-over-the-served-area/e00749_fetch_pvlive.py
"""

import datetime as dt
import time
import urllib.request
from pathlib import Path
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

BASE_URL: Final[str] = "https://api.pvlive.uk/pvlive/api/v4"
GSP_IDS: Final[dict[int, int]] = {28: 24, 27: 298}
"""Map from our time-series id to PV_Live's `gsp_id`."""
FIRST_QUARTER: Final[dt.date] = dt.date(2024, 1, 1)
END: Final[dt.date] = dt.date(2026, 12, 1)
OUT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00749-gsp-weather-over-the-served-area" / "pvlive"
PAUSE_SECONDS: Final[float] = 2.0
HEADER: Final[str] = (
    "gsp_id,datetime_gmt,generation_mw,installedcapacity_mwp,capacity_mwp,updated_gmt"
)


def quarter_starts(*, first: dt.date, end: dt.date) -> list[dt.date]:
    """List the first day of each quarter from `first` up to but not including `end`.

    Args:
        first: The first quarter's start date.
        end: The date the list stops before.

    Returns:
        The quarter start dates.
    """
    starts = []
    day = first
    while day < end:
        starts.append(day)
        month = day.month + 3
        day = dt.date(day.year + (month - 1) // 12, (month - 1) % 12 + 1, 1)
    return starts


def fetch_chunk(*, gsp_id: int, start: dt.date, stop: dt.date) -> str:
    """Download one chunk of PV_Live estimates as CSV text.

    Args:
        gsp_id: PV_Live's GSP ID.
        start: The chunk's first day.
        stop: The day the chunk ends before.

    Returns:
        The CSV text, header included.
    """
    url = (
        f"{BASE_URL}/gsp/{gsp_id}?start={start.isoformat()}T00:00:00&end={stop.isoformat()}T00:00:00"
        "&data_format=csv&extra_fields=installedcapacity_mwp,capacity_mwp,updated_gmt"
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                text = response.read().decode()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(10 * 2**attempt)
            continue
        if not text.startswith(HEADER):
            raise ValueError(f"unexpected header from {url}: {text[:200]!r}")
        return text
    raise AssertionError("unreachable")


def main() -> None:
    """Fetch every missing chunk, then check the combined table."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    starts = quarter_starts(first=FIRST_QUARTER, end=END)
    for series_id, gsp_id in GSP_IDS.items():
        for start in starts:
            stop = min(quarter_starts(first=start, end=END + dt.timedelta(days=100))[1], END)
            path = OUT_DIR / f"gsp{gsp_id}_{start.isoformat()}.csv"
            if path.exists():
                continue
            text = fetch_chunk(gsp_id=gsp_id, start=start, stop=stop)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.rename(path)
            rows = text.count("\n") - 1
            print(f"series {series_id} gsp {gsp_id} {start} rows {rows}", flush=True)
            time.sleep(PAUSE_SECONDS)
    frame = (
        pl.read_csv(sorted(OUT_DIR.glob("gsp*_*.csv")), try_parse_dates=True)
        .unique(subset=["gsp_id", "datetime_gmt"], keep="last")
        .sort("gsp_id", "datetime_gmt")
    )
    for gsp_id, group in frame.group_by("gsp_id"):
        times = group["datetime_gmt"]
        steps = times.diff().drop_nulls().unique().to_list()
        print(
            f"gsp {gsp_id[0]}: {group.height} rows, {times.min()} to {times.max()}, steps {steps}, "
            f"null generation {group['generation_mw'].null_count()}, "
            f"max generation {group['generation_mw'].max()} MW, "
            f"capacity {group['capacity_mwp'].min()} to {group['capacity_mwp'].max()} MWp"
        )
    frame.write_parquet(OUT_DIR / "pvlive_gsp.parquet")


if __name__ == "__main__":
    main()
