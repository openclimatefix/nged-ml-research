"""Experiment 778: download the 2014 to 2024 history of EDF Tempo colours and school holidays.

Run: `PYTHONUNBUFFERED=1 PYTHONPATH=src:studies/weather_downloads uv run --no-sync python
ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/e00778_fetch_calendars.py
--france-study-dir <France study folder>`. Add `--smoke` to write into
`.claude/scratch/e00778_calendars_smoke/` instead of the experiment's data folder.

Two parts, both small, both written under `inputs/calendars/`:

- `tempo`: the Tempo colour of every day of the 2015-16 to 2023-24 seasons (1 September to 31
  August), from RTE's éCO2mix Tempo calendar, one request per season. The result is written in the
  record layout of the France study's `tempo_calendar.json` (`dateJour`, `codeJour`, `periode`,
  `libCouleur`), so the two files can be concatenated. The France study read the
  `api-couleur-tempo.fr` service, which serves seasons from 2019-20 only; the script fetches that
  service's 2019-20 to 2023-24 seasons too and counts the days on which the two sources disagree.
- `school`: the Ministry of Education's school calendar (`fr-en-calendrier-scolaire`), one request
  per school year 2014-15 to 2023-24, in the France study's CSV layout. The ministry's file holds
  zones A, B, and C only from the 2017-18 school year, so the script also fetches the daily
  `vacances-scolaires` file published on data.gouv.fr and builds one table of holiday flags per
  zone and Paris date, from that daily file before 1 September 2017 and from the ministry's file
  after. The overlap from 2017-18 to 2023-24 is compared day by day.

Every request's raw response is written atomically to its own cache file before the next request,
and a rerun skips every cached file. The script ends by validating each part and writing a README
and a lineage note per part.
"""

import argparse
import io
import json
import sys
import time
import traceback
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal, TypedDict

import httpx
import polars as pl
from lineage import write_lineage_note, write_readme
from studies.experiment_store import ML_EXPERIMENTS_DATA_DIR

CalendarPartType = Literal["tempo", "school"]


class PartNotes(TypedDict):
    """The README and lineage fields of one part."""

    name: str
    page: str
    source: str
    request: str
    variables: list[str]
    columns: dict[str, str]
    docs: dict[str, str]
    gotchas: list[str]


EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00778-national-demand-france-part-1-data-benchmarks-and-gam"
)
CALENDARS_DIR: Final[Path] = EXPERIMENT_DIR / "inputs" / "calendars"
SMOKE_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2] / ".claude/scratch/e00778_calendars_smoke"
)
"""Where `--smoke` writes, so a smoke run never touches the experiment's data folder."""
SCRIPT_PATH: Final[str] = (
    "ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/"
    "e00778_fetch_calendars.py"
)

TEMPO_SEASONS: Final[tuple[str, ...]] = tuple(f"{year}-{year + 1}" for year in range(2015, 2024))
"""Tempo seasons run from 1 September to 31 August."""
TEMPO_FIRST_DAY: Final[date] = date(2015, 9, 1)
TEMPO_LAST_DAY: Final[date] = date(2024, 8, 31)
RTE_TEMPO_URL: Final[str] = "https://eco2mix.rte-france.com/curves/downloadCalendrierTempo"
API_TEMPO_URL: Final[str] = "https://www.api-couleur-tempo.fr/api/joursTempo"
API_TEMPO_SEASONS: Final[tuple[str, ...]] = tuple(
    f"{year}-{year + 1}" for year in range(2019, 2024)
)
"""The seasons that `api-couleur-tempo.fr` serves within 2015-16 to 2023-24; earlier ones are
empty."""
RTE_COLOURS: Final[dict[str, str]] = {"BLEU": "Bleu", "BLANC": "Blanc", "ROUGE": "Rouge"}
"""RTE's colour labels mapped to the France study's `libCouleur` labels."""
TEMPO_CODES: Final[dict[str, int]] = {"Bleu": 1, "Blanc": 2, "Rouge": 3}
"""The France study's `codeJour` of each colour (0 is `Inconnu`, a day not yet announced)."""
TEMPO_OVERRIDES: Final[dict[str, str]] = {"2022-05-24": "Blanc", "2024-02-20": "Blanc"}
"""Days on which RTE's season file says blue and api-couleur-tempo.fr says white, set to white.

With RTE's colours each of the two seasons has 42 white days, where every other season but 2019-20
has 43; the France study's file and a third-party February 2024 list also say white on 2024-02-20.
"""
TEMPO_RED_DAYS_MAX: Final[int] = 22
TEMPO_WHITE_DAYS_MAX: Final[int] = 43
RTE_TEMPO_PAGE: Final[str] = (
    "https://www.services-rte.com/fr/visualisez-les-donnees-publiees-par-rte/"
    "calendrier-des-offres-de-fourniture-de-type-tempo.html"
)

SCHOOL_URL: Final[str] = (
    "https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/"
    "fr-en-calendrier-scolaire/exports/csv"
)
SCHOOL_YEARS: Final[tuple[str, ...]] = tuple(f"{year}-{year + 1}" for year in range(2014, 2024))
SCHOOL_SELECT: Final[str] = (
    "description,population,start_date,end_date,location,zones,annee_scolaire"
)
"""The columns the France study's `fetch_school_calendar` selected, in its order."""
SCHOOL_ZONES: Final[tuple[str, ...]] = ("Zone A", "Zone B", "Zone C")
DAILY_HOLIDAYS_URL: Final[str] = (
    "https://raw.githubusercontent.com/AntoineAugusti/vacances-scolaires/master/data.csv"
)
MINISTRY_ZONES_FROM: Final[date] = date(2017, 10, 1)
"""The first day taken from the ministry's file. The ministry's zone rows start with the 2017-18
school year, whose first holiday is the Toussaint of October 2017; the end of the summer holiday of
2017 belongs to the 2016-17 school year, which the ministry's file lacks for zones A, B, and C. The
daily file therefore supplies every day before October 2017, a month with no other holiday before
the Toussaint."""
HOLIDAYS_FIRST: Final[date] = date(2014, 9, 1)
HOLIDAYS_LAST: Final[date] = date(2024, 8, 31)

HTTP_TIMEOUT_S: Final[float] = 120.0
HTTP_RETRIES: Final[int] = 5


def _write_bytes(*, content: bytes, path: Path) -> None:
    """Write `content` to `path` through a `.partial` file, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_bytes(content)
    partial.rename(path)


def _write_parquet(*, frame: pl.DataFrame, path: Path) -> None:
    """Write `frame` to `path` through a `.partial` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    frame.write_parquet(partial)
    partial.rename(path)


def _fetch_cached(
    *, client: httpx.Client, url: str, params: dict[str, str], path: Path, label: str
) -> bytes:
    """Return the body of one GET, from `path` if cached, else fetched and cached atomically.

    A 429, a 5xx, or a network error is retried with a growing pause; any other error status
    raises at once.

    Args:
        client: The HTTP client to send the request with.
        url: The URL to request.
        params: The query parameters.
        path: The cache file.
        label: The chunk's name, for log lines and error messages.

    Returns:
        The response body.

    Raises:
        RuntimeError: On a 4xx status, an empty body, or when every retry fails.
    """
    if path.exists():
        return path.read_bytes()
    for attempt in range(HTTP_RETRIES):
        pause = 5 * (attempt + 1)
        try:
            response = client.get(url, params=params, timeout=HTTP_TIMEOUT_S, follow_redirects=True)
        except httpx.TransportError as error:
            print(f"{label}: {type(error).__name__}, retry in {pause} s", flush=True)
        else:
            if response.status_code in (429, 500, 502, 503, 504):
                print(f"{label}: HTTP {response.status_code}, retry in {pause} s", flush=True)
            elif response.is_error:
                msg = f"{label}: HTTP {response.status_code}"
                raise RuntimeError(msg)
            elif not response.content:
                msg = f"{label}: empty response"
                raise RuntimeError(msg)
            else:
                _write_bytes(content=response.content, path=path)
                print(f"{label}: fetched", flush=True)
                return response.content
        time.sleep(pause)
    msg = f"{label}: gave up after {HTTP_RETRIES} attempts"
    raise RuntimeError(msg)


# Tempo.


def parse_rte_tempo(*, zip_bytes: bytes, season: str) -> list[dict[str, str | int]]:
    """Parse one season of RTE's éCO2mix Tempo calendar into the France study's record layout.

    The zip holds one tab-separated text file (named `.xls`, UTF-8) with a header line, one
    `YYYY-MM-DD<TAB>COLOUR` line per day, and a closing disclaimer line, which is skipped.

    Args:
        zip_bytes: The body of RTE's zip download for the season.
        season: The season, such as `2015-2016`, stored as `periode`.

    Returns:
        One record per day with `dateJour`, `codeJour`, `periode`, and `libCouleur`.

    Raises:
        ValueError: If the zip holds other than one file, a colour is unknown, or a date repeats.
    """
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            msg = f"tempo {season}: expected one file in the zip, found {names}"
            raise ValueError(msg)
        text = archive.read(names[0]).decode("utf-8")
    records: list[dict[str, str | int]] = []
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) != 2 or fields[0] == "Date":
            continue
        day, colour = fields[0].strip(), fields[1].strip()
        if colour not in RTE_COLOURS:
            msg = f"tempo {season}: unknown colour {colour!r} on {day}"
            raise ValueError(msg)
        label = RTE_COLOURS[colour]
        records.append(
            {
                "dateJour": date.fromisoformat(day).isoformat(),
                "codeJour": TEMPO_CODES[label],
                "periode": season,
                "libCouleur": label,
            }
        )
    if len({record["dateJour"] for record in records}) != len(records):
        msg = f"tempo {season}: a date repeats"
        raise ValueError(msg)
    return records


def _tempo_frame(*, records: list[dict[str, str | int]]) -> pl.DataFrame:
    """Return the records as a frame of `day` (Date), `season` (String), and `colour` (String)."""
    return pl.DataFrame(
        {
            "day": [date.fromisoformat(str(r["dateJour"])) for r in records],
            "season": [str(r["periode"]) for r in records],
            "colour": [str(r["libCouleur"]) for r in records],
        }
    )


def run_tempo(*, client: httpx.Client, out_dir: Path, france_study_dir: Path) -> dict[str, object]:
    """Fetch every Tempo season from RTE, write the combined calendar, and validate it.

    Args:
        client: The HTTP client to send the requests with.
        out_dir: The output folder to write the season cache and the combined calendar into.
        france_study_dir: The France study's folder, which holds `inputs/tempo_calendar.json`.

    Returns:
        The validation summary written into the lineage note.
    """
    tempo_dir = out_dir / "tempo"
    records: list[dict[str, str | int]] = []
    for season in TEMPO_SEASONS:
        short = f"{season[2:4]}-{season[7:9]}"
        body = _fetch_cached(
            client=client,
            url=RTE_TEMPO_URL,
            params={"season": short},
            path=tempo_dir / "_season_cache" / f"rte_{season}.zip",
            label=f"tempo rte {season}",
        )
        records.extend(parse_rte_tempo(zip_bytes=body, season=season))
    for record in records:
        override = TEMPO_OVERRIDES.get(str(record["dateJour"])[:10])
        if override is not None:
            record["libCouleur"] = override
            record["codeJour"] = TEMPO_CODES[override]
    combined_path = tempo_dir / "tempo_calendar_2015_2024.json"
    _write_bytes(content=json.dumps(records).encode(), path=combined_path)
    rte = _tempo_frame(records=records)

    api_records: list[dict[str, str | int]] = []
    for season in API_TEMPO_SEASONS:
        body = _fetch_cached(
            client=client,
            url=API_TEMPO_URL,
            params={"periode": season},
            path=tempo_dir / "_season_cache" / f"api_{season}.json",
            label=f"tempo api {season}",
        )
        api_records.extend(json.loads(body))
    api = _tempo_frame(records=api_records)
    study_path = france_study_dir / "inputs" / "tempo_calendar.json"
    study = _tempo_frame(records=json.loads(study_path.read_text()))
    summary = validate_tempo(rte=rte, api=api, study=study)
    summary["overridden_days"] = dict(TEMPO_OVERRIDES)
    return summary


def validate_tempo(
    *, rte: pl.DataFrame, api: pl.DataFrame, study: pl.DataFrame
) -> dict[str, object]:
    """Count days per colour and season, gaps, and disagreements with the two other sources.

    Args:
        rte: The combined RTE calendar, columns `day`, `season`, `colour`.
        api: `api-couleur-tempo.fr`'s seasons 2019-20 to 2023-24, same columns.
        study: The France study's `tempo_calendar.json`, same columns.

    Returns:
        The validation summary.
    """
    per_season = (
        rte.group_by("season")
        .agg(
            days=pl.len(),
            first=pl.col("day").min(),
            last=pl.col("day").max(),
            blue=(pl.col("colour") == "Bleu").sum(),
            white=(pl.col("colour") == "Blanc").sum(),
            red=(pl.col("colour") == "Rouge").sum(),
            red_on_weekend=((pl.col("colour") == "Rouge") & (pl.col("day").dt.weekday() > 5)).sum(),
        )
        .sort("season")
    )
    expected = pl.date_range(TEMPO_FIRST_DAY, TEMPO_LAST_DAY, interval="1d", eager=True)
    missing_days = expected.to_frame("day").join(rte, on="day", how="anti")

    def _disagreements(*, other: pl.DataFrame) -> dict[str, object]:
        known = other.filter(pl.col("colour").is_in(list(TEMPO_CODES)))
        joined = rte.join(known, on="day", how="inner", suffix="_other")
        differ = joined.filter(pl.col("colour") != pl.col("colour_other"))
        return {
            "days_compared": joined.height,
            "days_differing": differ.height,
            "differing_days": [str(d) for d in differ["day"].to_list()],
        }

    return {
        "days": rte.height,
        "first_day": str(rte["day"].min()),
        "last_day": str(rte["day"].max()),
        "duplicate_days": rte.height - rte["day"].n_unique(),
        "missing_days": [str(d) for d in missing_days["day"].to_list()],
        "per_season": per_season.to_dicts(),
        "seasons_over_red_limit": per_season.filter(pl.col("red") > TEMPO_RED_DAYS_MAX).height,
        "seasons_over_white_limit": per_season.filter(
            pl.col("white") > TEMPO_WHITE_DAYS_MAX
        ).height,
        "against_api_couleur_tempo": _disagreements(other=api),
        "against_france_study": _disagreements(other=study),
    }


# School holidays.


def run_school(*, client: httpx.Client, out_dir: Path) -> dict[str, object]:
    """Fetch the ministry's calendar per school year and the daily file, then build and validate.

    Args:
        client: The HTTP client to send the requests with.
        out_dir: The output folder to write the year cache and the school-holiday files into.

    Returns:
        The validation summary written into the lineage note.
    """
    school_dir = out_dir / "school_holidays"
    frames = []
    for year in SCHOOL_YEARS:
        body = _fetch_cached(
            client=client,
            url=SCHOOL_URL,
            params={
                "lang": "fr",
                "use_labels": "false",
                "delimiter": ";",
                "select": SCHOOL_SELECT,
                "where": f"annee_scolaire='{year}'",
            },
            path=school_dir / "_year_cache" / f"ministry_{year}.csv",
            label=f"school ministry {year}",
        )
        frames.append(
            pl.read_csv(io.BytesIO(body), separator=";", encoding="utf8-lossy", infer_schema=False)
        )
    ministry = pl.concat(frames, how="vertical")
    buffer = io.BytesIO()
    ministry.write_csv(buffer, separator=";")
    _write_bytes(
        content=buffer.getvalue(), path=school_dir / "fr_en_calendrier_scolaire_2014_2024.csv"
    )
    daily_body = _fetch_cached(
        client=client,
        url=DAILY_HOLIDAYS_URL,
        params={},
        path=school_dir / "_year_cache" / "vacances_scolaires_daily.csv",
        label="school daily file",
    )
    daily_file = pl.read_csv(io.BytesIO(daily_body), infer_schema=False)
    days = pl.date_range(HOLIDAYS_FIRST, HOLIDAYS_LAST, interval="1d", eager=True).to_list()
    from_ministry = ministry_daily_flags(ministry=ministry, days=days)
    from_daily_file = daily_file_flags(daily_file=daily_file, days=days)
    combined = pl.concat(
        [
            from_daily_file.filter(pl.col("paris_date") < MINISTRY_ZONES_FROM).with_columns(
                source=pl.lit("vacances-scolaires")
            ),
            from_ministry.filter(pl.col("paris_date") >= MINISTRY_ZONES_FROM).with_columns(
                source=pl.lit("fr-en-calendrier-scolaire")
            ),
        ]
    ).sort("paris_date")
    _write_parquet(frame=combined, path=school_dir / "school_holidays_daily_2014_2024.parquet")
    return validate_school(
        ministry=ministry,
        combined=combined,
        from_ministry=from_ministry,
        from_daily_file=from_daily_file,
    )


def ministry_daily_flags(*, ministry: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Flag, per Paris date and zone, whether any of the ministry's holiday spans covers the date.

    The rule is the France study's `school_holiday_share`: rows of zones A, B, and C whose
    description contains `Vacances` or `Pont`, with the UTC timestamps converted to Paris dates,
    and a zone on holiday from the date `start_date` up to, but not including, the date
    `end_date` (the day lessons resume).

    Args:
        ministry: The ministry's school calendar, every column as text.
        days: The Paris dates to flag.

    Returns:
        Columns `paris_date` (Date), `zone_a`, `zone_b`, `zone_c` (Boolean), one row per date.
    """
    spans = (
        ministry.filter(
            pl.col("zones").is_in(SCHOOL_ZONES)
            & pl.col("description").str.contains("Vacances|Pont")
        )
        .select(
            "zones",
            start=pl.col("start_date")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
            .dt.convert_time_zone("Europe/Paris")
            .dt.date(),
            end=pl.col("end_date")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
            .dt.convert_time_zone("Europe/Paris")
            .dt.date(),
        )
        .unique()
    )
    flags: dict[str, list[bool]] = {}
    for zone in SCHOOL_ZONES:
        zone_spans = spans.filter(pl.col("zones") == zone).select("start", "end").rows()
        flags[f"zone_{zone[-1].lower()}"] = [
            any(start <= day < end for start, end in zone_spans) for day in days
        ]
    return pl.DataFrame({"paris_date": days, **flags})


def daily_file_flags(*, daily_file: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Return the daily file's zone flags on `days`.

    Args:
        daily_file: The `vacances-scolaires` daily file, every column as text.
        days: The Paris dates to keep.

    Returns:
        Columns `paris_date` (Date), `zone_a`, `zone_b`, `zone_c` (Boolean), one row per date in
        `days` that the daily file covers.
    """
    return (
        daily_file.select(
            paris_date=pl.col("date").str.to_date("%Y-%m-%d"),
            zone_a=pl.col("vacances_zone_a") == "True",
            zone_b=pl.col("vacances_zone_b") == "True",
            zone_c=pl.col("vacances_zone_c") == "True",
        )
        .filter(pl.col("paris_date").is_in(days))
        .sort("paris_date")
    )


def validate_school(
    *,
    ministry: pl.DataFrame,
    combined: pl.DataFrame,
    from_ministry: pl.DataFrame,
    from_daily_file: pl.DataFrame,
) -> dict[str, object]:
    """Count rows per year and zone, gaps, and the days on which the two sources disagree.

    Args:
        ministry: The ministry's school calendar, every column as text.
        combined: The combined daily flags, one row per Paris date.
        from_ministry: The daily flags built from the ministry's calendar.
        from_daily_file: The daily flags taken from the daily file.

    Returns:
        The validation summary.
    """
    zone_columns = ["zone_a", "zone_b", "zone_c"]
    overlap = from_ministry.filter(pl.col("paris_date") >= MINISTRY_ZONES_FROM).join(
        from_daily_file, on="paris_date", how="inner", suffix="_daily"
    )
    disagreements = {
        zone: overlap.filter(pl.col(zone) != pl.col(f"{zone}_daily"))["paris_date"]
        .cast(pl.String)
        .to_list()
        for zone in zone_columns
    }
    expected = pl.date_range(HOLIDAYS_FIRST, HOLIDAYS_LAST, interval="1d", eager=True)
    return {
        "ministry_rows_per_year_and_zone": ministry.filter(pl.col("zones").is_in(SCHOOL_ZONES))
        .group_by("annee_scolaire", "zones")
        .len()
        .sort("annee_scolaire", "zones")
        .to_dicts(),
        "ministry_rows_per_year": ministry.group_by("annee_scolaire")
        .len()
        .sort("annee_scolaire")
        .to_dicts(),
        "days": combined.height,
        "expected_days": expected.len(),
        "duplicate_days": combined.height - combined["paris_date"].n_unique(),
        "null_counts": {c: combined[c].null_count() for c in combined.columns},
        "holiday_days_per_school_year": combined.group_by(
            school_year=pl.when(pl.col("paris_date").dt.month() >= 9)
            .then(pl.col("paris_date").dt.year())
            .otherwise(pl.col("paris_date").dt.year() - 1)
        )
        .agg(pl.col(zone_columns).sum())
        .sort("school_year")
        .to_dicts(),
        "overlap_days_compared": overlap.height,
        "overlap_days_differing_per_zone": {z: len(d) for z, d in disagreements.items()},
        "overlap_differing_days": disagreements,
    }


# README and lineage.

PART_NOTES: Final[dict[CalendarPartType, PartNotes]] = {
    "tempo": {
        "name": "EDF Tempo day colours, seasons 2015-16 to 2023-24 (RTE éCO2mix)",
        "page": "https://www.rte-france.com/eco2mix",
        "source": RTE_TEMPO_URL,
        "request": "downloadCalendrierTempo?season=YY-YY, one request per season 2015-16 to "
        "2023-24; api-couleur-tempo.fr joursTempo?periode=YYYY-YYYY for 2019-20 to 2023-24 as a "
        "cross-check",
        "variables": ["libCouleur"],
        "columns": {
            "dateJour": "The Tempo day, a French calendar date (ISO string). A Tempo day runs "
            "from 06:00 French local time on that date to 06:00 the next day.",
            "codeJour": "1 blue, 2 white, 3 red, as in the France study's file (0 there means "
            "not yet announced, which never occurs here).",
            "periode": "The season, `YYYY-YYYY`, 1 September to 31 August.",
            "libCouleur": "`Bleu`, `Blanc`, or `Rouge`.",
        },
        "docs": {
            "RTE: Tempo calendar and publication rule": RTE_TEMPO_PAGE,
            "CRE deliberation of 30 October 2014 on Tempo (cited in RTE's file)": "https://www.cre.fr/",
            "api-couleur-tempo.fr (the France study's source)": "https://www.api-couleur-tempo.fr/",
        },
        "gotchas": [
            (
                "The file is `tempo/tempo_calendar_2015_2024.json`, one JSON list of records in "
                "the France study's layout; it ends on 2024-08-31, and the France study's file "
                "starts on 2023-09-01, so drop the overlap (season 2023-24) from one of them "
                "before concatenating."
            ),
            (
                "Publication time: RTE's Tempo page states that the only binding colour of a day "
                "is the one 'publiée en J-1 à 10h30' (published on the day before at 10:30 French "
                f"local time) on {RTE_TEMPO_PAGE}; RTE may give a non-binding pre-signal between "
                "08:00 and 10:30. 10:30 French time is 09:30 UTC in winter and 08:30 UTC in "
                "summer, after both the 08:00 and the 09:00 UTC origins in winter, so the target "
                "day's colour is not known at either origin. The page states the rule in force "
                "now; RTE's season files cite the CRE deliberation of 30 October 2014 as the "
                "framework, and we found no record of a different time in 2015 to 2023."
            ),
            (
                "On two days RTE's file says blue where api-couleur-tempo.fr says white: "
                "2022-05-24 and 2024-02-20 (the France study's file also says white on "
                "2024-02-20). With RTE's colours, seasons 2021-22 and 2023-24 have 42 white days; "
                "with api-couleur-tempo.fr's, 43, the season's usual number. The file sets both "
                "days to white (`TEMPO_OVERRIDES` in the script); the lineage note lists the days."
            ),
            (
                "Season 2019-20 has 18 red and 47 white days in both RTE's file and "
                "api-couleur-tempo.fr, where every other season has 22 red days and at most 43 "
                "white ones."
            ),
            (
                "RTE's season files close with a disclaimer that the binding colour is the one on "
                "RTE's client site; the parser skips that line."
            ),
            (
                "Days per colour and season, and the days on which RTE's file disagrees with "
                "api-couleur-tempo.fr or with the France study's file, are in the lineage note's "
                "`validation` field."
            ),
            (
                "Licence: RTE publishes éCO2mix data under its éCO2mix terms of use "
                "(https://www.rte-france.com/eco2mix); RTE's files state the data are "
                "informational."
            ),
        ],
    },
    "school": {
        "name": "French school holidays, zones A, B, and C, school years 2014-15 to 2023-24",
        "page": "https://www.data.gouv.fr/datasets/le-calendrier-scolaire",
        "source": SCHOOL_URL,
        "request": "fr-en-calendrier-scolaire CSV export, one request per school year 2014-15 "
        "to 2023-24, with the France study's column selection; plus the daily "
        "vacances-scolaires data.csv",
        "variables": ["zone_a", "zone_b", "zone_c"],
        "columns": {
            "fr_en_calendrier_scolaire_2014_2024.csv": "The ministry's rows for 2014-15 to "
            "2023-24, `;`-separated, in the France study's layout: `description`, `population`, "
            "`start_date` and `end_date` (UTC timestamps of Paris midnight), `location`, "
            "`zones`, `annee_scolaire`.",
            "school_holidays_daily_2014_2024.parquet: paris_date": "French calendar date "
            "(Date), every day from 2014-09-01 to 2024-08-31.",
            "school_holidays_daily_2014_2024.parquet: zone_a, zone_b, zone_c": "True where "
            "the zone is on school holiday that day (Boolean).",
            "school_holidays_daily_2014_2024.parquet: source": "`vacances-scolaires` before "
            "2017-10-01, `fr-en-calendrier-scolaire` from then on.",
        },
        "docs": {
            "Ministry of Education school calendar (Licence Ouverte 2.0)": "https://www.data.gouv"
            ".fr/datasets/le-calendrier-scolaire",
            "vacances-scolaires par zones (Licence Ouverte 1.0)": "https://www.data.gouv.fr/"
            "datasets/vacances-scolaires-par-zones",
            "vacances-scolaires repository": "https://github.com/AntoineAugusti/vacances-scolaires",
        },
        "gotchas": [
            (
                "The ministry's file holds zones A, B, and C only from the 2017-18 school year; "
                "its rows for 2014-15 to 2016-17 cover Corsica alone. The daily table therefore "
                "takes the days before 2017-10-01 from the vacances-scolaires file. Rows per "
                "year and zone are in the lineage note."
            ),
            (
                "In the ministry's file a zone's holiday runs from the date of `start_date` (the "
                "Saturday classes stop) up to, but not including, the date of `end_date` (the day "
                "lessons resume), after converting both UTC timestamps to Paris time. Summer "
                "rows differ by location and by `population` (pupils or teachers); a day counts "
                "as holiday where any row of the zone covers it, as in the France study."
            ),
            (
                "The academies in each zone changed in January 2016, so a zone's flag before and "
                "after that date describes different areas."
            ),
            (
                "From October 2017 to August 2024 the two sources disagree on a few dozen days, "
                "listed per zone in the lineage note's `validation` field. The disagreements "
                "found on the first run were errors of the vacances-scolaires file: it keeps the "
                "zone-by-zone spring holiday of 2021 that the COVID-19 rules replaced with one "
                "holiday for all zones from 10 to 26 April 2021 (the ministry's file has the "
                "replacement), it misses the Ascension bridge in several years and puts one on "
                "Monday 17 May 2021, and it ends the 2021 summer holiday a day early. The "
                "vacances-scolaires days before October 2017 may carry errors of the same kind."
            ),
            (
                "Licences: the ministry's calendar is under Licence Ouverte 2.0 and the "
                "vacances-scolaires file under Licence Ouverte 1.0, both as stated on "
                "data.gouv.fr."
            ),
        ],
    },
}


def write_part_notes(*, out_dir: Path, part: CalendarPartType, summary: dict[str, object]) -> None:
    """Write the README and the lineage note of one part, from the part's validation summary."""
    product_dir = out_dir / ("tempo" if part == "tempo" else "school_holidays")
    notes = PART_NOTES[part]
    write_lineage_note(
        product_dir=product_dir,
        source_address=notes["source"],
        request_description=notes["request"],
        variables=notes["variables"],
        extra={"validation": summary, "combined_at_utc": datetime.now(tz=UTC).isoformat()},
        filename=f"lineage_{part}.json",
    )
    write_readme(
        product_dir=product_dir,
        product_name=notes["name"],
        source_web_page=notes["page"],
        script_path=SCRIPT_PATH,
        columns=notes["columns"],
        missing_value_convention="No missing values are expected: every day has a colour or a "
        "flag. Missing days and null counts are in the lineage note's `validation` field.",
        gotchas=notes["gotchas"],
        external_docs=notes["docs"],
        lineage_filenames=[f"lineage_{part}.json"],
        filename=f"README_{part}.md",
    )


def main() -> None:
    """Run both parts, and exit non-zero if either failed."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--france-study-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out_dir = SMOKE_DIR if args.smoke else CALENDARS_DIR
    failed: list[str] = []
    with httpx.Client(headers={"User-Agent": "ocf-research-download"}) as client:
        parts: tuple[CalendarPartType, ...] = ("tempo", "school")
        for part in parts:
            try:
                if part == "tempo":
                    summary = run_tempo(
                        client=client, out_dir=out_dir, france_study_dir=args.france_study_dir
                    )
                else:
                    summary = run_school(client=client, out_dir=out_dir)
            except RuntimeError, ValueError, OSError, pl.exceptions.PolarsError:
                print(f"{part}: FAILED", flush=True)
                traceback.print_exc()
                failed.append(part)
                continue
            print(json.dumps({part: summary}, default=str, indent=1), flush=True)
            write_part_notes(out_dir=out_dir, part=part, summary=summary)
    if failed:
        print(f"Failed parts: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
