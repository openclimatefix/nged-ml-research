"""Experiment 793: download the British inputs other than weather, resumably.

Each source is one sub-command, and each writes its product folder under the experiment's
`inputs/` folder with a `README.md` and a `lineage.json`:

- `elexon`: Elexon's initial demand outturn (INDO, from March 2016) and every issue of NESO's
  National Demand Forecast (NDF, from December 2022), one cached chunk per day, through the shared
  `studies/market_downloads/fetch_system_series.py` readers.
- `agv`: every settlement run of Elexon's Aggregated GSP Group Take, one cached zip per
  publication year from 2020. The current year's zip is fetched again on every run, because Elexon
  appends to it.
- `neso`: NESO's historic demand data (2016 onwards) and its embedded solar and wind forecast
  archive (2019 onwards), one cached file per year, the current year fetched again.
- `geography`: NESO's GeoJSON of the 14 distribution licence areas, England and Wales's Census
  2021 output areas (population from Nomis, population-weighted centroids from the Office for
  National Statistics), and Scotland's Census 2022 output areas (centroids computed from National
  Records of Scotland's polygons), one cached page per request.
- `calendar`: GOV.UK's bank-holiday file.
- `measure`: fetch one chunk of each source into a scratch folder and print its size, for the
  download plan.

Run with `studies/market_downloads` on `PYTHONPATH`, inside the memory-capped scope:

```bash
PYTHONPATH=studies/market_downloads:ml-experiments/<this folder> \
  .venv/bin/python ml-experiments/<this folder>/e00793_fetch.py measure
```
"""

import argparse
import io
import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00793_settings import EXPERIMENT_DIR, GB_PATHS, INPUTS_DIR
from fetch_agv import CSV_COLUMNS, read_year_zip
from fetch_system_series import SERIES, add_period_time, run_series
from market_common import (
    ELEXON_LICENCE,
    fetch_missing_chunks,
    get_json,
    get_response,
    read_chunks,
    write_lineage,
    write_parquet_atomic,
    write_readme,
)
from shapely.geometry import shape

SCRIPT_PATH: Final[str] = (
    "ml-experiments/00793-national-demand-gb-part-1-data-benchmarks-and-gam/e00793_fetch.py"
)
PURPOSE: Final[str] = (
    "Downloaded for experiment 793, GB part 1 of the national demand series: national demand "
    "outturn, NESO's forecasts, regional settlement data, and the geography that weights the "
    "weather by population."
)
INDO_START: Final[date] = date(2016, 3, 1)
NDF_START: Final[date] = date(2022, 12, 1)
AGV_FIRST_YEAR: Final[int] = 2020
AGV_ZIP_URL: Final[str] = "https://www.elexon.co.uk/open-data/AGV_{year}.zip"
AGV_FIRST_SETTLEMENT_DATE: Final[date] = date(2019, 1, 1)
NESO_API: Final[str] = "https://api.neso.energy/api/3/action"
NESO_LICENCE: Final[str] = (
    "NESO Open Data Licence v1.0 (https://www.neso.energy/data-portal/neso-open-licence); "
    "attribution: 'Supported by National Energy System Operator Open Data'."
)
HISTORIC_DEMAND_PACKAGE: Final[str] = "historic-demand-data"
HISTORIC_DEMAND_FIRST_YEAR: Final[int] = 2016
EMBEDDED_PACKAGE: Final[str] = "embedded-wind-and-solar-forecasts"
EMBEDDED_FIRST_YEAR: Final[int] = 2019
LICENCE_AREAS_RESOURCE: Final[str] = "1c6a7dc0-1b6c-443a-bc67-5f7125649434"
NOMIS_URL: Final[str] = "https://www.nomisweb.co.uk/api/v01/dataset/NM_2021_1.data.csv"
NOMIS_PAGE: Final[int] = 25_000
OA_CENTROID_URL: Final[str] = (
    "https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services/"
    "2021_OA_Population_Weighted_Centroid/FeatureServer/0/query"
)
OA_CENTROID_PAGE: Final[int] = 1000
EXPECTED_OA_ENGLAND_WALES: Final[int] = 188_880
SCOTLAND_OA_URL: Final[str] = (
    "https://services1.arcgis.com/etUJqgud3DEym3ls/arcgis/rest/services/OutputAreas2022_MHW/"
    "FeatureServer/1/query"
)
SCOTLAND_OA_PAGE: Final[int] = 2000
EXPECTED_OA_SCOTLAND: Final[int] = 46_363
SCOTLAND_POPULATION_2022: Final[int] = 5_436_600
"""Scotland's population on Census Day 2022, from National Records of Scotland's first results."""
OGL: Final[str] = "Open Government Licence v3.0; contains public sector information."
BANK_HOLIDAYS_URL: Final[str] = "https://www.gov.uk/bank-holidays.json"
SCRATCH_DIR: Final[Path] = Path(__file__).resolve().parents[2] / ".claude" / "scratch" / "e00793"


def _readme(
    *,
    product_dir: Path,
    frame: pl.DataFrame,
    title: str,
    source_page: str,
    licence: str,
    timestamp_convention: str,
    descriptions: dict[str, str],
    gotchas: list[str],
    cache_hint: str,
) -> None:
    """Write a product's README, with each column's dtype and null count read off the frame.

    Args:
        product_dir: The product folder.
        frame: The written frame.
        title: The product's name.
        source_page: The source's web page.
        licence: The licence.
        timestamp_convention: What each time column means.
        descriptions: A description of each column (columns without one say so).
        gotchas: Known traps.
        cache_hint: Where the cached chunks are.
    """
    nulls = frame.null_count().row(0, named=True)
    columns = {
        name: (
            f"{descriptions.get(name, 'As published, unchanged.')} Type `{dtype}`, "
            f"{nulls[name]} nulls."
        )
        for name, dtype in frame.schema.items()
    }
    write_readme(
        product_dir=product_dir,
        title=title,
        source_page=source_page,
        script_path=SCRIPT_PATH,
        attribution=None,
        cache_hint=cache_hint,
        licence=licence,
        timestamp_convention=timestamp_convention,
        columns=columns,
        row_summary=f"{frame.height} rows.",
        gotchas=gotchas,
        purpose=PURPOSE,
    )


# ---------------------------------------------------------------------------------------------
# Elexon
# ---------------------------------------------------------------------------------------------


def fetch_elexon(*, root: Path, end: date, threads: int) -> None:
    """Download INDO and every NDF issue through the shared Elexon readers.

    Args:
        root: The inputs folder.
        end: The last day, included.
        threads: Chunks in flight at once.
    """
    run_series(
        spec=SERIES["elexon_demand_outturn"], root=root, start=INDO_START, end=end, threads=threads
    )
    run_series(spec=SERIES["elexon_ndf"], root=root, start=NDF_START, end=end, threads=threads)


# ---------------------------------------------------------------------------------------------
# AGV
# ---------------------------------------------------------------------------------------------


def _agv_year(key: str) -> pl.DataFrame:
    """Download one publication year's AGV zip and return every run's rows as strings."""
    response = get_response(url=AGV_ZIP_URL.format(year=key))
    return read_year_zip(content=response.content)


def type_agv(*, raw: pl.DataFrame) -> pl.DataFrame:
    """Give every AGV column its type and add the UTC start of each settlement period.

    Args:
        raw: Rows with the columns of `fetch_agv.CSV_COLUMNS`, as strings.

    Returns:
        The typed rows, every settlement run kept, duplicates across zips removed.
    """
    frame = raw.with_columns(
        settlement_date=pl.col("settlement_date").str.to_date(format="%Y%m%d"),
        flow_run_date=pl.col("flow_run_date").str.to_date(format="%Y%m%d"),
        settlement_period=pl.col("settlement_period").cast(pl.Int16),
        cdca_run_number=pl.col("cdca_run_number").cast(pl.Int16),
        take_mwh=pl.col("take_mwh").cast(pl.Float64),
    ).filter(pl.col("settlement_date") >= AGV_FIRST_SETTLEMENT_DATE)
    frame = frame.unique(maintain_order=True)
    return add_period_time(frame=frame).with_columns(
        time=pl.col("time").dt.replace_time_zone(None).cast(pl.Datetime("us"))
    )


def fetch_agv(*, today: date) -> None:
    """Download every AGV settlement run, one cached zip per publication year.

    Args:
        today: Today's date; the current year's cached zip is deleted and fetched again.
    """
    product_dir = GB_PATHS.agv.parent
    cache_dir = product_dir / "_year_cache"
    keys = [str(year) for year in range(AGV_FIRST_YEAR, today.year + 1)]
    current = cache_dir / f"{today.year}.parquet"
    current.unlink(missing_ok=True)
    outcome = fetch_missing_chunks(
        cache_dir=cache_dir, keys=keys, fetch=_agv_year, label="agv", threads=2
    )
    raw = read_chunks(
        cache_dir=cache_dir, keys=keys, schema=dict.fromkeys(CSV_COLUMNS.values(), pl.String)
    )
    frame = type_agv(raw=raw).sort("time", "gsp_group", "settlement_run", "import_export")
    write_parquet_atomic(frame=frame, path=GB_PATHS.agv)
    runs = frame.group_by("settlement_run").len().sort("settlement_run").rows()
    write_lineage(
        product_dir=product_dir,
        note={
            "source_address": AGV_ZIP_URL,
            "request": f"publication years {keys[0]} to {keys[-1]}",
            "script": SCRIPT_PATH,
            "rows": frame.height,
            "rows_per_run": dict(runs),
            "chunks_not_published": outcome["not_published"],
        },
    )
    _readme(
        product_dir=product_dir,
        frame=frame,
        title="Elexon Aggregated GSP Group Take (AGV), every settlement run",
        source_page="https://elexon.co.uk/data/open-settlement-data",
        licence=ELEXON_LICENCE,
        timestamp_convention=(
            "`time` is the naive UTC start of the settlement period; `settlement_date` is the "
            "local settlement day; `flow_run_date` is the day the run was produced."
        ),
        descriptions={
            "time": "Naive UTC start of the settlement period.",
            "take_mwh": "The group's take in MWh over the half-hour, never negative.",
            "import_export": "`I` for import into the group, `E` for export out of it.",
            "settlement_run": "II, SF, R1, R2, R3, RF, or DF, earliest first.",
        },
        gotchas=[
            (
                "Each run is in the zip of the year it was published, so a settlement date can "
                "appear in two zips under different runs."
            ),
            "The take is never negative; `e00793_sources.signed_agv` nets import minus export.",
        ],
        cache_hint="_year_cache/",
    )
    print(f"agv: wrote {frame.height} rows; rows per run {dict(runs)}")


# ---------------------------------------------------------------------------------------------
# NESO
# ---------------------------------------------------------------------------------------------


def neso_resources(*, package: str, prefix: str) -> dict[int, str]:
    """Return the download URL of each yearly CSV of a NESO package, by year.

    Args:
        package: The CKAN package id.
        prefix: The resource name before the year, such as "Historic Demand Data " (with the space).

    Returns:
        Year mapped to URL.
    """
    result = get_json(url=f"{NESO_API}/package_show", params=[("id", package)])["result"]
    urls: dict[int, str] = {}
    for resource in result["resources"]:
        name = resource["name"].strip()
        if name.startswith(prefix) and name[len(prefix) :].strip().isdigit():
            urls[int(name[len(prefix) :])] = resource["url"]
    return urls


def _csv_as_strings(*, url: str, year: int) -> pl.DataFrame:
    """Download one CSV and return it as strings with a `source_year` column."""
    content = get_response(url=url).content
    frame = pl.read_csv(io.BytesIO(content), infer_schema=False)
    return frame.rename({name: name.strip() for name in frame.columns}).with_columns(
        source_year=pl.lit(year)
    )


def _fetch_yearly(
    *, product_dir: Path, path: Path, urls: dict[int, str], first: int, today: date, label: str
) -> pl.DataFrame:
    """Fetch a package's yearly CSVs into a year cache and combine them.

    Args:
        product_dir: The product folder.
        path: The combined parquet.
        urls: Year mapped to URL.
        first: The first year.
        today: Today's date; the current year is fetched again.
        label: The source's name in messages.

    Returns:
        The combined rows, as strings.

    Raises:
        RuntimeError: If a year has no resource.
    """
    years = list(range(first, today.year + 1))
    missing = [year for year in years if year not in urls]
    if missing:
        msg = f"{label}: no resource for years {missing}"
        raise RuntimeError(msg)
    cache_dir = product_dir / "_year_cache"
    (cache_dir / f"{today.year}.parquet").unlink(missing_ok=True)

    def one(key: str) -> pl.DataFrame:
        return _csv_as_strings(url=urls[int(key)], year=int(key))

    fetch_missing_chunks(
        cache_dir=cache_dir, keys=[str(year) for year in years], fetch=one, label=label, threads=2
    )
    frame = pl.concat(
        [pl.read_parquet(cache_dir / f"{year}.parquet") for year in years], how="diagonal"
    )
    write_parquet_atomic(frame=frame, path=path)
    write_lineage(
        product_dir=product_dir,
        note={
            "source_address": f"{NESO_API}/package_show",
            "request": {str(year): urls[year] for year in years},
            "script": SCRIPT_PATH,
            "rows": frame.height,
        },
    )
    return frame


def fetch_neso(*, today: date) -> None:
    """Download NESO's historic demand data and its embedded forecast archive.

    Args:
        today: Today's date.
    """
    historic = _fetch_yearly(
        product_dir=GB_PATHS.historic_demand.parent,
        path=GB_PATHS.historic_demand,
        urls=neso_resources(package=HISTORIC_DEMAND_PACKAGE, prefix="Historic Demand Data "),
        first=HISTORIC_DEMAND_FIRST_YEAR,
        today=today,
        label="neso historic demand",
    )
    _readme(
        product_dir=GB_PATHS.historic_demand.parent,
        frame=historic,
        title="NESO historic demand data",
        source_page="https://www.neso.energy/data-portal/historic-demand-data",
        licence=NESO_LICENCE,
        timestamp_convention=(
            "`SETTLEMENT_DATE` is the local settlement day, written in a different date format "
            "in some years; `SETTLEMENT_PERIOD` counts half-hours from local midnight."
        ),
        descriptions={
            "ND": "National demand, MW, settlement metering.",
            "EMBEDDED_SOLAR_CAPACITY": "NESO's embedded solar capacity, MW, as stated today.",
            "source_year": "The year of the file the row came from.",
        },
        gotchas=[
            "Every column is a string; `e00793_sources.read_historic_demand` types them.",
            (
                "The capacity columns are restated for past years, so reading them for a past day "
                "is a look-ahead; experiment 793 reads them only before the archive's first issue."
            ),
        ],
        cache_hint="_year_cache/",
    )
    embedded = _fetch_yearly(
        product_dir=GB_PATHS.embedded.parent,
        path=GB_PATHS.embedded,
        urls=neso_resources(
            package=EMBEDDED_PACKAGE, prefix="Embedded Solar and Wind Forecast Archive "
        ),
        first=EMBEDDED_FIRST_YEAR,
        today=today,
        label="neso embedded archive",
    )
    _readme(
        product_dir=GB_PATHS.embedded.parent,
        frame=embedded,
        title="NESO embedded solar and wind forecast archive",
        source_page="https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts",
        licence=NESO_LICENCE,
        timestamp_convention=(
            "`Forecast_Datetime` is the issue time in UTC; `SETTLEMENT_DATE` and "
            "`SETTLEMENT_PERIOD` name the local half-hour forecast."
        ),
        descriptions={
            "Forecast_Datetime": "The issue time, UTC.",
            "EMBEDDED_SOLAR_CAPACITY": "Embedded solar capacity the issue assumes, MW.",
        },
        gotchas=["Every column is a string; `e00793_sources.read_embedded_capacity` types them."],
        cache_hint="_year_cache/",
    )
    print(f"neso: {historic.height} historic demand rows, {embedded.height} embedded rows")


# ---------------------------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------------------------


def fetch_licence_areas() -> None:
    """Download NESO's GeoJSON of the 14 distribution licence areas."""
    resource = get_json(url=f"{NESO_API}/resource_show", params=[("id", LICENCE_AREAS_RESOURCE)])
    url = resource["result"]["url"]
    content = get_response(url=url).content
    collection = json.loads(content)
    if len(collection["features"]) != 14:
        msg = f"the licence-area file has {len(collection['features'])} features, not 14"
        raise RuntimeError(msg)
    path = GB_PATHS.licence_areas
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_suffix(".geojson.partial")
    partial_path.write_bytes(content)
    partial_path.rename(path)
    write_lineage(
        product_dir=path.parent,
        note={"source_address": url, "script": SCRIPT_PATH, "licence": NESO_LICENCE},
    )


def _nomis_page(key: str) -> pl.DataFrame:
    """Download one page of Census 2021 usual residents per output area from Nomis."""
    params = {
        "date": "latest",
        "geography": "TYPE150",
        "measures": "20100",
        "c2021_restype_3": "0",
        "select": "geography_code,obs_value",
        "recordoffset": key,
        "recordlimit": str(NOMIS_PAGE),
    }
    content = get_response(url=NOMIS_URL, params=list(params.items())).content
    frame = pl.read_csv(io.BytesIO(content), infer_schema=False)
    return frame.select(
        code=pl.col("GEOGRAPHY_CODE"), population=pl.col("OBS_VALUE").cast(pl.Float64)
    )


def _arcgis_page(key: str, *, url: str, page: int, centroid: bool) -> pl.DataFrame:
    """Download one page of an ArcGIS feature layer and return each feature's code and point.

    Args:
        key: The page's record offset.
        url: The layer's query URL.
        page: Records per page.
        centroid: Whether the features are polygons whose centroid is computed here.

    Returns:
        Columns `code`, `easting`, and `northing` (EPSG:27700).

    Raises:
        RuntimeError: If the service answers with an error.
    """
    params = {
        "where": "1=1",
        "outFields": "CODE",
        "returnGeometry": "true",
        "outSR": "27700",
        "orderByFields": "CODE",
        "resultOffset": key,
        "resultRecordCount": str(page),
        "f": "geojson",
    }
    body = get_json(url=url, params=list(params.items()))
    if "error" in body:
        msg = f"{url} returned an error: {body['error']}"
        raise RuntimeError(msg)
    rows = []
    for feature in body["features"]:
        geometry = shape(feature["geometry"])
        point = geometry.centroid if centroid else geometry
        rows.append((feature["properties"]["CODE"], float(point.x), float(point.y)))
    return pl.DataFrame(
        rows,
        schema={"code": pl.String, "easting": pl.Float64, "northing": pl.Float64},
        orient="row",
    )


def _paged(
    *, cache_dir: Path, total: int, page: int, fetch: Callable[[str], pl.DataFrame], label: str
) -> pl.DataFrame:
    """Fetch every page of a paged source into a cache and combine the pages.

    Args:
        cache_dir: The page cache.
        total: The expected record count.
        page: Records per page.
        fetch: Returns the page at a record offset.
        label: The source's name in messages.

    Returns:
        Every page's rows.
    """
    keys = [str(offset) for offset in range(0, total, page)]
    fetch_missing_chunks(cache_dir=cache_dir, keys=keys, fetch=fetch, label=label, threads=2)
    return pl.concat([pl.read_parquet(cache_dir / f"{key}.parquet") for key in keys])


def fetch_output_areas(*, england_wales_total: int, scotland_total: int) -> None:
    """Download the output areas of England and Wales and of Scotland.

    Args:
        england_wales_total: The number of output areas to request in England and Wales.
        scotland_total: The number of output areas to request in Scotland.

    Raises:
        RuntimeError: If a code repeats, or the two England and Wales tables do not match.
    """
    folder = GB_PATHS.oa_england_wales.parent
    population = _paged(
        cache_dir=folder / "_nomis_cache",
        total=england_wales_total,
        page=NOMIS_PAGE,
        fetch=_nomis_page,
        label="nomis",
    )
    centroids = _paged(
        cache_dir=folder / "_oa_centroid_cache",
        total=england_wales_total,
        page=OA_CENTROID_PAGE,
        fetch=partial(_arcgis_page, url=OA_CENTROID_URL, page=OA_CENTROID_PAGE, centroid=False),
        label="oa centroids",
    )
    england_wales = centroids.join(population, on="code", how="full", coalesce=True)
    unmatched = england_wales.filter(
        pl.col("population").is_null() | pl.col("easting").is_null()
    ).height
    if england_wales["code"].is_duplicated().any() or unmatched:
        msg = f"England and Wales output areas: {unmatched} unmatched codes or a repeated code"
        raise RuntimeError(msg)
    write_parquet_atomic(frame=england_wales, path=GB_PATHS.oa_england_wales)
    scotland = _paged(
        cache_dir=folder / "_scotland_oa_cache",
        total=scotland_total,
        page=SCOTLAND_OA_PAGE,
        fetch=partial(_arcgis_page, url=SCOTLAND_OA_URL, page=SCOTLAND_OA_PAGE, centroid=True),
        label="scotland output areas",
    )
    if scotland["code"].is_duplicated().any():
        msg = "a Scottish output-area code repeats"
        raise RuntimeError(msg)
    scotland = scotland.with_columns(population=pl.lit(SCOTLAND_POPULATION_2022 / scotland.height))
    write_parquet_atomic(frame=scotland, path=GB_PATHS.oa_scotland)
    write_lineage(
        product_dir=folder,
        note={
            "source_address": [NOMIS_URL, OA_CENTROID_URL, SCOTLAND_OA_URL],
            "script": SCRIPT_PATH,
            "rows": {"england_wales": england_wales.height, "scotland": scotland.height},
            "population": {
                "england_wales": float(england_wales["population"].sum()),
                "scotland": float(scotland["population"].sum()),
            },
            "licence": OGL,
        },
    )
    _readme(
        product_dir=folder,
        frame=pl.concat([england_wales, scotland.select(england_wales.columns)]),
        title="Census output areas of Great Britain, with population and centroid",
        source_page="https://www.nomisweb.co.uk/sources/census_2021",
        licence=f"{OGL} {NESO_LICENCE} for the licence areas.",
        timestamp_convention="No time columns.",
        descriptions={
            "code": "The output-area code.",
            "population": (
                "Usual residents, Census 2021, in England and Wales; an equal share of Scotland's "
                "Census 2022 population in Scotland."
            ),
            "easting": "Centroid easting, EPSG:27700, metres.",
            "northing": "Centroid northing, EPSG:27700, metres.",
        },
        gotchas=[
            (
                "England and Wales's centroids are population-weighted; Scotland's are the "
                "polygons' geometric centroids."
            ),
            "Scotland's output-area populations are equal shares, not counts.",
        ],
        cache_hint="the `_*_cache/` folders",
    )
    print(
        f"output areas: {england_wales.height} in England and Wales, {scotland.height} in Scotland"
    )


def fetch_calendar() -> None:
    """Download GOV.UK's bank-holiday file."""
    content = get_response(url=BANK_HOLIDAYS_URL).content
    path = GB_PATHS.bank_holidays
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    write_lineage(
        product_dir=path.parent,
        note={"source_address": BANK_HOLIDAYS_URL, "script": SCRIPT_PATH, "licence": OGL},
    )


# ---------------------------------------------------------------------------------------------
# One-chunk measurement
# ---------------------------------------------------------------------------------------------


def measure(*, scratch: Path) -> dict[str, Any]:
    """Fetch one chunk of each source into a scratch folder and print its size.

    Args:
        scratch: The scratch folder.

    Returns:
        Each chunk's name mapped to its rows and bytes.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, Any] = {}
    chunks: dict[str, Callable[[], pl.DataFrame]] = {
        "agv_2024": partial(_agv_year, "2024"),
        "nomis_page_0": partial(_nomis_page, "0"),
        "oa_centroid_page_0": partial(
            _arcgis_page, "0", url=OA_CENTROID_URL, page=OA_CENTROID_PAGE, centroid=False
        ),
        "scotland_oa_page_0": partial(
            _arcgis_page, "0", url=SCOTLAND_OA_URL, page=SCOTLAND_OA_PAGE, centroid=True
        ),
    }
    for name, fetch in chunks.items():
        frame = fetch()
        path = scratch / f"{name}.parquet"
        write_parquet_atomic(frame=frame, path=path)
        sizes[name] = {"rows": frame.height, "bytes": path.stat().st_size}
        print(f"{name}: {frame.height} rows, {path.stat().st_size / 1e6:.2f} MB stored", flush=True)
    return sizes


def main() -> None:
    """Run one sub-command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "source", choices=["elexon", "agv", "neso", "geography", "calendar", "measure", "all"]
    )
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    today = datetime.now(UTC).date()
    end = args.end if args.end is not None else today - timedelta(days=2)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    if args.source == "measure":
        measure(scratch=SCRATCH_DIR / "measure")
        return
    if args.source in {"elexon", "all"}:
        fetch_elexon(root=INPUTS_DIR, end=end, threads=args.threads)
    if args.source in {"agv", "all"}:
        fetch_agv(today=today)
    if args.source in {"neso", "all"}:
        fetch_neso(today=today)
    if args.source in {"geography", "all"}:
        fetch_licence_areas()
        fetch_output_areas(
            england_wales_total=EXPECTED_OA_ENGLAND_WALES, scotland_total=EXPECTED_OA_SCOTLAND
        )
    if args.source in {"calendar", "all"}:
        fetch_calendar()


if __name__ == "__main__":
    main()
