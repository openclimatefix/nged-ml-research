"""Fetch true-colour satellite images of France from NASA GIBS for the study's figure.

Run (the final run writes to the study's `inputs/satellite` folder):

```bash
uv run python studies/france_dec_2026_misses/fetch_satellite.py \
    --output-dir "$S/inputs/satellite" --eco2mix-dir "$S/inputs/eco2mix" \
    --entsoe-dir "$S/inputs/entsoe"
```

NASA's Global Imagery Browse Services (GIBS) serves a true-colour mosaic of each day's passes of
polar-orbiting satellites. The script fetches one image for each of 6, 7, and 8 December 2026 and
one clear late-November day before them. The contrast day is chosen by a stated rule: among the
14 days before 6 December, the day with the largest mean solar output in RTE's eCO2mix real-time
national data. Layers are tried in the order of `LAYERS`, and the first layer that has data for
every day is used for all of them, so the four images come from one instrument.

Each image is cached as a JPEG and skipped if it exists already. `lineage_satellite.json` records
the request URL and fetch time of each image, the daily mean solar output, and the contrast-day
rule. The script also caches a small GeoJSON of country outlines from Natural Earth (public domain),
which the chart uses to draw France's border.
"""

import argparse
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, NotRequired, TypedDict

import httpx
import polars as pl
from entsoe_check import utc_times

GIBS_URL: Final[str] = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
LAYERS: Final[tuple[str, ...]] = (
    "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
    "VIIRS_NOAA21_CorrectedReflectance_TrueColor",
    "VIIRS_SNPP_CorrectedReflectance_TrueColor",
    "MODIS_Terra_CorrectedReflectance_TrueColor",
    "MODIS_Aqua_CorrectedReflectance_TrueColor",
)
"""Layers in order of preference: VIIRS first, then MODIS."""
EVENT_DAYS: Final[tuple[date, ...]] = (date(2026, 12, 6), date(2026, 12, 7), date(2026, 12, 8))
CONTRAST_WINDOW_DAYS: Final[int] = 14
"""The contrast day is one of this many days before the first event day."""
MIN_STEPS_PER_DAY: Final[int] = 90
"""A day needs at least this many of its 96 quarter-hour eCO2mix rows to be a contrast candidate."""
BBOX: Final[tuple[float, float, float, float]] = (-5.5, 41.0, 10.0, 51.5)
"""West, south, east, north in degrees: all of mainland France and Corsica."""
WIDTH_PX: Final[int] = 1550
HEIGHT_PX: Final[int] = 1050
"""At 100 pixels per degree in both directions, each JPEG is about 250 KB."""
MIN_BYTES: Final[int] = 50_000
"""GIBS returns a blank image of about 14 KB for a layer without data."""
OUTLINE_URL: Final[str] = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    "ne_50m_admin_0_countries.geojson"
)
OUTLINE_FILE: Final[str] = "outline_countries.geojson"
CREDIT_PAGE: Final[str] = "https://nasa-gibs.github.io/gibs-api-docs/"
POLICY_PAGE: Final[str] = (
    "https://www.earthdata.nasa.gov/engage/open-data-services-software-policies"
)
ACKNOWLEDGEMENT: Final[str] = (
    "We acknowledge the use of imagery provided by services from NASA's Global Imagery Browse "
    "Services (GIBS), part of NASA's Earth Science Data and Information System (ESDIS)."
)
"""The acknowledgement that the GIBS documentation asks for, verbatim."""
QUARTER_HOURS_PER_HOUR: Final[int] = 4
MIDDAY_HOURS: Final[tuple[int, ...]] = (11, 12, 13)
"""UTC hours whose start labels make up the midday window, 11:00 to 14:00 UTC."""
SOLAR_FILE_GLOB: Final[str] = "GUI_WIND_SOLAR_GENERATION_FORECAST_SOLAR_2026*.csv"
LINEAGE_FILE: Final[str] = "lineage_satellite.json"
CONTRAST_RULE: Final[str] = (
    f"the day with the largest mean eCO2mix real-time national solar output (UTC date) among the "
    f"{CONTRAST_WINDOW_DAYS} days before the first event day (the same day also has the highest "
    "mean solar output divided by the top-of-atmosphere irradiance, a clearness measure)"
)


class ImageRecord(TypedDict):
    """One cached image and where it came from."""

    day: str
    role: str
    layer: str
    file: str
    request_url: str
    fetched_at_utc: str
    size_bytes: int
    solar_daily_mean_mw: NotRequired[float | None]
    solar_day_ahead_mean_mw: NotRequired[float | None]
    solar_midday_measured_mw: NotRequired[float | None]
    solar_midday_day_ahead_mw: NotRequired[float | None]


def daily_mean_solar(*, eco2mix_dir: Path) -> pl.DataFrame:
    """Mean solar output in megawatts for each UTC date in the real-time national files.

    Args:
        eco2mix_dir: Folder of `eco2mix-national-tr_national_YYYY-MM.parquet` files.

    Returns:
        A frame with columns `day` (date) and `solar_mean_mw`, one row per date with at least
        `MIN_STEPS_PER_DAY` quarter-hour values.
    """
    paths = sorted(eco2mix_dir.glob("eco2mix-national-tr_national_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no eco2mix-national-tr files in {eco2mix_dir}")
    return (
        pl.concat([pl.read_parquet(path, columns=["date_heure", "solaire"]) for path in paths])
        .select(
            day=pl.col("date_heure").str.to_datetime(time_zone="UTC").dt.date(),
            solar_mw=pl.col("solaire").cast(pl.Float64, strict=False),
        )
        .drop_nulls()
        .group_by("day")
        .agg(solar_mean_mw=pl.col("solar_mw").mean(), n_steps=pl.len())
        .filter(pl.col("n_steps") >= MIN_STEPS_PER_DAY)
        .select("day", "solar_mean_mw")
        .sort("day")
    )


def daily_mean_day_ahead_solar(*, entsoe_dir: Path) -> dict[date, float]:
    """Mean of RTE's day-ahead solar forecast in megawatts for each UTC date in 2026.

    The forecast is the "Day-ahead (MW)" column of ENTSO-E's 2026 wind and solar generation
    forecast file for solar. The eCO2mix `prevision_j1` and `prevision_j` columns forecast demand,
    not solar output.

    Args:
        entsoe_dir: Folder holding the ENTSO-E CSV files.

    Returns:
        A mapping from UTC date to the mean of the day's day-ahead values, over the intervals
        that have a value.
    """
    paths = sorted(entsoe_dir.glob(SOLAR_FILE_GLOB))
    if not paths:
        raise FileNotFoundError(f"no 2026 ENTSO-E solar file in {entsoe_dir}")
    pieces = []
    for path in paths:
        frame = pl.read_csv(path, infer_schema_length=0)
        times, _ = utc_times(frame=frame, path=path)
        pieces.append(
            frame.select(
                time=times,
                da_mw=pl.col("Day-ahead (MW)").cast(pl.Float64, strict=False),
            )
        )
    daily = (
        pl.concat(pieces)
        .drop_nulls()
        .group_by(day=pl.col("time").dt.date())
        .agg(da_mean_mw=pl.col("da_mw").mean())
    )
    return dict(daily.iter_rows())


def midday_mean_solar(*, eco2mix_dir: Path) -> dict[date, float]:
    """Mean measured solar output in megawatts over `MIDDAY_HOURS` for each UTC date.

    The eCO2mix real-time file is quarter-hourly with UTC start stamps, so each hour's value is
    the mean of its four quarter-hours, and the window is the mean of the three hours. A date
    without all 12 quarter-hours is left out.

    Args:
        eco2mix_dir: Folder of `eco2mix-national-tr_national_YYYY-MM.parquet` files.

    Returns:
        A mapping from UTC date to the midday mean.
    """
    paths = sorted(eco2mix_dir.glob("eco2mix-national-tr_national_*.parquet"))
    frame = (
        pl.concat([pl.read_parquet(path, columns=["date_heure", "solaire"]) for path in paths])
        .select(
            time=pl.col("date_heure").str.to_datetime(time_zone="UTC"),
            solar_mw=pl.col("solaire").cast(pl.Float64, strict=False),
        )
        .drop_nulls()
        .filter(pl.col("time").dt.hour().is_in(MIDDAY_HOURS))
        .group_by(day=pl.col("time").dt.date())
        .agg(mean_mw=pl.col("solar_mw").mean(), n_steps=pl.len())
        .filter(pl.col("n_steps") == len(MIDDAY_HOURS) * QUARTER_HOURS_PER_HOUR)
    )
    return dict(frame.select("day", "mean_mw").iter_rows())


def midday_mean_day_ahead_solar(*, entsoe_dir: Path) -> dict[date, float]:
    """Mean of RTE's day-ahead solar forecast in megawatts over `MIDDAY_HOURS` for each UTC date.

    ENTSO-E's 2026 file is hourly and labelled in UTC by the start of the hour, the same hour
    labels as the eCO2mix quarter-hours above.

    Args:
        entsoe_dir: Folder holding the ENTSO-E CSV files.

    Returns:
        A mapping from UTC date to the mean of the three hourly forecasts.
    """
    paths = sorted(entsoe_dir.glob(SOLAR_FILE_GLOB))
    if not paths:
        raise FileNotFoundError(f"no 2026 ENTSO-E solar file in {entsoe_dir}")
    pieces = []
    for path in paths:
        frame = pl.read_csv(path, infer_schema_length=0)
        times, step = utc_times(frame=frame, path=path)
        if step != timedelta(hours=1):
            raise ValueError(f"{path.name} is not hourly: {step}")
        pieces.append(
            frame.select(time=times, da_mw=pl.col("Day-ahead (MW)").cast(pl.Float64, strict=False))
        )
    daily = (
        pl.concat(pieces)
        .drop_nulls()
        .filter(pl.col("time").dt.hour().is_in(MIDDAY_HOURS))
        .group_by(day=pl.col("time").dt.date())
        .agg(mean_mw=pl.col("da_mw").mean(), n_hours=pl.len())
        .filter(pl.col("n_hours") == len(MIDDAY_HOURS))
    )
    return dict(daily.select("day", "mean_mw").iter_rows())


def pick_contrast_day(*, daily: pl.DataFrame, first_event_day: date) -> date:
    """Apply the contrast-day rule in `CONTRAST_RULE`."""
    window = daily.filter(
        pl.col("day").is_between(
            first_event_day - timedelta(days=CONTRAST_WINDOW_DAYS),
            first_event_day - timedelta(days=1),
        )
    )
    if window.is_empty():
        raise ValueError("no eCO2mix solar data in the contrast window")
    return window.sort("solar_mean_mw", descending=True).item(0, "day")


def gibs_params(*, layer: str, day: date) -> dict[str, str | int]:
    """The GetMap parameters for one layer and day."""
    west, south, east, north = BBOX
    return {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": layer,
        "SRS": "EPSG:4326",
        "BBOX": f"{west},{south},{east},{north}",
        "WIDTH": WIDTH_PX,
        "HEIGHT": HEIGHT_PX,
        "FORMAT": "image/jpeg",
        "TIME": f"{day:%Y-%m-%d}",
    }


def image_path(*, directory: Path, layer: str, day: date) -> Path:
    """Where the cached image for one layer and day lives."""
    return directory / f"{layer}_{day:%Y-%m-%d}.jpg"


def fetch_image(
    *, client: httpx.Client, directory: Path, layer: str, day: date, role: str
) -> ImageRecord | None:
    """Fetch one image unless cached, returning None when the layer has no data for the day.

    Args:
        client: The HTTP client.
        directory: The folder that holds the cached images.
        layer: The GIBS layer name.
        day: The UTC date of the image.
        role: Why the image is in the figure, `event` or `clear day for contrast`.

    Returns:
        The image's lineage record, or None when GIBS returns a blank image for the layer and
        day.

    Raises:
        RuntimeError: If GIBS answers with something other than an image.
    """
    path = image_path(directory=directory, layer=layer, day=day)
    request = client.build_request("GET", GIBS_URL, params=gibs_params(layer=layer, day=day))
    fetched_at = "unknown (file was cached before this run)"
    if not path.exists():
        response = client.send(request)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if not content_type.startswith("image/"):
            raise RuntimeError(f"GIBS returned {content_type} for {layer} {day}")
        if len(response.content) < MIN_BYTES:
            print(f"{layer} {day}: {len(response.content)} bytes, no data", flush=True)
            return None
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_bytes(response.content)
        partial.replace(path)
        fetched_at = datetime.now(tz=UTC).isoformat(timespec="seconds")
    print(f"{path.name}: {path.stat().st_size / 1000:.0f} KB", flush=True)
    return ImageRecord(
        day=f"{day:%Y-%m-%d}",
        role=role,
        layer=layer,
        file=path.name,
        request_url=str(request.url),
        fetched_at_utc=fetched_at,
        size_bytes=path.stat().st_size,
    )


def keep_previous_fetch_times(*, records: list[ImageRecord], lineage_path: Path) -> None:
    """Carry over the fetch time of a cached image from the lineage of an earlier run."""
    if not lineage_path.exists():
        return
    previous = {
        (record["layer"], record["day"]): record
        for record in json.loads(lineage_path.read_text())["images"]
    }
    for record in records:
        old = previous.get((record["layer"], record["day"]))
        if old is not None and record["fetched_at_utc"].startswith("unknown"):
            record["fetched_at_utc"] = old["fetched_at_utc"]


def fetch_outline(*, client: httpx.Client, directory: Path) -> Path:
    """Cache the Natural Earth country outlines that touch the image's bounding box."""
    path = directory / OUTLINE_FILE
    if path.exists():
        return path
    response = client.get(OUTLINE_URL)
    response.raise_for_status()
    kept = []
    for feature in response.json()["features"]:
        polygons = _polygons(geometry=feature["geometry"])
        near = [ring_set for ring_set in polygons if _touches(ring=ring_set[0])]
        if near:
            kept.append(
                {
                    "type": "Feature",
                    "properties": {"name": feature["properties"].get("NAME_EN")},
                    "geometry": {"type": "MultiPolygon", "coordinates": near},
                }
            )
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": kept}))
    print(f"{path.name}: {len(kept)} countries, {path.stat().st_size / 1000:.0f} KB", flush=True)
    return path


def _polygons(*, geometry: dict) -> list:
    """The polygons of a Polygon or MultiPolygon geometry, each a list of rings."""
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"]]
    return list(geometry["coordinates"])


def _touches(*, ring: list[list[float]]) -> bool:
    """Whether a ring's bounding box overlaps the image's bounding box."""
    west, south, east, north = BBOX
    longitudes = [point[0] for point in ring]
    latitudes = [point[1] for point in ring]
    return (
        max(longitudes) >= west
        and min(longitudes) <= east
        and max(latitudes) >= south
        and min(latitudes) <= north
    )


def main() -> None:
    """Choose the contrast day, fetch the images, and write the lineage."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eco2mix-dir", type=Path, required=True)
    parser.add_argument("--entsoe-dir", type=Path, required=True)
    parser.add_argument(
        "--max-images", type=int, default=None, help="stop after this many new downloads (smoke)"
    )
    args = parser.parse_args()

    daily = daily_mean_solar(eco2mix_dir=args.eco2mix_dir)
    contrast_day = pick_contrast_day(daily=daily, first_event_day=EVENT_DAYS[0])
    days = [(contrast_day, "clear day for contrast"), *[(d, "event") for d in EVENT_DAYS]]
    solar = dict(daily.iter_rows())
    day_ahead = daily_mean_day_ahead_solar(entsoe_dir=args.entsoe_dir)
    midday_measured = midday_mean_solar(eco2mix_dir=args.eco2mix_dir)
    midday_day_ahead = midday_mean_day_ahead_solar(entsoe_dir=args.entsoe_dir)
    print(f"contrast day: {contrast_day} ({solar[contrast_day]:.0f} MW mean solar)", flush=True)

    lineage_path = args.output_dir / LINEAGE_FILE
    downloads_left = args.max_images
    selected_layer: str | None = None
    records: list[ImageRecord] = []
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for layer in LAYERS:
            records = []
            for day, role in days:
                path = image_path(directory=args.output_dir, layer=layer, day=day)
                was_cached = path.exists()
                if downloads_left is not None and downloads_left <= 0 and not was_cached:
                    break
                record = fetch_image(
                    client=client, directory=args.output_dir, layer=layer, day=day, role=role
                )
                if record is None:
                    break
                record["solar_daily_mean_mw"] = solar.get(day)
                record["solar_day_ahead_mean_mw"] = day_ahead.get(day)
                record["solar_midday_measured_mw"] = midday_measured.get(day)
                record["solar_midday_day_ahead_mw"] = midday_day_ahead.get(day)
                records.append(record)
                if not was_cached and downloads_left is not None:
                    downloads_left -= 1
            if len(records) == len(days):
                selected_layer = layer
                break
            if downloads_left is not None and downloads_left <= 0:
                break
        fetch_outline(client=client, directory=args.output_dir)
    keep_previous_fetch_times(records=records, lineage_path=lineage_path)
    lineage = {
        "source": "NASA Global Imagery Browse Services (GIBS), WMS, EPSG:4326",
        "source_url": GIBS_URL,
        "credit": "NASA Global Imagery Browse Services (GIBS), part of NASA ESDIS",
        "credit_page": CREDIT_PAGE,
        "policy_page": POLICY_PAGE,
        "acknowledgement": ACKNOWLEDGEMENT,
        "bbox_west_south_east_north": list(BBOX),
        "size_px": [WIDTH_PX, HEIGHT_PX],
        "contrast_day_rule": CONTRAST_RULE,
        "contrast_day": f"{contrast_day:%Y-%m-%d}",
        "selected_layer": selected_layer,
        "complete": selected_layer is not None,
        "images": records,
        "outline_source": "Natural Earth 1:50m admin-0 countries (public domain)",
        "outline_url": OUTLINE_URL,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lineage_path.write_text(json.dumps(lineage, indent=2))
    print(f"wrote {lineage_path}; complete={lineage['complete']}", flush=True)


if __name__ == "__main__":
    main()
