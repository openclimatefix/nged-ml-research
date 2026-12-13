r"""Write the README and lineage notes beside experiment 789's data, from the files themselves.

Every fact a README states about the data (row counts, dtypes, null counts, spans) is read from the
written tables at run time, as the `data-download` skill requires. The gotchas come from
`validation/validation.json`, which `e00789_validate.py` wrote.

    PYTHONPATH=studies/weather_downloads:ml-experiments/00789-france-era5-cams-for-pretraining \
      uv run --no-sync python ml-experiments/00789-france-era5-cams-for-pretraining/e00789_readme.py
"""

# ruff: noqa: E501  # README text is one long string per column or gotcha
import json
from typing import Final

import e00789_common as common
import polars as pl
from lineage import write_lineage_note, write_readme  # ty: ignore[import-not-found]

SCRIPT_FOLDER: Final[str] = f"ml-experiments/{common.EXPERIMENT_FOLDER}"
ERA5_COLUMNS: Final[dict[str, str]] = {
    "series_id": "`FR` (France) or the INSEE code of one of the 12 metropolitan regions.",
    "time": "UTC. Instantaneous fields are at the stamp. Accumulated fields cover the hour ending at the stamp.",
    "t2m_k": "2 m temperature, K.",
    "d2m_k": "2 m dew point, K.",
    "u10_m_s": "10 m eastward wind component, m/s.",
    "v10_m_s": "10 m northward wind component, m/s.",
    "tcc": "Total cloud cover, fraction 0 to 1.",
    "ssrd_w_m2": "Surface downward short-wave radiation, W/m², mean over the hour ending at `time` (ERA5's J/m² divided by 3,600).",
    "strd_w_m2": "Surface downward long-wave radiation, W/m², mean over the hour ending at `time`.",
    "tp_mm": "Total precipitation, mm, over the hour ending at `time`.",
    "t925_k": "Temperature at 925 hPa, K.",
    "expver_instant": "ERA5 release of the hour's 2 m temperature: `0001` final, `0005` preliminary ERA5T.",
    "inversion_k": "`t925_k` minus `t2m_k`, K.",
}
CAMS_COLUMNS: Final[dict[str, str]] = {
    "series_id": "`FR` or the INSEE code of a region.",
    "time": "UTC, the end of the 15-minute step.",
    "toa_w_m2": "Top-of-atmosphere irradiance on a horizontal plane, W/m², mean over the step.",
    "clear_sky_ghi_w_m2": "Clear-sky global horizontal irradiance, W/m².",
    "clear_sky_bhi_w_m2": "Clear-sky beam horizontal irradiance, W/m².",
    "clear_sky_dhi_w_m2": "Clear-sky diffuse horizontal irradiance, W/m².",
    "clear_sky_bni_w_m2": "Clear-sky beam normal irradiance, W/m².",
    "ghi_w_m2": "All-sky global horizontal irradiance, W/m².",
    "bhi_w_m2": "All-sky beam horizontal irradiance, W/m².",
    "dhi_w_m2": "All-sky diffuse horizontal irradiance, W/m².",
    "bni_w_m2": "All-sky beam normal irradiance, W/m².",
    "reliability": "The service's reliability flag, weighted like the fluxes.",
    "weight_present": "Share of the series' weight that had a value at the step.",
}


def _describe(*, name: str, frame: pl.DataFrame) -> str:
    """Return a sentence on a table's size and span, read from the frame."""
    return (
        f"`{name}` has {frame.height:,} rows, {frame['series_id'].n_unique()} series, "
        f"and spans {frame['time'].min()} to {frame['time'].max()}; "
        f"dtype of `time` is {frame.schema['time']}."
    )


def main() -> None:
    """Write the ERA5 and CAMS READMEs and lineage notes."""
    era5 = pl.read_parquet(common.TABLES_DIR / "era5_population_weighted.parquet")
    cams = pl.read_parquet(common.TABLES_DIR / "cams15_population_weighted.parquet")
    validation = json.loads((common.DATA_DIR / "validation" / "validation.json").read_text())
    era5_nulls = {
        c: int(era5[c].null_count()) + int(era5[c].is_nan().sum())
        for c in era5.columns
        if era5.schema[c].is_float()
    }
    cams_nulls = {c: int(cams[c].null_count()) for c in cams.columns if cams.schema[c].is_float()}
    stations = validation["stations_comparison"]
    write_lineage_note(
        product_dir=common.ERA5_DIR,
        source_address="https://cds.climate.copernicus.eu/api (datasets reanalysis-era5-single-levels and reanalysis-era5-pressure-levels)",
        request_description=(
            "ERA5 hourly, 2 m temperature, 2 m dew point, 10 m wind components, total cloud cover, "
            "surface downward short- and long-wave radiation, total precipitation, and 925 hPa "
            "temperature, cropped to 41 to 52 N and -6 to 9.25 E, "
            f"{common.FIRST_DATE} to {common.LAST_DATE}, requested half-year by half-year."
        ),
        variables=["t2m", "d2m", "u10", "v10", "tcc", "ssrd", "strd", "tp", "t"],
        extra={
            "script": f"{SCRIPT_FOLDER}/e00789_fetch_era5.py",
            "area_north_west_south_east": common.AREA_NORTH_WEST_SOUTH_EAST,
            "cells_per_hour": common.CELLS_PER_HOUR,
            "note": "Per-request records: records/*.json. Validation: validation/validation.json.",
            "expver_hours": validation["era5_table"]["expver_hours"],
            "newest_final_hour": validation["era5_table"]["newest_final_hour"],
        },
    )
    write_readme(
        product_dir=common.ERA5_DIR,
        product_name="ERA5 hourly fields over France and a margin, and their population-weighted series",
        source_web_page="https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        script_path=f"{SCRIPT_FOLDER}/e00789_fetch_era5.py (download), {SCRIPT_FOLDER}/e00789_build_weighted.py (weighting)",
        columns=ERA5_COLUMNS,
        missing_value_convention=(
            "Neither null nor NaN: "
            + ", ".join(f"`{c}` {n}" for c, n in era5_nulls.items())
            + " missing values counted on the written weighted table."
        ),
        gotchas=[
            _describe(name="tables/era5_population_weighted.parquet", frame=era5),
            "Hours from "
            + str(validation["era5_table"]["oldest_preliminary_hour"])
            + " are preliminary ERA5T (`expver` 0005); earlier hours are final (`0001`).",
            "Accumulated fields are the hour ending at the stamp, so a station row labelled `t` (the hour starting at `t`) lines up with ERA5 at `t + 1 h`.",
            f"ERA5 2 m temperature is {stations['overall_FR']['bias_c']:.2f} °C against experiment 778's station mean for France, and much colder for region 84 (Auvergne-Rhône-Alpes): see `validation/validation.json`.",
            "Chunk files are named by their first and last dates. Two overlapping chunk files double the hours they share, so the weighted build raises on a duplicated series-hour.",
        ],
        external_docs={
            "ERA5 hourly data on single levels": "https://doi.org/10.24381/cds.adbb2d47",
            "ERA5 hourly data on pressure levels": "https://doi.org/10.24381/cds.bd0915c6",
            "Hersbach et al. (2020), the ERA5 reanalysis": "https://doi.org/10.1002/qj.3803",
        },
        lineage_filenames=["lineage.json"],
    )
    write_lineage_note(
        product_dir=common.CAMS_DIR,
        source_address="https://ads.atmosphere.copernicus.eu/api (dataset cams-solar-radiation-timeseries)",
        request_description=(
            "CAMS Radiation Service all-sky irradiation (sky type observed_cloud), time step 15 minutes, "
            f"universal time, at 90 points over France, {common.FIRST_DATE} to {common.LAST_DATE}."
        ),
        variables=["toa", "ghi", "bhi", "dhi", "bni", "clear-sky versions", "reliability"],
        extra={
            "script": f"{SCRIPT_FOLDER}/e00789_fetch_cams15.py",
            "points": "cams_points.parquet",
            "note": "Validation: validation/validation.json, key cams.",
        },
    )
    write_readme(
        product_dir=common.CAMS_DIR,
        product_name="CAMS 15-minute irradiation at 90 points over France, and its population-weighted series",
        source_web_page="https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries",
        script_path=f"{SCRIPT_FOLDER}/e00789_fetch_cams15.py (download), {SCRIPT_FOLDER}/e00789_build_weighted.py (weighting)",
        columns=CAMS_COLUMNS,
        missing_value_convention=(
            "Polars null where the service marks a value missing: "
            + ", ".join(f"`{c}` {n}" for c, n in cams_nulls.items())
            + " nulls counted on the written weighted table."
        ),
        gotchas=[
            _describe(name="tables/cams15_population_weighted.parquet", frame=cams),
            "The service gives Wh/m² summed over each 15-minute step; the tables hold the mean flux in W/m² (times 4).",
            "The stamp is the end of the step, as in ERA5. The hourly mean of the four steps ending in an hour matches ERA5's hour-ending radiation best at a shift of zero hours.",
            "Each point stands for a 1-degree block of the population weights; a series' point weights sum to 1.",
        ],
        external_docs={
            "CAMS Radiation Service": "https://www.soda-pro.com/web-services/radiation/cams-radiation-service",
            "CAMS solar radiation time-series dataset": "https://ads.atmosphere.copernicus.eu/datasets/cams-solar-radiation-timeseries",
        },
        lineage_filenames=["lineage.json"],
    )


if __name__ == "__main__":
    main()
