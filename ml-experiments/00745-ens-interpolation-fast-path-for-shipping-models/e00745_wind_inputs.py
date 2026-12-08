# ruff: noqa: E402
"""Build experiment 745's wind case summaries: arm WC (production's methods) and arm WS (PCHIP).

For each daily 00 UTC run from 2024-04-01 to 2026-10-31, the script builds the 51 members' rows at
the three wind farms with experiment 666's `build_run`, which calls production's
`TabularFeatureEngineer`: production's `_upsample_nwp_to_half_hourly` interpolates the 10 m and
100 m wind components and the temperature linearly to each half-hour's end label, and
`weather_utils.wind.wind_feature_expressions` derives speed and direction from the interpolated
components. Those rows are arm WC's. Arm WS copies them and replaces only the wind speed and the
sine and cosine of the direction at both heights: each member's native u and v components at the
farm's H3 cell are interpolated by PCHIP (`scipy.interpolate.PchipInterpolator`) through that run's
stamps, which are 3-hourly to 144 hours and 6-hourly after, so the interpolant follows the uneven
spacing across the change at 144 hours; speed and direction are then derived from the PCHIP
components with production's own expressions. Temperature stays linear in both arms.

Each arm's member rows are summarised per case with experiment 666's `run_features` (mean and
standard deviation across the members of the speeds, the direction's sine and cosine, and the
temperature, and of the physics-lite power) and kept only on the case keys of experiment 666's
stored `wind_features`, every one of which must be present, so both arms train on experiment 666's
cases. Every input of a case comes from its own run, published at 09:00 UTC; the forecast origin is
12:00 UTC.

Two checks run on every build and raise on failure:

- **Linear path.** For three runs (one from each era of member files), the script runs its own
  component interpolation with `method="linear"` and compares the derived speed, sine, and cosine
  with arm WC's member rows from production's code, to 1e-4 absolute. A pass shows that arm WS
  differs from arm WC only in the interpolation method.
- **Experiment 666.** Arm WC's summaries are compared with experiment 666's stored summaries on
  every stored case, to 1e-5 absolute (the summaries are Float32, so 1e-6 would fail on rounding).

Each farm's file per arm has a code-hash stamp; a rerun skips matching files and refuses to
overwrite a file whose stamp differs.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug> OMP_NUM_THREADS=1 systemd-run --user --scope \
        -p MemoryMax=16G -p MemorySwapMax=0 taskset -c 0-7 uv run --no-sync python \
        ml-experiments/00745-*/e00745_wind_inputs.py [--init-from 2025-01-01 --init-to 2025-01-31]
"""

import argparse
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_wind_features as features
import e00666_wind_members as members
import e00745_common as paths
import e00745_fitting as fitting
import numpy as np
import patito as pt
import polars as pl
from contracts.power_schemas import TimeSeriesMetadata
from contracts.typing_utils import typeddict_to_dict
from scipy.interpolate import PchipInterpolator
from studies.pv_dataset import wind_sites
from weather_utils.wind import wind_feature_expressions

paths.require_attributes(
    required={
        common: ("FEATURE_DIR", "MEMBERS", "LAST_RUN"),
        features: ("KEYS", "run_features"),
        members: ("build_run", "settings"),
    }
)

type MethodType = Literal["linear", "pchip"]

FIRST_RUN: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
HEIGHTS: Final[tuple[Literal["10m", "100m"], ...]] = ("10m", "100m")
COMPONENTS: Final[tuple[str, ...]] = ("wind_u_10m", "wind_v_10m", "wind_u_100m", "wind_v_100m")
LINEAR_CHECK_RUNS: Final[tuple[datetime, ...]] = (
    datetime(2025, 3, 3, tzinfo=UTC),
    datetime(2026, 1, 5, tzinfo=UTC),
    datetime(2026, 8, 3, tzinfo=UTC),
)
"""One run from each era of experiment 666's member files, as `e00745_wind_identity.py` uses."""
LINEAR_TOLERANCE: Final[float] = 1e-4
SUMMARY_TOLERANCE: Final[float] = 1e-5
WIND_COLUMNS: Final[tuple[str, ...]] = (
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_dir_sin_10m",
    "wind_dir_cos_10m",
    "wind_dir_sin_100m",
    "wind_dir_cos_100m",
)
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00745_common.py",
    Path(features.__file__),
    Path(members.__file__),
)


def interpolate_components(
    *, stamps: np.ndarray, values: np.ndarray, targets: np.ndarray, method: MethodType
) -> np.ndarray:
    """Return the components at the target hours, interpolated through the stamps.

    Args:
        stamps: Hours from the run to each native stamp, increasing.
        values: One column per component, one row per stamp.
        targets: Hours from the run to each half-hour's end label, inside the stamps' range.
        method: `linear` (production's) or `pchip` (arm WS's).

    Returns:
        One column per component, one row per target.
    """
    if targets.min() < stamps[0] or targets.max() > stamps[-1]:
        msg = "a half-hour lies outside the run's stamps"
        raise ValueError(msg)
    if method == "linear":
        return np.stack(
            [np.interp(targets, stamps, values[:, k]) for k in range(values.shape[1])], axis=1
        )
    return PchipInterpolator(stamps, values, axis=0, extrapolate=False)(targets)


def read_components(*, settings: object, init: datetime, cells: list[int]) -> pl.DataFrame:
    """Return the run's native wind components at the cells, every stamp and member."""
    return (
        pl.scan_delta(settings.nwp_data_path)  # ty: ignore[unresolved-attribute]
        .filter(pl.col("init_time") == init, pl.col("h3_index").is_in(cells))
        .select("h3_index", "valid_time", "ensemble_member", *COMPONENTS)
        .collect()
        .sort("h3_index", "ensemble_member", "valid_time")
    )


def replace_wind(
    *, rows: pl.DataFrame, native: pl.DataFrame, cell_of: dict[int, int], method: MethodType
) -> pl.DataFrame:
    """Return the member rows with speed and direction derived from re-interpolated components."""
    init = rows["power_fcst_init_time"][0] - timedelta(hours=common.RUN_TO_PUBLICATION_HOURS)
    pieces = []
    for (series, member), part in rows.group_by(
        "time_series_id", "ensemble_member", maintain_order=True
    ):
        stamps = native.filter(
            (pl.col("h3_index") == cell_of[int(series)]) & (pl.col("ensemble_member") == member)
        ).drop_nulls(list(COMPONENTS))
        hours = (stamps["valid_time"] - init).dt.total_microseconds().to_numpy() / 3.6e9
        targets = (part["valid_time"] - init).dt.total_microseconds().to_numpy() / 3.6e9
        values = interpolate_components(
            stamps=hours,
            values=stamps.select(list(COMPONENTS)).to_numpy().astype(np.float64),
            targets=targets,
            method=method,
        )
        pieces.append(
            part.with_columns(
                **{c: pl.Series(values[:, k].astype(np.float32)) for k, c in enumerate(COMPONENTS)}
            )
        )
    frame = pl.concat(pieces)
    derived = frame.with_columns(
        *[e for height in HEIGHTS for e in wind_feature_expressions(height=height)]
    )
    bearing = {h: pl.col(f"wind_direction_{h}") * np.pi / 180.0 for h in HEIGHTS}
    return (
        derived.with_columns(
            **{f"wind_dir_sin_{h}": bearing[h].sin() for h in HEIGHTS},
            **{f"wind_dir_cos_{h}": bearing[h].cos() for h in HEIGHTS},
        )
        .with_columns(pl.col(list(WIND_COLUMNS)).cast(pl.Float32))
        .select(rows.columns)
        .sort(*features.KEYS, "ensemble_member")
    )


def check_linear(*, rows: pl.DataFrame, native: pl.DataFrame, cell_of: dict[int, int]) -> float:
    """Return the linear path's largest difference from production's rows; raise above 1e-4."""
    mine = replace_wind(rows=rows, native=native, cell_of=cell_of, method="linear")
    worst = max(float(np.abs(mine[c].to_numpy() - rows[c].to_numpy()).max()) for c in WIND_COLUMNS)
    if worst > LINEAR_TOLERANCE:
        msg = f"the linear path differs from production's rows by {worst:.2e}"
        raise AssertionError(msg)
    return worst


def compare_with_666(*, farm: str, table: pl.DataFrame) -> float:
    """Return arm WC's largest difference from 666's stored summaries; raise above 1e-5."""
    stored = pl.read_parquet(common.FEATURE_DIR / f"{farm}.parquet").join(
        table.select("power_fcst_init_time").unique(), on="power_fcst_init_time", how="semi"
    )
    joined = stored.join(table, on=features.KEYS, how="left", suffix="_745")
    worst = 0.0
    for column in (c for c in stored.columns if c not in features.KEYS):
        a, b = pl.col(column).cast(pl.Float64), pl.col(f"{column}_745").cast(pl.Float64)
        counts = joined.select(
            unpartnered=(a.is_not_null() & b.is_null()).sum(), worst=(a - b).abs().max()
        ).row(0, named=True)
        if counts["unpartnered"]:
            msg = f"{farm} {column}: {counts['unpartnered']} stored cases have no rebuilt partner"
            raise AssertionError(msg)
        worst = max(worst, float(counts["worst"] or 0.0))
    if worst > SUMMARY_TOLERANCE:
        msg = f"{farm}: arm WC differs from experiment 666's summaries by {worst:.2e}"
        raise AssertionError(msg)
    return worst


def main() -> None:  # noqa: PLR0915 - one linear driver
    """Build both arms' summaries for every run, check them, and write one file per farm and arm."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", type=str, default=f"{FIRST_RUN:%Y-%m-%d}")
    parser.add_argument("--init-to", type=str, default=f"{common.LAST_RUN:%Y-%m-%d}")
    args = parser.parse_args()
    first = datetime.fromisoformat(args.init_from).replace(tzinfo=UTC)
    last = datetime.fromisoformat(args.init_to).replace(tzinfo=UTC)
    config = members.settings()
    sites = wind_sites().select("time_series_id", "site")
    metadata = pt.DataFrame(
        pl.read_parquet(
            config.metadata_path, storage_options=typeddict_to_dict(config.storage_options)
        ).filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
    ).set_model(TimeSeriesMetadata)
    cell_of = {int(r["time_series_id"]): int(r["h3_res_5"]) for r in metadata.iter_rows(named=True)}
    cells = sorted(set(cell_of.values()))
    stamp = paths.code_stamp(scripts=SCRIPTS, options=f"from={args.init_from} to={args.init_to}")
    outputs = {
        (arm, row["site"]): paths.wind_features_dir(inputs=arm) / f"{row['site']}.parquet"
        for arm in ("WC", "WS")
        for row in sites.iter_rows(named=True)
    }
    claims = [paths.claim(path=p, stamp=stamp) for p in outputs.values()]
    if not any(claims):
        print("every file exists with a matching stamp; nothing to do", flush=True)
        return
    if not all(claims):
        msg = "some of the arms' files exist and some do not; delete them all to rebuild"
        raise paths.RefuseOverwriteError(msg)
    stored_keys = {
        row["site"]: pl.read_parquet(
            common.FEATURE_DIR / f"{row['site']}.parquet", columns=features.KEYS
        )
        for row in sites.iter_rows(named=True)
    }
    pieces: dict[tuple[str, str], list[pl.DataFrame]] = {key: [] for key in outputs}
    started = time.time()
    linear_worst = 0.0
    init = first
    while init <= last:
        rows = members.build_run(settings=config, metadata=metadata, init=init)
        if rows.height == 0:
            print(f"{init:%Y-%m-%d}: no rows", flush=True)
            init += timedelta(days=1)
            continue
        native = read_components(settings=config, init=init, cells=cells)
        smooth = replace_wind(rows=rows, native=native, cell_of=cell_of, method="pchip")
        if init in LINEAR_CHECK_RUNS:
            linear_worst = max(
                linear_worst, check_linear(rows=rows, native=native, cell_of=cell_of)
            )
            print(f"{init:%Y-%m-%d}: linear path within {linear_worst:.2e}", flush=True)
        for row in sites.iter_rows(named=True):
            series = pl.col("time_series_id") == row["time_series_id"]
            for arm, frame in (("WC", rows), ("WS", smooth)):
                pieces[(arm, row["site"])].append(features.run_features(rows=frame.filter(series)))
        if init.day == 1:
            print(
                f"{init:%Y-%m-%d}: {time.time() - started:.0f} s, host peak "
                f"{fitting.peak_host_gb():.1f} GB",
                flush=True,
            )
        init += timedelta(days=1)
    if not set(LINEAR_CHECK_RUNS) & {
        first + timedelta(days=k) for k in range((last - first).days + 1)
    }:
        print("no linear-path check run lies in the range built", flush=True)
    for (arm, farm), parts in pieces.items():
        table = pl.concat(parts).sort(*features.KEYS)
        keys = stored_keys[farm].filter(
            pl.col("power_fcst_init_time").is_between(
                first + timedelta(hours=common.RUN_TO_PUBLICATION_HOURS),
                last + timedelta(hours=common.RUN_TO_PUBLICATION_HOURS),
            )
        )
        kept = table.join(keys, on=features.KEYS, how="semi")
        if kept.height != keys.height:
            msg = f"{arm} {farm}: {keys.height - kept.height} of experiment 666's cases are missing"
            raise AssertionError(msg)
        if arm == "WC":
            print(
                f"WC {farm}: largest difference from experiment 666's summaries "
                f"{compare_with_666(farm=farm, table=kept):.2e}",
                flush=True,
            )
        out = outputs[(arm, farm)]
        out.parent.mkdir(parents=True, exist_ok=True)
        kept.write_parquet(out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        paths.write_stamp(path=out, stamp=stamp)
        print(f"{arm} {farm}: {kept.height:,} cases written", flush=True)
    print(f"done in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
