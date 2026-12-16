# ruff: noqa: E402
"""Extend experiment 745's wind case summaries (arms WS and WC) to the run of 2026-12-14.

The extension starts after the run of 2026-10-31, so the release refit has a target and the
bundle's fixtures have December runs.

Experiment 745's builder keeps only the case keys of experiment 666's stored tables, which stop at
2026-10-31, so it cannot extend them. This script follows experiment 785's pattern: it calls the
same functions as experiment 745 (`build_run` of experiment 666, `read_components` and
`replace_wind` of experiment 745, `run_features` of experiment 666) for the new runs, with
experiment 666's `VALID_LIMIT` moved so each run keeps its 15 days, then checks and merges.

- **`--check-overlap`**: rebuilds the runs of 2026-10-17 to 2026-10-31 and compares every column
  with experiment 745's stored rows to 1e-5, for both arms. It raises on any difference.
- **`--build`**: builds the runs of 2026-11-01 to 2026-12-14 into `wind_features_extension/`.
- **`--merge`**: writes `wind_features/<arm>/<farm>.parquet` as the stored rows followed by the
  extension, after checking that the two do not overlap, that no summary is null or NaN, and that
  every run has the same number of cases per farm as its neighbours.

Temperature stays linear in both arms, and only the wind components use PCHIP in arm WS. Nothing
is downloaded: the runs come from the local ECMWF ensemble table.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00745-<slug> OMP_NUM_THREADS=1 \
        .venv/bin/python ml-experiments/00811-*/e00811_extend_inputs.py --check-overlap
"""

import argparse
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00666_wind_features as features  # ty: ignore[import-not-found]
import e00666_wind_members as members  # ty: ignore[import-not-found]
import e00745_wind_inputs as inputs  # ty: ignore[import-not-found]
import e00811_common as paths
import patito as pt
import polars as pl
from contracts.power_schemas import TimeSeriesMetadata
from contracts.typing_utils import typeddict_to_dict
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={
        common: ("VALID_LIMIT", "RUN_TO_PUBLICATION_HOURS"),
        features: ("KEYS", "run_features"),
        members: ("build_run", "settings"),
        inputs: ("read_components", "replace_wind", "check_linear", "LINEAR_CHECK_RUNS"),
    }
)

ARMS: Final[tuple[paths.InputType, ...]] = ("WS", "WC")
OVERLAP_TOLERANCE: Final[float] = 1e-5
"""The summaries are Float32, so 1e-6 would fail on rounding."""
EXTENSION_DIR: Final[Path] = paths.EXTENSION_ROOT / "wind_features_extension"
SCRIPTS: Final[tuple[Path, ...]] = (Path(__file__), paths.CODE_DIR / "e00811_common.py")


class RunBuilder:
    """Builds one run's member rows, native components, and PCHIP-interpolated rows."""

    def __init__(self) -> None:
        """Set experiment 666's valid-time limit and read the settings and the farms' cells."""
        common.VALID_LIMIT = paths.VALID_LIMIT  # ty: ignore[invalid-assignment]
        self.config = members.settings()
        self.sites = wind_sites().select("time_series_id", "site")
        self.metadata = pt.DataFrame(
            pl.read_parquet(
                self.config.metadata_path,
                storage_options=typeddict_to_dict(self.config.storage_options),
            ).filter(pl.col("time_series_id").is_in(self.sites["time_series_id"].to_list()))
        ).set_model(TimeSeriesMetadata)
        self.cell_of = {
            int(r["time_series_id"]): int(r["h3_res_5"])
            for r in self.metadata.iter_rows(named=True)
        }
        self.cells = sorted(set(self.cell_of.values()))

    def run(self, *, init: datetime) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Return the run's linear member rows, native components, and PCHIP member rows."""
        rows = members.build_run(settings=self.config, metadata=self.metadata, init=init)
        if rows.height == 0:
            msg = f"{init:%Y-%m-%d}: the run has no member rows"
            raise ValueError(msg)
        native = inputs.read_components(settings=self.config, init=init, cells=self.cells)
        smooth = inputs.replace_wind(rows=rows, native=native, cell_of=self.cell_of, method="pchip")
        if init in inputs.LINEAR_CHECK_RUNS:
            inputs.check_linear(rows=rows, native=native, cell_of=self.cell_of)
        return rows, native, smooth


def build_rows(
    *, first: datetime, last: datetime
) -> dict[tuple[paths.InputType, str], pl.DataFrame]:
    """Return each (arm, farm)'s case summaries for the daily runs `first` to `last` inclusive.

    Args:
        first: The first 00 UTC run.
        last: The last 00 UTC run.

    Returns:
        One table per arm and farm, sorted on the case keys.
    """
    builder = RunBuilder()
    pieces: dict[tuple[paths.InputType, str], list[pl.DataFrame]] = {
        (arm, row["site"]): [] for arm in ARMS for row in builder.sites.iter_rows(named=True)
    }
    started = time.time()
    init = first
    while init <= last:
        rows, _, smooth = builder.run(init=init)
        for row in builder.sites.iter_rows(named=True):
            series = pl.col("time_series_id") == row["time_series_id"]
            for arm, frame in (("WC", rows), ("WS", smooth)):
                pieces[(arm, row["site"])].append(features.run_features(rows=frame.filter(series)))
        print(f"{init:%Y-%m-%d}: {time.time() - started:.0f} s", flush=True)
        init += timedelta(days=1)
    return {key: pl.concat(parts).sort(*features.KEYS) for key, parts in pieces.items()}


def check_overlap() -> None:
    """Rebuild the runs of 2026-10-17 to 2026-10-31 and compare each column with the stored rows."""
    built = build_rows(first=paths.OVERLAP_FIRST_RUN, last=paths.OVERLAP_LAST_RUN)
    report: dict[str, float] = {}
    for (arm, farm), table in built.items():
        stored = pl.read_parquet(paths.stored_features_dir(inputs=arm) / f"{farm}.parquet")
        stored = stored.join(
            table.select("power_fcst_init_time").unique(), on="power_fcst_init_time", how="semi"
        )
        joined = stored.join(table, on=features.KEYS, how="left", suffix="_new")
        worst = 0.0
        for column in (c for c in stored.columns if c not in features.KEYS):
            a, b = pl.col(column).cast(pl.Float64), pl.col(f"{column}_new").cast(pl.Float64)
            stats = joined.select(
                unpartnered=(a.is_not_null() & b.is_null()).sum(), worst=(a - b).abs().max()
            ).row(0, named=True)
            if stats["unpartnered"]:
                msg = f"{arm} {farm} {column}: {stats['unpartnered']} stored cases have no partner"
                raise AssertionError(msg)
            worst = max(worst, float(stats["worst"] or 0.0))
        if worst > OVERLAP_TOLERANCE:
            msg = f"{arm} {farm}: the rebuilt runs differ from the stored rows by {worst:.2e}"
            raise AssertionError(msg)
        extra = table.join(stored.select(features.KEYS), on=features.KEYS, how="anti").height
        if extra:
            msg = f"{arm} {farm}: {extra} rebuilt cases are not in the stored table"
            raise AssertionError(msg)
        report[f"{arm}/{farm}"] = worst
        print(
            f"{arm} {farm}: largest difference {worst:.2e} on {stored.height:,} cases", flush=True
        )
    out = paths.EXTENSION_ROOT / "overlap_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


def build() -> None:
    """Build the extension runs into `wind_features_extension/`, refusing to overwrite."""
    built = build_rows(first=paths.FIRST_EXTENSION_RUN, last=paths.LAST_RUN)
    stamp = paths.code_stamp(
        scripts=SCRIPTS, options=f"{paths.FIRST_EXTENSION_RUN} {paths.LAST_RUN}"
    )
    for (arm, farm), table in built.items():
        out = EXTENSION_DIR / arm / f"{farm}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not paths.claim(path=out, stamp=stamp):
            continue
        table.write_parquet(out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        paths.write_stamp(path=out, stamp=stamp)
        print(f"{arm} {farm}: {table.height:,} cases written", flush=True)


def check_table(*, arm: str, farm: str, table: pl.DataFrame) -> None:
    """Raise unless the merged table has no null or NaN summaries and an even case count per run."""
    names = [c for c in table.columns if c not in features.KEYS]
    bad = sum(table[c].null_count() + table[c].is_nan().sum() for c in names)
    if bad:
        msg = f"{arm} {farm}: {bad} null or NaN summaries"
        raise AssertionError(msg)
    if table.select(features.KEYS).is_duplicated().any():
        msg = f"{arm} {farm}: duplicate case keys"
        raise AssertionError(msg)
    per_run = table.group_by("power_fcst_init_time").len().sort("power_fcst_init_time")
    tail = per_run.tail(20)["len"]
    if tail.max() != tail.min():
        msg = f"{arm} {farm}: the last 20 runs have {tail.min()} to {tail.max()} cases"
        raise AssertionError(msg)


def merge() -> None:
    """Write the merged tables: experiment 745's stored rows followed by the extension."""
    stamp = paths.code_stamp(scripts=SCRIPTS, options="merge")
    for arm in ARMS:
        for row in wind_sites().iter_rows(named=True):
            farm = row["site"]
            stored = pl.read_parquet(paths.stored_features_dir(inputs=arm) / f"{farm}.parquet")
            extension = pl.read_parquet(EXTENSION_DIR / arm / f"{farm}.parquet")
            last_stored = stored.select(pl.col("power_fcst_init_time").max()).item()
            first_new = extension.select(pl.col("power_fcst_init_time").min()).item()
            if last_stored >= first_new:
                msg = f"{arm} {farm}: the extension overlaps experiment 745's runs"
                raise AssertionError(msg)
            merged = pl.concat([stored, extension.select(stored.columns)]).sort(*features.KEYS)
            check_table(arm=arm, farm=farm, table=merged)
            out = paths.EXTENSION_ROOT / "wind_features" / arm / f"{farm}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            if not paths.claim(path=out, stamp=stamp):
                continue
            merged.write_parquet(out.with_suffix(".tmp"))
            out.with_suffix(".tmp").rename(out)
            paths.write_stamp(path=out, stamp=stamp)
            print(
                f"{arm} {farm}: {merged.height:,} cases to run "
                f"{merged['power_fcst_init_time'].max()}",
                flush=True,
            )


def main() -> None:
    """Run the chosen mode."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-overlap", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.check_overlap:
        check_overlap()
    elif args.build:
        build()
    else:
        merge()


if __name__ == "__main__":
    paths.guarded_main(main)
