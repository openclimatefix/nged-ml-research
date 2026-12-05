"""Experiment 772: audit the weather-derived inputs of the GSP network for step-holding.

The audit reads stored input files and writes only `report.txt` and `results.json` under the
experiment's data folder. It fits nothing and uses one CPU core.

**The test is exact equality of neighbouring half-hours.** For each column, a trajectory is the
half-hourly series of one forecast run (one origin), or of the expected-weather
table. A pair is two values 30 minutes apart in one trajectory. A pair is *active* when at least
one of its two values is not zero, which removes the night-time zeros of shortwave radiation and
the dry half-hours of precipitation. The share of active pairs whose float32 values are exactly
equal is near 0 for a series that has been interpolated in time, near 5/6 for a series held flat
over each 3-hour window, and near 11/12 for a hold over each 6-hour window.

**The window test** counts complete 3-hour (6 half-hours) and 6-hour (12 half-hours) windows aligned
to UTC multiples of 3 and 6 hours, among the windows that hold a value that is not zero, and reports
the share whose values are all equal.

**Two controls run first, and the audit stops if either fails.** The positive control holds every
column of the ENS matrix flat over each 3-hour window and must read at least 70% of active pairs
equal. The negative control is a linear ramp and must read 0%.

The inputs are:

- `ens_matrix`: the 14 ENS summary columns (the 7 weather means and the 7 spreads) of the stored
  training matrix of experiment 760's arm R, `inputs/raw/summary/{D1,D6}.npz`, one trajectory per
  origin.
- `ens_matrix_test`: the same columns of the scoring matrix, `inputs/raw_test/summary`.
- `pretrain_matrix`: the same columns of the ERA5 and CAMS pre-training matrix of experiment 564,
  `work/raw_pretrain/{D1,D6}.npz`, one trajectory per pseudo-run origin.
- `expected_ens` and `expected_pretrain`: the 7 weather columns of the expected-weather table,
  rebuilt with the row choice of experiment 560's `raw_table` (the row with the smallest lead for
  each valid time), one trajectory per series.
- `b1_tables`: the thermal-lag and solar-gain columns of experiment 760's
  `inputs/trailing437_nodes/{D1,D6}.parquet`, one trajectory per origin.
- `ens_run_file`: the mean shortwave and mean temperature of the run summary of 2026-12-04, to
  give the corrected reading of experiment 760's "64% unchanged" figure.

Run it with `DATA_PATH_INTERNAL` set and one core:
`OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 uv run --no-sync python
ml-experiments/00772-gsp-network-inputs-step-holding-audit/e00772_audit.py`.
"""

import json
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00772-gsp-network-inputs-step-holding-audit"
OUT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
E760: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00760-gsp-extended-folds-arm-r-family"
E564: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00564-pooled-primary-bsp-gsp-m2-reduced"
SITES: Final[tuple[str, ...]] = ("D1", "D6")
STEP_US: Final[int] = 1_800_000_000
WINDOW_3H_US: Final[int] = 3 * 3_600_000_000
WINDOW_6H_US: Final[int] = 6 * 3_600_000_000
ENS_COLUMNS: Final[tuple[str, ...]] = (
    "mean_shortwave",
    "mean_longwave",
    "mean_temperature_2m",
    "mean_dew_point_temperature_2m",
    "mean_pressure_surface",
    "mean_precipitation",
    "mean_wind_speed_10m",
    "std_shortwave",
    "std_longwave",
    "std_temperature_2m",
    "std_dew_point_temperature_2m",
    "std_pressure_surface",
    "std_precipitation",
    "std_wind_speed_10m",
)
"""Columns 0 to 13 of the 46-column matrix of experiment 397's `feature_names(scheme="summary")`."""
EXPECTED_COLUMNS: Final[tuple[str, ...]] = ENS_COLUMNS[:7]
"""The 7 weather columns of experiment 560's `WEATHER_37`."""
B1_COLUMNS: Final[tuple[str, ...]] = (
    "t_mean_3h",
    "t_mean_6h",
    "t_mean_24h",
    "t_change_3h",
    "t_change_6h",
    "t_min_day",
    "t_max_day",
    "t_cold_snap_days",
    "sw_mean_3h",
    "sw_mean_6h",
    "sw_mean_24h",
    "csi_change_3h",
    "cams_prev_day_mean",
    "cams_prev_day_csi",
)
DAY_CONSTANT: Final[frozenset[str]] = frozenset(
    {"t_min_day", "t_max_day", "t_cold_snap_days", "cams_prev_day_mean", "cams_prev_day_csi"}
)
"""Columns that are constant within a day by design; they do not count towards the verdict."""
NIGHT_FROZEN: Final[frozenset[str]] = frozenset({"sw_mean_24h"})
"""The 24-hour trailing mean of shortwave, which stays at its last value while the sun is down."""
SMOOTH_BELOW: Final[float] = 0.10
STEP_HELD_AT: Final[float] = 0.50
POSITIVE_CONTROL_MIN: Final[float] = 0.70


def pair_shares(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Return the shares of exactly equal neighbouring half-hours of each column.

    Args:
        frame: Rows with `traj` (the trajectory key), `valid_us` (microseconds since the epoch), and
            one float column per entry of `columns`.
        columns: The columns to test.

    Returns:
        For each column: `pairs` (all neighbouring pairs), `active_pairs` (pairs with a value
        that is not zero), `equal_all` (share of all pairs equal), and `equal_active` (share of
        active pairs equal).
    """
    ordered = frame.sort("traj", "valid_us")
    contiguous = (pl.col("valid_us") - pl.col("valid_us").shift(1).over("traj")) == STEP_US
    out: dict[str, dict[str, float]] = {}
    for name in columns:
        value = pl.col(name)
        previous = value.shift(1).over("traj")
        stats = ordered.select(
            pair=contiguous,
            equal=contiguous & (value == previous),
            active=contiguous & ((value != 0) | (previous != 0)),
            equal_active=contiguous & (value == previous) & ((value != 0) | (previous != 0)),
        ).sum()
        pairs, equal, active, equal_active = (int(stats[c][0]) for c in stats.columns)
        out[name] = {
            "pairs": pairs,
            "active_pairs": active,
            "equal_all": equal / pairs if pairs else float("nan"),
            "equal_active": equal_active / active if active else float("nan"),
        }
    return out


def window_shares(
    *, frame: pl.DataFrame, columns: tuple[str, ...], window_us: int
) -> dict[str, dict[str, float]]:
    """Return the share of complete windows, holding a value that is not zero, with equal values.

    Args:
        frame: As for `pair_shares`.
        columns: The columns to test.
        window_us: The window length in microseconds, aligned to multiples of itself.

    Returns:
        For each column: `windows` (complete windows with a value that is not zero) and
        `constant` (share of those windows whose values are all equal).
    """
    size = window_us // STEP_US
    grouped = frame.with_columns(win=pl.col("valid_us") // window_us).group_by("traj", "win")
    stats = grouped.agg(
        pl.len().alias("n"),
        *[pl.col(c).n_unique().alias(f"u_{c}") for c in columns],
        *[(pl.col(c).abs().max() > 0).alias(f"a_{c}") for c in columns],
    ).filter(pl.col("n") == size)
    out: dict[str, dict[str, float]] = {}
    for name in columns:
        live = stats.filter(pl.col(f"a_{name}"))
        constant = int((live[f"u_{name}"] == 1).sum())
        out[name] = {
            "windows": live.height,
            "constant": constant / live.height if live.height else float("nan"),
        }
    return out


def audit(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Return the pair and window shares of each column, merged into one dict per column."""
    pairs = pair_shares(frame=frame, columns=columns)
    w3 = window_shares(frame=frame, columns=columns, window_us=WINDOW_3H_US)
    w6 = window_shares(frame=frame, columns=columns, window_us=WINDOW_6H_US)
    return {
        c: {
            **pairs[c],
            "windows_3h": w3[c]["windows"],
            "constant_3h": w3[c]["constant"],
            "windows_6h": w6[c]["windows"],
            "constant_6h": w6[c]["constant"],
        }
        for c in columns
    }


def matrix_frame(*, path: Path, first_column: int, columns: tuple[str, ...]) -> pl.DataFrame:
    """Return the columns of a stored `x` matrix with the origin and valid time of each row.

    Args:
        path: An `.npz` with `x`, `origin`, and `valid` (microseconds since the epoch).
        first_column: The matrix column of the first name in `columns`.
        columns: The names of consecutive matrix columns.

    Returns:
        A frame with `traj`, `valid_us`, and one float32 column per name.

    Raises:
        ValueError: If a column holds a value that is not finite.
    """
    with np.load(path) as z:
        x = z["x"][:, first_column : first_column + len(columns)]
        frame = pl.DataFrame(
            {"traj": z["origin"], "valid_us": z["valid"]}
            | {name: x[:, i] for i, name in enumerate(columns)}
        )
    for name in columns:
        if not frame[name].is_finite().all():
            msg = f"{path}: column {name} holds a value that is not finite"
            raise ValueError(msg)
    return frame


def expected_frame(*, path: Path, columns: tuple[str, ...]) -> pl.DataFrame:
    """Return the expected-weather table of one series: one row per valid time, smallest lead.

    The row choice follows experiment 560's `raw_table`: sort by valid time and then lead, and keep
    the first row of each valid time.

    Args:
        path: An `.npz` with `x`, `valid`, and `lead`.
        columns: The names of the first matrix columns.

    Returns:
        A frame with `traj` (always 0), `valid_us`, and the columns.
    """
    with np.load(path) as z:
        order = np.lexsort((z["lead"], z["valid"]))
        valid = z["valid"][order]
        keep = np.ones(len(order), dtype=bool)
        keep[1:] = valid[1:] != valid[:-1]
        sel = order[keep]
        x = z["x"][sel][:, : len(columns)]
        valid_us = z["valid"][sel]
    return pl.DataFrame(
        {"traj": np.zeros(len(sel), dtype=np.int64), "valid_us": valid_us}
        | {name: x[:, i] for i, name in enumerate(columns)}
    )


def hold_flat(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    """Return the frame with each column held at the first value of each 3-hour window."""
    return frame.with_columns(
        [
            pl.col(c).sort_by("valid_us").first().over("traj", pl.col("valid_us") // WINDOW_3H_US)
            for c in columns
        ]
    )


def controls(*, frame: pl.DataFrame) -> dict[str, float]:
    """Run the positive and the negative control and return their shares.

    Args:
        frame: A matrix frame of ENS columns.

    Returns:
        `positive` (the lowest share of active pairs equal over the held columns that have
        active pairs) and `negative` (the share for a linear ramp).

    Raises:
        RuntimeError: If the positive control reads under 70% or the negative control is not 0.
    """
    sample = frame.filter(pl.col("traj").is_in(frame["traj"].unique().sort().head(40)))
    held = hold_flat(frame=sample, columns=ENS_COLUMNS)
    positive = pair_shares(frame=held, columns=ENS_COLUMNS)
    low = min(v["equal_active"] for v in positive.values() if v["active_pairs"] > 0)
    ramp = sample.select("traj", "valid_us").with_columns(
        ramp=(pl.col("valid_us") - pl.col("valid_us").min().over("traj")).cast(pl.Float64) + 1.0
    )
    negative = pair_shares(frame=ramp, columns=("ramp",))["ramp"]["equal_active"]
    if low < POSITIVE_CONTROL_MIN or negative != 0.0:
        msg = f"controls failed: held columns read {low:.3f} at lowest, ramp reads {negative}"
        raise RuntimeError(msg)
    return {"positive_lowest": low, "negative": negative}


def verdict(*, table: dict[str, dict[str, float]]) -> str:
    """Return `smooth`, `held over 3 h or more`, `held over 1 h`, or `unresolved`.

    Columns with no active pair (the spread of a single pseudo-run is zero) and the columns that
    are constant within a day by design are skipped.

    Args:
        table: The per-column shares of one input.

    Returns:
        `held over 3 h or more` if any counted column reads at least 70% of active pairs equal,
        `held over 1 h` if one reads 40% to 70% (a hold over each hour gives about 50%),
        `smooth` if every counted column reads under 10%, and `unresolved` otherwise.
    """
    shares = [
        v["equal_active"]
        for c, v in table.items()
        if c not in DAY_CONSTANT | NIGHT_FROZEN and v["active_pairs"] > 0
    ]
    if any(s >= POSITIVE_CONTROL_MIN for s in shares):
        return "held over 3 h or more"
    if any(STEP_HELD_AT - 0.10 <= s < POSITIVE_CONTROL_MIN for s in shares):
        return "held over 1 h"
    if all(s < SMOOTH_BELOW for s in shares):
        return "smooth"
    return "unresolved"


def run_file_frame() -> pl.DataFrame:
    """Return the 2026-12-04 run summary of experiment 760 for the two series, two columns."""
    path = E760 / "inputs" / "ens_summary_nodes" / "init=2026-12-04.parquet"
    return (
        pl.read_parquet(path)
        .select(
            traj=pl.col("time_series_id").cast(pl.Int64),
            valid_us=pl.col("valid_time").dt.epoch("us"),
            mean_shortwave=pl.col("mean_shortwave"),
            mean_temperature_2m=pl.col("mean_temperature_2m"),
        )
        .sort("traj", "valid_us")
    )


def main() -> None:
    """Run the controls, audit every input, and write `report.txt` and `results.json`."""
    OUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {}
    lines: list[str] = []

    def emit(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    first = matrix_frame(
        path=E760 / "inputs" / "raw" / "summary" / "D1.npz", first_column=0, columns=ENS_COLUMNS
    )
    results["controls"] = controls(frame=first)
    emit(f"controls: {results['controls']}")

    inputs: dict[str, list[tuple[str, pl.DataFrame, tuple[str, ...]]]] = {}
    for site in SITES:
        e760 = E760 / "inputs"
        inputs.setdefault("ens_matrix", []).append(
            (
                site,
                matrix_frame(
                    path=e760 / "raw" / "summary" / f"{site}.npz",
                    first_column=0,
                    columns=ENS_COLUMNS,
                ),
                ENS_COLUMNS,
            )
        )
        inputs.setdefault("ens_matrix_test", []).append(
            (
                site,
                matrix_frame(
                    path=e760 / "raw_test" / "summary" / f"{site}.npz",
                    first_column=0,
                    columns=ENS_COLUMNS,
                ),
                ENS_COLUMNS,
            )
        )
        pre = E564 / "work" / "raw_pretrain" / f"{site}.npz"
        inputs.setdefault("pretrain_matrix", []).append(
            (site, matrix_frame(path=pre, first_column=0, columns=ENS_COLUMNS), ENS_COLUMNS)
        )
        inputs.setdefault("expected_ens", []).append(
            (
                site,
                expected_frame(
                    path=e760 / "raw" / "summary" / f"{site}.npz", columns=EXPECTED_COLUMNS
                ),
                EXPECTED_COLUMNS,
            )
        )
        inputs.setdefault("expected_pretrain", []).append(
            (site, expected_frame(path=pre, columns=EXPECTED_COLUMNS), EXPECTED_COLUMNS)
        )
        b1 = (
            pl.read_parquet(e760 / "trailing437_nodes" / f"{site}.parquet")
            .select(pl.col("origin_us").alias("traj"), "valid_us", *B1_COLUMNS)
            .cast(dict.fromkeys(B1_COLUMNS, pl.Float64))
        )
        inputs.setdefault("b1_tables", []).append((site, b1, B1_COLUMNS))

    inputs["ens_run_file"] = [
        ("27_and_28", run_file_frame(), ("mean_shortwave", "mean_temperature_2m"))
    ]
    for name, parts in inputs.items():
        for site, frame, columns in parts:
            table = audit(frame=frame, columns=columns)
            results[f"{name}/{site}"] = {"verdict": verdict(table=table), "columns": table}
            emit(f"\n## {name}, {site}: {verdict(table=table)} ({frame.height:,} rows)")
            emit("column | pairs | active pairs | equal, all | equal, active | const 3h | const 6h")
            for c, v in table.items():
                tag = (
                    " (day-constant by design)"
                    if c in DAY_CONSTANT
                    else " (frozen overnight by design)"
                    if c in NIGHT_FROZEN
                    else ""
                )
                emit(
                    f"{c}{tag} | {v['pairs']:,} | {v['active_pairs']:,} | {v['equal_all']:.1%} | "
                    f"{v['equal_active']:.1%} | {v['constant_3h']:.1%} | {v['constant_6h']:.1%}"
                )
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
