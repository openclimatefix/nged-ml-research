"""Experiment 739: the post hoc check that each MVA series reads as demand rather than its mirror.

An MVA meter stores the size of the flow, so its sign cannot be tested. The check tests orientation
instead: whether the stored values rise and fall with demand. It has two votes per month. The winter
vote (November to February) is the correlation with the parent bulk supply point, which is metered
in signed MW. The summer vote (April to September, 10:00 to 14:00 UTC) is the correlation of the
reading's anomaly with the anomaly of the solar farms' mean normalised output, both taken within
year, 14-day block, half-hour, and weekday-or-weekend groups, and reported in three bins of solar
output. The check is calibrated on four signed-MW Primaries, on their mirror, and on a folded copy
with injected solar. Every number it prints is post hoc. The MVA wind farms are printed under their
anonymised labels.
"""

from typing import Final

import polars as pl
from e00739_audit import (
    BOSTON_BSP,
    MVA_PRIMARIES,
    MVA_WIND,
    MW_WIND,
    POWER_PATH,
    SKEGNESS_BSP,
    SOLAR_FARMS,
    SUMMER_MONTHS,
    WINTER_MONTHS,
)
from e00739_report import LABELS

CALIBRATION_PRIMARIES: Final[tuple[int, ...]] = (7, 10, 16, 17)
"""Signed-MW Primaries that do not reverse, used as the known answer."""
FOLD_PRIMARIES: Final[tuple[int, ...]] = (16, 17)
PARENT_BSP: Final[dict[int, int]] = {
    3: BOSTON_BSP,
    14: BOSTON_BSP,
    15: BOSTON_BSP,
    26: BOSTON_BSP,
    16: BOSTON_BSP,
    17: BOSTON_BSP,
    9: SKEGNESS_BSP,
    11: SKEGNESS_BSP,
    24: SKEGNESS_BSP,
    25: SKEGNESS_BSP,
    7: SKEGNESS_BSP,
    10: SKEGNESS_BSP,
}
MIDDAY_HALF_HOURS: Final[tuple[int, int]] = (20, 28)
"""Half-hour indices of 10:00 to 14:00 UTC, both ends included."""
GROUP_COLUMNS: Final[list[str]] = ["year", "block", "half_hour", "weekend"]
SOLAR_BINS: Final[tuple[tuple[float, float, str], ...]] = (
    (0.0, 0.35, "low"),
    (0.35, 0.65, "mid"),
    (0.65, 9.0, "high"),
)
VOTE_FLOOR: Final[float] = 0.2
MIN_SUMMER_ROWS_PER_MONTH: Final[int] = 150
MIRROR_QUANTILE: Final[float] = 0.999
FOLD_STRENGTHS: Final[tuple[float, ...]] = (0.7, 1.5)
"""Injected solar, as a multiple of twice the June noon median, before the absolute value."""
MARSH_LANE: Final[int] = 26


def col(series: int) -> str:
    """Name the wide frame's column for a series."""
    return f"s{series}"


def load() -> pl.DataFrame:
    """Read the series the check needs into one wide frame with calendar columns."""
    ids = [*SOLAR_FARMS, *MVA_PRIMARIES, *CALIBRATION_PRIMARIES, BOSTON_BSP, SKEGNESS_BSP]
    wide = (
        pl.scan_delta(str(POWER_PATH))
        .filter(pl.col("time_series_id").is_in(ids))
        .select("time_series_id", "time", "power")
        .collect()
        .pivot(on="time_series_id", index="time", values="power")
        .sort("time")
    )
    wide = wide.rename({c: f"s{c}" for c in wide.columns if c != "time"})
    scales = {f: float(wide[col(f)].abs().quantile(0.99)) for f in SOLAR_FARMS}  # ty: ignore[invalid-argument-type]
    return wide.with_columns(
        solar=pl.mean_horizontal([pl.col(col(f)) / scales[f] for f in SOLAR_FARMS]),
        month=pl.col("time").dt.truncate("1mo"),
        half_hour=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30,
        block=pl.col("time").dt.ordinal_day() // 14,
        year=pl.col("time").dt.year(),
        weekend=pl.col("time").dt.weekday() >= 6,
    )


def _anomalies(*, frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """Subtract the group means from the reading and from the solar output."""
    return frame.with_columns(
        y=pl.col(column) - pl.col(column).mean().over(GROUP_COLUMNS),
        x=pl.col("solar") - pl.col("solar").mean().over(GROUP_COLUMNS),
    )


def votes(*, frame: pl.DataFrame, column: str, parent: int) -> dict[str, float | int]:
    """Compute the winter and summer votes of one series.

    Args:
        frame: The wide frame from `load`.
        column: The column of the series under test.
        parent: The series id of the signed-MW bulk supply point used by the winter vote.

    Returns:
        The winter median correlation and month counts, the summer correlation overall and per
        solar bin, and the summer month counts voting negative and positive.
    """
    reference = col(parent)
    winter = frame.filter(pl.col("time").dt.month().is_in(list(WINTER_MONTHS))).drop_nulls(
        [column, reference]
    )
    winter_months = (
        winter.group_by("month").agg(r=pl.corr(column, reference)).filter(pl.col("r").is_not_nan())
    )
    summer = _anomalies(
        frame=frame.filter(
            pl.col("time").dt.month().is_in(list(SUMMER_MONTHS)),
            pl.col("half_hour").is_between(*MIDDAY_HALF_HOURS),
        ).drop_nulls([column, "solar"]),
        column=column,
    )
    result: dict[str, float | int] = {
        "winter_median": round(float(winter_months["r"].median()), 2),  # ty: ignore[invalid-argument-type]
        "winter_negative": int((winter_months["r"] < 0).sum()),
        "winter_months": winter_months.height,
        "summer_all": round(float(summer.select(pl.corr("x", "y")).item()), 2),
    }
    for low, high, name in SOLAR_BINS:
        in_bin = _anomalies(
            frame=summer.filter(pl.col("solar").is_between(low, high, closed="left")),
            column=column,
        )
        result[f"summer_{name}"] = round(float(in_bin.select(pl.corr("x", "y")).item()), 2)
    summer_months = (
        summer.group_by("month")
        .agg(r=pl.corr("x", "y"), n=pl.len())
        .filter(pl.col("n") > MIN_SUMMER_ROWS_PER_MONTH)
    )
    result["summer_negative_votes"] = int((summer_months["r"] <= -VOTE_FLOOR).sum())
    result["summer_positive_votes"] = int((summer_months["r"] >= VOTE_FLOOR).sum())
    result["summer_months"] = summer_months.height
    return result


def calibration(*, frame: pl.DataFrame) -> None:
    """Print the votes of signed-MW Primaries, their absolute value, their mirror, and a fold."""
    print("== Calibration on signed-MW Primaries (post hoc) ==")
    for series in CALIBRATION_PRIMARIES:
        column = col(series)
        ceiling = float(frame[column].abs().quantile(MIRROR_QUANTILE))  # ty: ignore[invalid-argument-type]
        for label, expression in (
            ("real", pl.col(column)),
            ("abs", pl.col(column).abs()),
            ("mirror", ceiling - pl.col(column).abs()),
        ):
            copy = frame.with_columns(expression.alias(column))
            print(series, label, votes(frame=copy, column=column, parent=PARENT_BSP[series]))
    for series in FOLD_PRIMARIES:
        column = col(series)
        noon_median = frame.filter(pl.col("time").dt.month() == 6, pl.col("half_hour") == 24)[
            column
        ].median()
        for strength in FOLD_STRENGTHS:
            signed = pl.col(column) - strength * 2 * noon_median * pl.col("solar").clip(0, 1)  # ty: ignore[unsupported-operator]
            reverse_share = (
                frame.filter(
                    pl.col("time").dt.month().is_in(list(SUMMER_MONTHS)),
                    pl.col("half_hour").is_between(*MIDDAY_HALF_HOURS),
                )
                .select((signed < 0).mean())
                .item()
            )
            copy = frame.with_columns(signed.abs().alias(column))
            print(
                series,
                f"fold {strength}, midday reverse share {reverse_share:.2f}",
                votes(frame=copy, column=column, parent=PARENT_BSP[series]),
            )


def mva_primaries(*, frame: pl.DataFrame) -> None:
    """Print the votes of every MVA Primary, and of Marsh Lane in each era."""
    print("== MVA Primaries (post hoc) ==")
    for series in MVA_PRIMARIES:
        print(series, votes(frame=frame, column=col(series), parent=PARENT_BSP[series]))
    for label, keep in (
        ("before 2025-04", pl.col("time") < pl.datetime(2025, 4, 1, time_zone="UTC")),
        ("from 2025-05", pl.col("time") >= pl.datetime(2025, 5, 1, time_zone="UTC")),
    ):
        print(
            f"{MARSH_LANE} {label}",
            votes(frame=frame.filter(keep), column=col(MARSH_LANE), parent=BOSTON_BSP),
        )


def wind_farms() -> None:
    """Print each MVA wind farm's correlation with the MW wind farm, under anonymised labels."""
    print("== MVA wind farms against the MW wind farm (post hoc) ==")
    wide = (
        pl.scan_delta(str(POWER_PATH))
        .filter(pl.col("time_series_id").is_in([MW_WIND, *MVA_WIND]))
        .collect()
        .pivot(on="time_series_id", index="time", values="power")
        .drop_nulls()
    )
    for series in MVA_WIND:
        r = wide.select(pl.corr(str(series), str(MW_WIND))).item()
        print(f"{LABELS[series]}: r {r:+.2f} over {wide.height} shared half-hours")


def main() -> None:
    """Run the calibration and the check on every MVA series."""
    frame = load()
    calibration(frame=frame)
    mva_primaries(frame=frame)
    wind_farms()


if __name__ == "__main__":
    main()
