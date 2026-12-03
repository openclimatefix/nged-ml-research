"""Experiment 739: print every number the write-up quotes, from the tables `e00739_audit.py` wrote.

Generators are printed under their anonymised labels only, with months counted from each
generator's first reading, so the output can be pasted into a review brief.
"""

import datetime as dt
from typing import Final

import polars as pl
from e00739_audit import (
    EXPERIMENT_DIR,
    GENERATORS_WITH_DATA,
    KNOWN_FLIP_INSTANT,
    KNOWN_FLIP_SERIES,
    MVA_SERIES,
    MW_SERIES,
)

WHOLE_HISTORY_SHARE: Final[float] = 0.75
TESTABLE_SHARE: Final[float] = 0.60
MIN_TESTABLE_MONTHS: Final[int] = 6


def read(name: str) -> pl.DataFrame:
    """Read one of the audit's private tables.

    Args:
        name: The table's name, without the `.parquet` suffix.

    Returns:
        The table.
    """
    return pl.read_parquet(EXPERIMENT_DIR / f"{name}.parquet")


LABELS: Final[dict[int, str]] = dict(read("generator_labels").iter_rows())


def name(series_id: int) -> str:
    """Return the printable name of a series: its id for a substation, its label for a generator.

    Args:
        series_id: The `time_series_id`.

    Returns:
        The printable name.
    """
    return LABELS.get(series_id, f"series {series_id}")


def is_generator(series_id: int) -> bool:
    """Return whether a series is one of the anonymised customer meters.

    Args:
        series_id: The `time_series_id`.

    Returns:
        True for a customer meter.
    """
    return series_id in GENERATORS_WITH_DATA


def monthly_judgement(*, monthly: pl.DataFrame) -> pl.DataFrame:
    """Sum the votes per series and month, and judge each series over its whole history.

    Args:
        monthly: The `monthly_tests` table.

    Returns:
        One row per MW series: `series_id`, `testable_months`, `expected_months`, `wrong_months`,
        `expected_share`, `wrong_share`, and `judgement`.
    """
    per_month = (
        monthly.filter(pl.col("vote") != 0)
        .group_by("series_id", "month")
        .agg(net=pl.col("vote").sum())
    )
    summary = per_month.group_by("series_id").agg(
        testable_months=pl.len(),
        expected_months=(pl.col("net") > 0).sum(),
        wrong_months=(pl.col("net") < 0).sum(),
    )
    summary = (
        pl.DataFrame({"series_id": list(MW_SERIES)}, schema={"series_id": pl.Int32})
        .join(
            summary.cast({"series_id": pl.Int32}), on="series_id", how="left", maintain_order="left"
        )
        .fill_null(0)
        .with_columns(
            expected_share=pl.col("expected_months") / pl.col("testable_months"),
            wrong_share=pl.col("wrong_months") / pl.col("testable_months"),
        )
    )
    return summary.with_columns(
        judgement=pl.when(pl.col("testable_months") == 0)
        .then(pl.lit("untestable by reference"))
        .when(pl.col("wrong_share") >= WHOLE_HISTORY_SHARE)
        .then(pl.lit("flipped over its whole history"))
        .when(
            (pl.col("testable_months") < MIN_TESTABLE_MONTHS)
            | (pl.col("expected_share").fill_nan(0.0) < TESTABLE_SHARE)
        )
        .then(pl.lit("untestable by reference"))
        .otherwise(pl.lit("consistent"))
    )


def wrong_months(*, monthly: pl.DataFrame, series_id: int) -> list[str]:
    """List the months whose votes sum to the wrong sign, generators counted from their start.

    Args:
        monthly: The `monthly_tests` table.
        series_id: The series.

    Returns:
        One string per wrong month.
    """
    own = monthly.filter((pl.col("series_id") == series_id) & (pl.col("vote") != 0))
    if own.height == 0:
        return []
    first: dt.datetime = monthly.filter(pl.col("series_id") == series_id)["month"].min()  # ty: ignore[invalid-assignment]
    per_month = (
        own.group_by("month").agg(net=pl.col("vote").sum(), tests=pl.col("test")).sort("month")
    )
    out = []
    for row in per_month.filter(pl.col("net") < 0).iter_rows(named=True):
        month: dt.datetime = row["month"]
        when = (
            f"month {(month.year - first.year) * 12 + month.month - first.month + 1}"
            if is_generator(series_id)
            else month.strftime("%Y-%m")
        )
        out.append(f"{when} ({','.join(sorted(set(row['tests'])))})")
    return out


def print_monthly(*, monthly: pl.DataFrame) -> None:
    """Print the whole-history judgement of every MW series and its wrong months."""
    judged = monthly_judgement(monthly=monthly)
    print("\n== Whole-history judgement from the voting monthly reference tests ==")
    for row in judged.iter_rows(named=True):
        series = row["series_id"]
        print(
            f"{name(series):>10}: testable {row['testable_months']:>3}, expected "
            f"{row['expected_months']:>3}, wrong {row['wrong_months']:>3} "
            f"({row['wrong_share']:.2f}) -> {row['judgement']}"
        )
        months = wrong_months(monthly=monthly, series_id=series)
        if months:
            print(f"{'':>12}wrong months: {'; '.join(months)}")
    print("\n== Tests that voted, per series (share of voting months with the expected sign) ==")
    voting = (
        monthly.filter(pl.col("vote") != 0)
        .group_by("series_id", "test")
        .agg(months=pl.len(), expected=(pl.col("vote") > 0).mean())
        .sort("series_id", "test")
    )
    abstaining = (
        monthly.group_by("series_id", "test")
        .agg(months=pl.len(), abstain=(pl.col("vote") == 0).mean())
        .sort("series_id", "test")
    )
    for row in abstaining.iter_rows(named=True):
        match = voting.filter(
            (pl.col("series_id") == row["series_id"]) & (pl.col("test") == row["test"])
        )
        share = match["expected"][0] if match.height else float("nan")
        print(
            f"{name(row['series_id']):>10} {row['test']:>8}: {row['months']:>3} months, "
            f"abstains {row['abstain']:.2f}, expected sign in {share:.2f} of voting months"
        )


def print_series_28(*, monthly: pl.DataFrame) -> None:
    """Print the positive control's monthly evidence before the known flip."""
    before = monthly.filter(
        (pl.col("series_id") == KNOWN_FLIP_SERIES)
        & (pl.col("month") < KNOWN_FLIP_INSTANT.replace(day=1, hour=0, minute=0))
        & (pl.col("vote") != 0)
    )
    per_month = before.group_by("month").agg(net=pl.col("vote").sum())
    print("\n== Positive control: series 28 before 2026-11 ==")
    print(
        f"voting months {per_month.height}, wrong-sign months {(per_month['net'] < 0).sum()} "
        f"({(per_month['net'] < 0).mean():.3f})"
    )
    for test in ("D", "S", "H"):
        rows = monthly.filter((pl.col("series_id") == KNOWN_FLIP_SERIES) & (pl.col("test") == test))
        pre = rows.filter(pl.col("month") < dt.datetime(2026, 11, 1, tzinfo=dt.UTC))
        print(
            f"  {test}: {pre.height} months before 2026-11, median statistic "
            f"{pre['statistic'].median():.3f}, wrong-sign share {(~pre['agrees']).mean():.3f}"
        )


def print_events(*, events: pl.DataFrame) -> None:
    """Print every flagged event with its instant, readings, and outcome."""
    print("\n== Step detector events ==")
    if events.height == 0:
        print("none")
        return
    print(events.group_by("outcome").len().sort("outcome"))
    for row in events.sort("series_id", "peak_day").iter_rows(named=True):
        series = row["series_id"]
        generator = is_generator(series)
        when = "(date withheld)" if generator else row["peak_day"].strftime("%Y-%m-%d")
        instant = (
            "(withheld)"
            if generator
            else ("none" if row["instant"] is None else row["instant"].strftime("%Y-%m-%d %H:%M"))
        )
        readings = (
            "n/a"
            if row["reading_before"] is None
            else (
                "(normalised withheld)"
                if generator
                else f"{row['reading_before']:.1f} -> {row['reading_after']:.1f}"
            )
        )
        tests = "; ".join(
            f"{t['test']} {t['statistic'] or float('nan'):+.2f}/{t['vote']} -> "
            f"{t['statistic_after'] or float('nan'):+.2f}/{t['vote_after']}"
            for t in row["tests_either_side"]
        )
        print(
            f"{name(series):>10} day {when} ratio {row['peak_ratio']:.1f} instant {instant} "
            f"readings {readings}: {row['outcome']} (wrong side {row['wrong_side']}) | {tests}"
        )


def print_edges(*, edges: pl.DataFrame) -> None:
    """Print the first-week and cut-over window tests that voted the wrong sign."""
    print("\n== Edge windows: tests voting the wrong sign ==")
    wrong = edges.filter(pl.col("vote") < 0).sort("series_id", "window", "test")
    for row in wrong.iter_rows(named=True):
        print(
            f"{name(row['series_id']):>10} {row['window']:>16} {row['test']:>8} "
            f"{row['statistic']:+.3f}"
        )
    voted = edges.filter(pl.col("vote") != 0)
    summary = voted.group_by("window").agg(
        series=pl.col("series_id").n_unique(), wrong=(pl.col("vote") < 0).sum(), votes=pl.len()
    )
    print(summary.sort("window"))
    no_vote = sorted(
        set(MW_SERIES) - set(voted.filter(pl.col("window") == "first_week")["series_id"].to_list())
    )
    print("first week with no voting test:", [name(s) for s in no_vote])
    levels = edges.filter(pl.col("window") == "first_week").unique("series_id").sort("series_id")
    print("first-week level ratios (first week over next four weeks, mean absolute reading):")
    for row in levels.iter_rows(named=True):
        ratio = row["level_ratio"]
        flag = "" if ratio is not None and 0.5 <= ratio <= 2.0 else "  <-- outside 0.5 to 2"
        print(f"{name(row['series_id']):>10}: {ratio}{flag}")


def print_injections(*, injections: pl.DataFrame) -> None:
    """Print the share of injected flips the whole rule found, per series."""
    print("\n== Power check: injected flips found (flagged and confirmed, wrong side before) ==")
    per_series = (
        injections.group_by("series_id")
        .agg(
            flagged=pl.col("flagged").sum(),
            found=pl.col("found").sum(),
            rejected=(pl.col("outcome") == "rejected").sum(),
            unconfirmed=(pl.col("outcome") == "unconfirmed").sum(),
            n=pl.len(),
        )
        .sort("series_id")
    )
    for row in per_series.iter_rows(named=True):
        print(
            f"{name(row['series_id']):>10}: flagged {row['flagged']}/{row['n']}, "
            f"found {row['found']}/{row['n']} (rejected {row['rejected']}, "
            f"unconfirmed {row['unconfirmed']})"
        )


def print_mva(*, shifts: pl.DataFrame, negatives: pl.DataFrame) -> None:
    """Print the persistent MVA level shifts, grouped into episodes, and the negative readings."""
    print("\n== MVA level shifts ==")
    for series in MVA_SERIES:
        own = shifts.filter(pl.col("series_id") == series).sort("day")
        persistent = own.filter("persistent")
        flagged = own.filter("flagged")
        episodes = (
            persistent.with_columns(
                episode=(pl.col("day").diff() > pl.duration(days=3))
                .fill_null(value=False)
                .cum_sum()
            )
            .group_by("episode", maintain_order=True)
            .agg(
                first=pl.col("day").min(),
                last=pl.col("day").max(),
                peak_shift=pl.col("shift").sort_by((pl.col("shift").log()).abs()).last(),
                long_shift=pl.col("long_shift").sort_by((pl.col("shift").log()).abs()).last(),
            )
        )
        print(
            f"{name(series):>10}: {own.height} days tested, {flagged.height} flagged (28-day), "
            f"{persistent.height} persistent, {episodes.height} episodes"
        )
        for row in episodes.iter_rows(named=True):
            span = (
                "(dates withheld)"
                if is_generator(series)
                else f"{row['first']:%Y-%m-%d} to {row['last']:%Y-%m-%d}"
            )
            print(
                f"{'':>12}{span}: 28-day shift {row['peak_shift']:.2f}, "
                f"90-day shift {row['long_shift']:.2f}"
            )
    print(negatives.with_columns(pl.col("series_id").map_elements(name, return_dtype=pl.String)))


def main() -> None:
    """Print the report."""
    monthly = read("monthly_tests")
    print_series_28(monthly=monthly)
    print_monthly(monthly=monthly)
    print_events(events=read("step_events"))
    print_edges(edges=read("edge_windows"))
    print_injections(injections=read("injections"))
    print_mva(shifts=read("mva_shifts"), negatives=read("mva_negatives"))


if __name__ == "__main__":
    main()
