"""Experiment 799, stage D1: the public-holiday flag of every year from 2001, by rule.

GOV.UK's `bank_holidays.json` starts on 2021-01-01, so the flag that `e00799_world.build_grid` reads
from the file is 0 on every bank holiday before 2021. Step 0 of `K1-P` trains from 2015, so this
module computes the days by rule. The rules for England and Wales are those of experiment 793's
`e00793_sources.bank_holidays_by_rule` (copied, because that folder is not on this branch), and
the Scotland rule is new:

- England and Wales without Easter Monday and without the last Monday of August;
- plus 2 January, moved to the next Monday where it falls at a weekend, and to the next day where
  it then meets New Year's Day (so that, as GOV.UK does, a weekend 1 January and 2 January both
  move);
- plus the first Monday of August;
- plus St Andrew's Day, 30 November, moved to the next Monday where it falls at a weekend;
- plus the one-off Scotland holiday of 2026-06-15.

`bank_holidays` checks the rules against GOV.UK's file for every year the file covers, when a file
is given.
"""

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Final, Literal

import polars as pl
from e00799_settings import SCOTTISH_GROUPS

NationType = Literal["england-and-wales", "scotland"]
FIRST_RULE_YEAR: Final[int] = 2001
LAST_RULE_YEAR: Final[int] = 2030
MIN_BANK_HOLIDAYS_PER_YEAR: Final[int] = 8

SPECIAL_BANK_HOLIDAYS: Final[dict[date, date | None]] = {
    date(2002, 6, 3): None,
    date(2002, 6, 4): date(2002, 5, 27),
    date(2011, 4, 29): None,
    date(2012, 6, 4): date(2012, 5, 28),
    date(2012, 6, 5): None,
    date(2020, 5, 8): date(2020, 5, 4),
    date(2022, 6, 2): date(2022, 5, 30),
    date(2022, 6, 3): None,
    date(2022, 9, 19): None,
    date(2023, 5, 8): None,
}
"""Bank holidays set by proclamation, mapped to the rule-based holiday each replaced (None where
the day was an extra holiday). Scotland observed the same ones."""
SCOTLAND_ONE_OFFS: Final[frozenset[date]] = frozenset({date(2026, 6, 15)})
"""Holidays only Scotland observed: the World Cup bank holiday of 2026-06-15."""


def easter_sunday(*, year: int) -> date:
    """Return Western Easter Sunday by the anonymous Gregorian algorithm.

    Args:
        year: The year.

    Returns:
        Easter Sunday.
    """
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def first_monday(*, year: int, month: int) -> date:
    """Return the first Monday of a month."""
    first = date(year, month, 1)
    return first + timedelta(days=(7 - first.weekday()) % 7)


def last_monday(*, year: int, month: int) -> date:
    """Return the last Monday of a month."""
    following = date(year + month // 12, month % 12 + 1, 1)
    last = following - timedelta(days=1)
    return last - timedelta(days=last.weekday())


def next_monday_if_weekend(*, day: date) -> date:
    """Return the day, or the Monday after it where it falls on a Saturday or a Sunday."""
    return day + timedelta(days=(7 - day.weekday()) % 7) if day.weekday() >= 5 else day


def christmas_pair(*, year: int) -> tuple[date, date]:
    """Return Christmas Day and Boxing Day as holidays, moved off a weekend in the usual way."""
    christmas = date(year, 12, 25)
    if christmas.weekday() == 5:
        return date(year, 12, 27), date(year, 12, 28)
    if christmas.weekday() == 6:
        return date(year, 12, 27), date(year, 12, 26)
    boxing = date(year, 12, 26)
    return christmas, boxing if boxing.weekday() < 5 else date(year, 12, 28)


def england_and_wales_by_rule(*, years: range) -> set[date]:
    """Return the bank holidays of England and Wales, by rule plus the proclaimed changes.

    Args:
        years: The calendar years.

    Returns:
        Every bank holiday in those years.
    """
    holidays: set[date] = set()
    for year in years:
        easter = easter_sunday(year=year)
        holidays |= {
            next_monday_if_weekend(day=date(year, 1, 1)),
            easter - timedelta(days=2),
            easter + timedelta(days=1),
            first_monday(year=year, month=5),
            last_monday(year=year, month=5),
            last_monday(year=year, month=8),
            *christmas_pair(year=year),
        }
    return apply_special_holidays(holidays=holidays, years=years)


def apply_special_holidays(*, holidays: set[date], years: range) -> set[date]:
    """Add the proclaimed one-off holidays of the years, and remove the holidays they replaced.

    Args:
        holidays: The rule-based holidays.
        years: The calendar years.

    Returns:
        The holidays with the proclaimed changes.
    """
    for special, replaced in SPECIAL_BANK_HOLIDAYS.items():
        if special.year in years:
            holidays.add(special)
            if replaced is not None:
                holidays.discard(replaced)
    return holidays


def scotland_by_rule(*, years: range) -> set[date]:
    """Return the bank holidays of Scotland by the rule in the module docstring.

    Args:
        years: The calendar years.

    Returns:
        Every bank holiday in those years.
    """
    holidays: set[date] = set()
    for year in years:
        easter = easter_sunday(year=year)
        new_year = next_monday_if_weekend(day=date(year, 1, 1))
        second = next_monday_if_weekend(day=date(year, 1, 2))
        if second == new_year:
            second += timedelta(days=1)
        holidays |= {
            new_year,
            second,
            easter - timedelta(days=2),
            first_monday(year=year, month=5),
            last_monday(year=year, month=5),
            first_monday(year=year, month=8),
            next_monday_if_weekend(day=date(year, 11, 30)),
            *christmas_pair(year=year),
        }
    holidays = apply_special_holidays(holidays=holidays, years=years)
    return holidays | {day for day in SCOTLAND_ONE_OFFS if day.year in years}


def bank_holidays(*, nation: NationType, path: Path | None = None) -> set[date]:
    """Return the bank holidays from 2001 to 2030, checked against GOV.UK's file where it exists.

    Args:
        nation: The calendar.
        path: GOV.UK's `bank-holidays.json`, or None to skip the check.

    Returns:
        The bank holidays.

    Raises:
        ValueError: If the rules and GOV.UK's file disagree in a year the file covers.
    """
    years = range(FIRST_RULE_YEAR, LAST_RULE_YEAR + 1)
    holidays = (
        england_and_wales_by_rule(years=years)
        if nation == "england-and-wales"
        else (scotland_by_rule(years=years))
    )
    if path is not None and path.exists():
        events = json.loads(path.read_text())[nation]["events"]
        published = {date.fromisoformat(event["date"]) for event in events}
        covered = {day.year for day in published}
        ruled = {day for day in holidays if day.year in covered}
        if ruled != published:
            msg = (
                f"the {nation} bank-holiday rules and GOV.UK disagree: only in the rules "
                f"{sorted(ruled - published)}, only in GOV.UK {sorted(published - ruled)}"
            )
            raise ValueError(msg)
    return holidays


def flag_table(*, days: list[date], series: tuple[str, ...]) -> pl.DataFrame:
    """Return the public-holiday flag of each series on each local date.

    The national series and the English and Welsh groups read the England and Wales calendar, and
    the two Scottish groups read Scotland's.

    Args:
        days: The local dates.
        series: The series ids.

    Returns:
        Columns `series_id`, `local_date`, and `public_holiday_flag` (Float64, 0 or 1).
    """
    england = bank_holidays(nation="england-and-wales")
    scotland = bank_holidays(nation="scotland")
    return pl.DataFrame(
        {
            "series_id": [name for name in series for _ in days],
            "local_date": [day for _ in series for day in days],
            "public_holiday_flag": [
                float(day in (scotland if name in SCOTTISH_GROUPS else england))
                for name in series
                for day in days
            ],
        },
        schema={
            "series_id": pl.String,
            "local_date": pl.Date,
            "public_holiday_flag": pl.Float64,
        },
    )


def with_public_holiday_flag(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Replace the `public_holiday_flag` column of a frame by the rule-based flag.

    Args:
        frame: Rows with `series_id` and `local_date`.

    Returns:
        The rows with the corrected flag, in their original order.
    """
    days = sorted(frame["local_date"].unique().to_list())
    series = tuple(sorted(frame["series_id"].unique().to_list()))
    table = flag_table(days=days, series=series)
    keyed = frame.drop("public_holiday_flag", strict=False).with_row_index("_row")
    return (
        keyed.join(table, on=["series_id", "local_date"], how="left")
        .sort("_row")
        .drop("_row")
        .with_columns(pl.col("public_holiday_flag").fill_null(0.0))
    )
