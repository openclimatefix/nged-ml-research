"""Shared helper of the experiment 808 scripts."""

from decimal import Decimal


def as_float(value: object) -> float:
    """Return a Polars scalar aggregate as a float, raising if it is not a number.

    Polars types `min`, `max`, `mean`, and `sum` as a union that includes dates and decimals, and
    returns `None` for an empty column. Every column checked here is numeric and non-empty.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        msg = f"expected a number, got {value!r}"
        raise TypeError(msg)
    return float(value)
