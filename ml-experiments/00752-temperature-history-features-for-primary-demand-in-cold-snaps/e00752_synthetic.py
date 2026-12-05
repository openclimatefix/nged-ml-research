# ruff: noqa: E501, PT018
"""Experiment 752: synthetic-data checks of the feature code and of the THP donor rule (CPU only).

README. Runs without a GPU and reads no stored table. It checks `e00752_features.columns_from_series`
against a slow, direct implementation of the definitions on a random series with gaps, checks known
answers (a constant series, one cold day among warm days), checks that a series cut after a position
gives bit-identical values at that position, checks that the proxy history of `proxy_history` takes
each half-hour from the freshest run that began before it and falls back to day 2 of the previous
run when a run is missing, and checks the placebo donor rule. Prints `ALL SYNTHETIC CHECKS PASSED`.

Usage: python e00752_synthetic.py
"""

import numpy as np
from e00752_features import (
    COLD_DAY_C,
    DAYS_SINCE_COLD_CAP,
    EWMA_HALF_LIVES_STEPS,
    EWMA_WINDOW,
    HEATING_BASE_C,
    N_GRID,
    N_TH,
    RUN_STEPS,
    STEPS_PER_DAY,
    TH_COLUMNS,
    calendar,
    columns_from_series,
    donor_shifts,
    month_of,
    proxy_history,
    season_year_of,
)


def naive(
    *, h: np.ndarray, c: np.ndarray, day_code: np.ndarray, season_start: np.ndarray, p: int
) -> np.ndarray:
    """Return the 16 columns at one position by looping over the definitions."""
    out = np.full(N_TH, np.nan)

    def window(n: int, at: int) -> np.ndarray:
        return h[max(at + 1 - n, 0) : at + 1]

    def mean(a: np.ndarray) -> float:
        a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else np.nan

    out[0] = h[p] - c[p]
    out[1] = mean((h - c)[max(p - 47, 0) : p + 1])
    out[2] = mean(window(144, p))
    out[3] = mean(window(336, p))
    for col, n in ((4, 144), (5, 336)):
        w = window(n, p)
        w = w[np.isfinite(w)]
        out[col] = np.maximum(HEATING_BASE_C - w, 0.0).sum() / len(w) * n / 48 if len(w) else np.nan
    win = h[max(p + 1 - EWMA_WINDOW, 0) : p + 1]
    age = np.arange(len(win) - 1, -1, -1)
    for j, (_, hl) in enumerate(EWMA_HALF_LIVES_STEPS.items()):
        w = 0.5 ** (age / hl)
        ok = np.isfinite(win)
        out[6 + j] = (w[ok] * win[ok]).sum() / w[ok].sum() if ok.any() else np.nan
    w72 = window(144, p)
    out[10] = np.nanmin(w72) if np.isfinite(w72).any() else np.nan
    out[11] = h[p] - h[p - 48] if p >= 48 else np.nan
    out[12] = mean(window(48, p)) - mean(window(48, p - 48)) if p >= 48 else np.nan
    s = max(int(season_start[p]), 0)
    out[13] = mean((h - c)[s : p + 1])
    days = {}
    for i, d in enumerate(day_code):
        days.setdefault(int(d), []).append(i)
    today = int(day_code[p])
    cold_days = []
    for d, idx in sorted(days.items()):
        v = h[idx]
        v = v[np.isfinite(v)]
        if d < today and len(v) and v.mean() <= COLD_DAY_C:
            cold_days.append(d)
    start_code = int(day_code[s])
    out[14] = min(sum(d >= start_code for d in cold_days), 30)
    out[15] = min(today - max(cold_days), DAYS_SINCE_COLD_CAP) if cold_days else DAYS_SINCE_COLD_CAP
    return out


def check_against_naive() -> None:
    """Compare the vectorised columns with the direct loops on a random series with gaps."""
    rng = np.random.default_rng(0)
    n = 24 * STEPS_PER_DAY * 3 // 2 * 2 + 60 * STEPS_PER_DAY
    h = 8 + 6 * np.sin(np.arange(n) / 48 * 2 * np.pi) + np.cumsum(rng.normal(0, 0.1, n))
    h[rng.random(n) < 0.02] = np.nan
    h[500:560] = np.nan
    c = 7 + 4 * np.sin(np.arange(n) / 48 * 2 * np.pi)
    day_code = 18_000 + np.arange(n) // 48
    season_start = np.full(n, 40 * 48)
    season_start[2500:] = 70 * 48
    p = np.array([0, 5, 47, 48, 100, 700, 1344, 1400, 2300, 2600, n - 1])
    got = columns_from_series(h=h, c=c, day_code=day_code, season_start=season_start, p=p)
    for row, pos in enumerate(p):
        want = naive(h=h, c=c, day_code=day_code, season_start=season_start, p=int(pos))
        bad = ~np.isclose(got[row], want, rtol=1e-9, atol=1e-9, equal_nan=True)
        assert not bad.any(), (
            int(pos),
            [TH_COLUMNS[i] for i in np.flatnonzero(bad)],
            got[row][bad],
            want[bad],
        )
    print("vectorised columns equal the direct implementation at", len(p), "positions")


def check_known_answers() -> None:
    """Check a constant series and the first cold day of a season."""
    n = 40 * STEPS_PER_DAY
    day_code = 18_000 + np.arange(n) // 48
    c = np.full(n, 5.0)
    h = np.full(n, 10.0)
    p = np.array([n - 1])
    row = columns_from_series(
        h=h, c=c, day_code=day_code, season_start=np.zeros(n, dtype=int), p=p
    )[0]
    want = dict(
        zip(
            TH_COLUMNS,
            [
                5.0,
                5.0,
                10.0,
                10.0,
                5.5 * 3,
                5.5 * 7,
                10.0,
                10.0,
                10.0,
                10.0,
                10.0,
                0.0,
                0.0,
                5.0,
                0.0,
                60.0,
            ],
            strict=True,
        )
    )
    for name, v in zip(TH_COLUMNS, row, strict=True):
        assert abs(v - want[name]) < 1e-9, (name, v, want[name])
    h = np.full(n, 10.0)
    h[20 * 48 : 21 * 48] = 1.0  # one cold day, local day 20
    for pos, (count, since) in {
        20 * 48 + 5: (0, 60),
        21 * 48 + 5: (1, 1),
        30 * 48: (1, 10),
    }.items():
        row = columns_from_series(
            h=h, c=c, day_code=day_code, season_start=np.zeros(n, dtype=int), p=np.array([pos])
        )[0]
        assert row[14] == count and row[15] == since, (pos, row[14], row[15], count, since)
    print(
        "constant series and first-cold-day known answers hold: the first cold day reads season_cold_days 0"
    )


def check_no_look_ahead() -> None:
    """Cut a series after a position and require bit-identical values at the position."""
    rng = np.random.default_rng(1)
    n = 90 * STEPS_PER_DAY
    h = 5 + np.cumsum(rng.normal(0, 0.2, n))
    c = np.full(n, 5.0)
    day_code = 18_000 + np.arange(n) // 48
    ss = np.zeros(n, dtype=int)
    p = np.array([2500, 3000, 4000])
    full = columns_from_series(h=h, c=c, day_code=day_code, season_start=ss, p=p)
    for pos, row in zip(p, full, strict=True):
        cut = int(pos) + 1
        short = columns_from_series(
            h=h[:cut], c=c[:cut], day_code=day_code[:cut], season_start=ss[:cut], p=np.array([pos])
        )[0]
        assert np.array_equal(row, short, equal_nan=True), (int(pos), row - short)
    print("columns at a position are bit-identical when every later half-hour is removed")


def check_proxy() -> None:
    """Check the proxy rule on a toy chain of runs with one missing run."""
    origins = np.array([1000, 1048, 1144], dtype=np.int64)  # the run at 1096 is missing
    temp = np.full((3, 1, RUN_STEPS), np.nan, dtype=np.float32)
    for r in range(3):
        temp[r, 0] = 100 * (r + 1) + np.arange(RUN_STEPS)
    proxy = proxy_history(origins=origins, temp=temp)
    assert np.isnan(proxy[0, 1000])  # nothing before the first run covers its own origin
    assert proxy[0, 1001] == 100.0 and proxy[0, 1048] == 100.0 + 47  # run 0's first day
    assert proxy[0, 1049] == 200.0 and proxy[0, 1096] == 200.0 + 47  # run 1's first day
    assert proxy[0, 1097] == 200.0 + 48, "a missing run is filled from day 2 of the previous run"
    assert proxy[0, 1143] == 200.0 + 94 and proxy[0, 1145] == 300.0
    cut = proxy_history(origins=origins, temp=temp, until=1048)
    assert np.array_equal(cut[0, 1001:1049], proxy[0, 1001:1049])
    print("proxy rule holds, including the fill from day 2 of the previous run")


def check_donors() -> None:
    """Check that donors keep the calendar month and the season rule, and are seeded."""
    cal = calendar()
    days = np.unique(cal.day_code[: 2300 * 48])
    own = days[(month_of(code=days) == 1) & (season_year_of(code=days) == 2024)]
    allowed = days[days < days[-400]]
    shifts = donor_shifts(codes=own[:40], allowed=allowed)
    assert np.isfinite(shifts).all(), "every January day has a donor"
    donor = own[:40] + shifts.astype(int)
    assert (month_of(code=donor) == 1).all()
    assert (season_year_of(code=donor) != season_year_of(code=own[:40])).all()
    assert np.array_equal(shifts, donor_shifts(codes=own[:40], allowed=allowed))
    assert not np.array_equal(shifts, donor_shifts(codes=own[:40], allowed=allowed, attempt=1))
    early = days[days < days[0] + 200]
    shifts = donor_shifts(codes=early[-5:], allowed=early)
    ok = np.isfinite(shifts)
    if ok.any():
        assert (np.abs(shifts[ok]) >= 14).all(), (
            "with one season only, a donor is at least 14 days away"
        )
    print(
        "placebo donors keep the month, change the season, and are seeded:",
        int(np.isfinite(shifts).sum()),
        "of 5 late-in-season days have a one-season donor",
    )


if __name__ == "__main__":
    assert N_GRID > 0
    check_against_naive()
    check_known_answers()
    check_no_look_ahead()
    check_proxy()
    check_donors()
    print("ALL SYNTHETIC CHECKS PASSED")
