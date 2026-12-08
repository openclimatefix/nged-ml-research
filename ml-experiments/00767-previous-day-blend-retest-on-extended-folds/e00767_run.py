"""Experiment 767: re-test the previous-day blend on experiment 760's development folds (CPU).

Reads the stored forecasts of arm R (10 seeds, experiment 760) at series 28 and 27 for origin
months 2024-11 to 2026-06, applies experiment 762's test 4 recipe unchanged (`e00762_core`:
`partner_rows`, `fit_u`, `u_at`, `blend_previous`), and writes per-row forecasts and per-month
score tables. Every weight of month m is fitted on rows whose valid time is before 05:30 UTC on the
first origin day of month m.

**The sealed block is out of reach.** `DEV_MONTHS` stops at 2026-06, `read_month` refuses any other
month, and every frame is cut to valid times before `VALID_END` the moment it is read. The truth
file holds later readings, and `load_truth` cuts it first.

Usage (needs experiment 761 and 762 folders on PYTHONPATH):
    python e00767_run.py [--months 2025-11 2025-12] [--out DIR]

Exit codes: 0 success, 3 a gate failed.
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00761_core as base  # ty: ignore[unresolved-import]
import e00762_core as core  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00767-previous-day-blend-retest-on-extended-folds"
SOURCE: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00760-gsp-extended-folds-arm-r-family"
PREDS: Final[Path] = SOURCE / "arm_R" / "work" / "gsp" / "seed_preds13" / "K_LG35_B1"
TRUTH: Final[Path] = SOURCE / "scores" / "truth.parquet"
OUT_DEFAULT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
SERIES: Final[tuple[int, ...]] = (28, 27)
SEEDS: Final[tuple[int, ...]] = tuple(range(10))
DEV_MONTHS: Final[tuple[str, ...]] = (
    "2024-11", "2024-12", "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
    "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01", "2026-02",
    "2026-03", "2026-04", "2026-05", "2026-06",
)  # fmt: skip
VALID_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
VALID_END_US: Final[int] = int(VALID_END.timestamp()) * 1_000_000
STAMP_SHIFT_HOURS: Final[int] = 3
"""Stored origins are 09:00 UTC; the 12:00 UTC stamp is three hours later."""
D1_WINDOW_H: Final[tuple[float, float]] = (168.0, 336.0)
"""Lead days 7 to 13 (the counted contrast)."""
N_BOOT: Final[int] = 20_000
BOOT_SEED: Final[int] = 20261205
GATE_EXIT: Final[int] = 3
NO_BLEND_BELOW_H: Final[float] = 60.0
"""Below the centre of lead day 2 the interpolated weight is exactly 0."""
MIN_SCORED_SHARE: Final[float] = 0.9
"""The least share of a series-month's window rows that must hold a cleaned reading."""
CHECK_MONTHS: Final[tuple[str, ...]] = ("2025-06", "2026-06")
"""The origin months at which the perturbation check runs."""
POWER_DAYS: Final[int] = 10
"""How many days before the cutoff the power control of the perturbation check corrupts."""


class GateError(RuntimeError):
    """A gate failed, or a file outside the development rows was asked for."""


def read_month(*, month: str) -> tuple[pl.DataFrame, np.ndarray]:
    """Read the 10 seeds of one development month, stamped 12:00 UTC, valid times before July 2026.

    Args:
        month: The origin month.

    Returns:
        The keys (sorted by series, origin, valid time) and the seeds, shape (10, rows, 13).

    Raises:
        GateError: If the month is not a development month, the seeds' keys differ, or a quantile
            is not finite.
    """
    if month not in DEV_MONTHS:
        msg = f"month {month} is not a development month"
        raise GateError(msg)
    keys: pl.DataFrame | None = None
    stack = []
    for seed in SEEDS:
        frame = (
            pl.read_parquet(PREDS / f"{month}_s{seed}.parquet")
            .with_columns(
                pl.col("time_series_id").cast(pl.Int32),
                stamp=pl.col("power_fcst_init_time") + pl.duration(hours=STAMP_SHIFT_HOURS),
            )
            .filter(pl.col("valid_time") >= pl.col("stamp"))
            .filter(pl.col("valid_time") < VALID_END)
            .filter(pl.col("time_series_id").is_in(SERIES))
            .with_columns(power_fcst_init_time=pl.col("stamp"))
            .sort(KEYS)
        )
        if keys is None:
            keys = frame.select(KEYS)
        elif not keys.equals(frame.select(KEYS)):
            msg = f"{month} seed {seed}: the keys differ from seed 0"
            raise GateError(msg)
        stack.append(frame.select(list(base.COLUMNS)).to_numpy().astype(np.float32))
    if keys is None:
        msg = "no seed"
        raise GateError(msg)
    array = np.stack(stack)
    if not np.isfinite(array).all():
        msg = f"{month}: a quantile is not finite"
        raise GateError(msg)
    return keys, array


def load_truth() -> pl.DataFrame:
    """Return the cleaned readings of series 28 and 27 with valid times before July 2026."""
    return (
        pl.scan_parquet(TRUTH)
        .filter(pl.col("valid_time") < VALID_END)
        .filter(pl.col("time_series_id").cast(pl.Int32).is_in(SERIES))
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
        .collect()
    )


def average(*, stack: np.ndarray) -> np.ndarray:
    """Return the sorted per-quantile mean over the seeds, in float32."""
    return np.sort(stack.mean(axis=0, dtype=np.float64), axis=1).astype(np.float32)


class SeriesMonth:
    """The rows of one series in one origin month: the forecast, the reading, and the leads."""

    def __init__(
        self, *, series: int, keys: pl.DataFrame, q: np.ndarray, truth: pl.DataFrame
    ) -> None:
        """Slice one series out of a month and attach the readings.

        Args:
            series: The series.
            keys: The month's keys, all series.
            q: The 10-seed average on those keys, shape (rows, 13).
            truth: The cleaned readings.
        """
        rows = np.flatnonzero((keys["time_series_id"] == series).to_numpy())
        sub = keys[rows]
        self.series = series
        self.origin_us = sub["power_fcst_init_time"].dt.epoch("us").to_numpy()
        self.valid_us = sub["valid_time"].dt.epoch("us").to_numpy()
        self.q = q[rows]
        self.lead_h = core.lead_hours(origin_us=self.origin_us, valid_us=self.valid_us)
        joined = sub.select("time_series_id", "valid_time").join(
            truth,
            on=["time_series_id", "valid_time"],
            how="left",
            maintain_order="left",
            validate="m:1",
        )
        self.y = joined["observed"].fill_null(float("nan")).to_numpy()
        self.scored = (self.lead_h < 14 * 24) & np.isfinite(self.y)
        self.cutoff_us = int(self.origin_us.min()) - core.ORIGIN_TO_CUT_US
        first = datetime.fromtimestamp(int(self.origin_us.min()) // 1_000_000, tz=UTC)
        expected = first.replace(day=1, hour=12, minute=0) - timedelta(hours=6.5)
        if self.cutoff_us != int(expected.timestamp()) * 1_000_000 or first.day != 1:
            msg = f"series {series}: the cutoff is not 05:30 UTC on the first origin day"
            raise GateError(msg)
        windows = np.unique(self.origin_us)
        closed = windows[windows + 14 * core.DAY_US <= VALID_END_US]
        counts = {
            int(o): int(((self.origin_us == o) & (self.lead_h < 14 * 24)).sum()) for o in closed
        }
        self.short_windows = [o for o, c in counts.items() if c != base.WINDOW]
        self.dropped = int(((self.lead_h < 14 * 24) & ~np.isfinite(self.y)).sum())


class Walker:
    """The walk-forward state of one series: earlier months' rows and the carried windows."""

    def __init__(self) -> None:
        """Start with no history."""
        self.history: list[dict[str, np.ndarray]] = []
        self.carry: core.Carry | None = None
        self.carry_blend: core.Carry | None = None

    def fit(self, *, cutoff_us: int) -> np.ndarray:
        """Return the 14 lead-day weights fitted on rows with a valid time before the cutoff."""
        h = self.history
        if not h:
            return np.zeros(core.N_LEAD_DAYS)
        return core.fit_u(
            q=np.concatenate([x["q"] for x in h]).astype(np.float64),
            partner=np.concatenate([x["partner"] for x in h]).astype(np.float64),
            has=np.concatenate([x["has"] for x in h]),
            y=np.concatenate([x["y"] for x in h]),
            lead_h=np.concatenate([x["lead"] for x in h]),
            valid_us=np.concatenate([x["valid"] for x in h]),
            cutoff_us=cutoff_us,
        )

    def step(self, *, sm: SeriesMonth, u_override: np.ndarray | None = None) -> dict[str, Any]:
        """Blend one month with the weights fitted on earlier months, then add it to the history.

        Args:
            sm: The series' month.
            u_override: Weights to use instead of the fitted ones (only the perturbation check).

        Returns:
            The weights, the partner flag, the blended quantiles, the blended partner quantiles
            and flag, and the partner quantiles.
        """
        partner, has = core.partner_rows(
            origin_us=sm.origin_us, valid_us=sm.valid_us, q=sm.q, carry=self.carry
        )
        u = self.fit(cutoff_us=sm.cutoff_us) if u_override is None else u_override
        blend = core.blend_previous(
            q=sm.q, partner=partner, has=has, u_row=core.u_at(lead_h=sm.lead_h, u=u)
        )
        partner_b, has_b = core.partner_rows(
            origin_us=sm.origin_us, valid_us=sm.valid_us, q=blend, carry=self.carry_blend
        )
        keep = sm.scored
        self.history.append(
            {
                "q": sm.q[keep], "partner": partner[keep].astype(np.float32), "has": has[keep],
                "y": sm.y[keep], "lead": sm.lead_h[keep], "valid": sm.valid_us[keep],
            }
        )  # fmt: skip
        self.carry = core.last_window(origin_us=sm.origin_us, valid_us=sm.valid_us, q=sm.q)
        self.carry_blend = core.last_window(origin_us=sm.origin_us, valid_us=sm.valid_us, q=blend)
        return {
            "u": u, "has": has, "blend": blend, "partner": partner,
            "partner_b": partner_b, "has_b": has_b,
        }  # fmt: skip


def band_masks(*, lead_h: np.ndarray, has: np.ndarray) -> dict[str, np.ndarray]:
    """Return the row masks of the four reporting bands, D1, D1 without the partner filter, and all.

    D1 is lead days 7 to 13 on the rows that have a previous-day partner (experiment 762's rows).
    """
    out = {
        name: core.window_mask(lead_h=lead_h, window=window)
        for name, window in zip(core.BAND_NAMES, core.BANDS_H, strict=True)
    }
    out["D1_all"] = core.window_mask(lead_h=lead_h, window=D1_WINDOW_H)
    out["D1"] = out["D1_all"] & has
    out["all"] = np.ones(len(lead_h), dtype=bool)
    return out


def median_change(*, q: np.ndarray, partner: np.ndarray, has: np.ndarray) -> np.ndarray:
    """Return the absolute change of the median from the previous issue, NaN where none exists."""
    change = np.abs(q[:, base.Q50] - partner[:, base.Q50]) * 100
    return np.where(has, change, np.nan)


def month_records(*, month: str, sm: SeriesMonth, out: dict[str, Any]) -> list[dict[str, Any]]:
    """Return per-band sums of the scores of arm R and the blend for one series-month."""
    keep = sm.scored
    scores = {
        "R": base.row_scores(q=sm.q[keep].astype(np.float64), y=sm.y[keep]),
        "B": base.row_scores(q=out["blend"][keep].astype(np.float64), y=sm.y[keep]),
    }
    masks = band_masks(lead_h=sm.lead_h[keep], has=out["has"][keep])
    change = {
        "R": median_change(q=sm.q[keep], partner=out["partner"][keep], has=out["has"][keep]),
        "B": median_change(
            q=out["blend"][keep], partner=out["partner_b"][keep], has=out["has_b"][keep]
        ),
    }
    records = []
    for band, mask in masks.items():
        n = int(mask.sum())
        record: dict[str, Any] = {"month": month, "series": sm.series, "band": band, "n": n}
        for arm in ("R", "B"):
            for name, values in scores[arm].items():
                record[f"{name}_{arm}"] = float(values[mask].sum())
            finite = mask & np.isfinite(change[arm])
            record[f"change_n_{arm}"] = int(finite.sum())
            record[f"change_{arm}"] = float(change[arm][finite].sum())
        records.append(record)
    return records


def row_frame(*, month: str, sm: SeriesMonth, out: dict[str, Any]) -> pl.DataFrame:
    """Return the scored rows with arm R's and the blend's 13 quantiles, for the figures."""
    k = sm.scored
    columns: dict[str, Any] = {
        "month": [month] * int(k.sum()),
        "time_series_id": np.full(int(k.sum()), sm.series, dtype=np.int32),
        "power_fcst_init_time": sm.origin_us[k],
        "valid_time": sm.valid_us[k],
        "lead_h": sm.lead_h[k].astype(np.float32),
        "y": sm.y[k].astype(np.float32),
        "has_partner": out["has"][k],
        "change_R": median_change(q=sm.q[k], partner=out["partner"][k], has=out["has"][k]),
        "change_B": median_change(
            q=out["blend"][k], partner=out["partner_b"][k], has=out["has_b"][k]
        ),
    }
    for i, name in enumerate(base.COLUMNS):
        columns[f"R_{name}"] = sm.q[k, i]
        columns[f"B_{name}"] = out["blend"][k, i].astype(np.float32)
    return pl.DataFrame(columns).with_columns(
        pl.col("power_fcst_init_time").cast(pl.Datetime("us", "UTC")),
        pl.col("valid_time").cast(pl.Datetime("us", "UTC")),
    )


def perturbation_check(
    *, data: dict[str, dict[str, SeriesMonth]], series: int, last: str
) -> dict[str, Any]:
    """Corrupt all readings and forecasts after a month's cutoff and require identical weights.

    Runs the walk-forward fit again with every reading and forecast at or after the last month's
    cutoff replaced by noise: the weights of the last month must be bit-identical. A power control
    corrupts the 10 days before the cutoff instead and must change the weights.

    Args:
        data: The series-months, keyed by month then by series name.
        series: The series to check.
        last: The origin month at which the check runs (months after it are not walked).

    Returns:
        The check's record.
    """
    months = list(data)[: list(data).index(last) + 1]
    cutoff = data[last][str(series)].cutoff_us
    rng = np.random.default_rng(BOOT_SEED)

    def weights(*, lo_us: int | None, hi_us: int | None) -> np.ndarray:
        walker = Walker()
        u = np.zeros(core.N_LEAD_DAYS)
        for month in months:
            sm = data[month][str(series)]
            q, y = sm.q.copy(), sm.y.copy()
            if lo_us is not None:
                bad = (sm.valid_us >= lo_us) & (sm.valid_us < (hi_us or 1 << 62))
                q[bad] = np.sort(rng.uniform(-1, 2, size=(int(bad.sum()), 13)), axis=1)
                y[bad] = rng.uniform(-1, 2, size=int(bad.sum()))
            clone = SeriesMonth.__new__(SeriesMonth)
            clone.__dict__.update(sm.__dict__)
            clone.q, clone.y = q, y
            clone.scored = (clone.lead_h < 14 * 24) & np.isfinite(y)
            result = walker.step(sm=clone)
            u = result["u"]
        return u

    reference = weights(lo_us=None, hi_us=None)
    after = weights(lo_us=cutoff, hi_us=None)
    power = weights(lo_us=cutoff - POWER_DAYS * core.DAY_US, hi_us=cutoff)
    narrow = weights(lo_us=cutoff - core.DAY_US, hi_us=cutoff)
    return {
        "series": series,
        "month": last,
        "identical_after_cutoff": bool(np.array_equal(reference, after)),
        "power_control_changes": bool(not np.array_equal(reference, power)),
        "narrow_power_control_changes": bool(not np.array_equal(reference, narrow)),
    }


def check_months(*, months: tuple[str, ...]) -> None:
    """Raise `GateError` unless the months are a contiguous slice of the development months."""
    start = DEV_MONTHS.index(months[0]) if months[0] in DEV_MONTHS else -1
    if start < 0 or DEV_MONTHS[start : start + len(months)] != months:
        msg = f"months must be contiguous development months, got {months}"
        raise GateError(msg)


def run(*, months: tuple[str, ...], out_dir: Path) -> dict[str, Any]:
    """Walk forward over the months, writing tables and rows, and return the gate record."""
    check_months(months=months)
    truth = load_truth()
    if truth.filter(pl.col("valid_time") >= VALID_END).height:
        msg = "a reading at or after the end of the development rows was loaded"
        raise GateError(msg)
    walkers = {s: Walker() for s in SERIES}
    data: dict[str, dict[str, SeriesMonth]] = {}
    records: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    frames: list[pl.DataFrame] = []
    gates: dict[str, Any] = {
        "dropped": {},
        "truth_mean": {},
        "scored_share": {},
        "blend_equals_below_60h": True,
        "short_windows": [],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for month in months:
        keys, stack = read_month(month=month)
        q_avg = average(stack=stack)
        del stack
        data[month] = {}
        for series in SERIES:
            sm = SeriesMonth(series=series, keys=keys, q=q_avg, truth=truth)
            data[month][str(series)] = sm
            out = walkers[series].step(sm=sm)
            below = sm.scored & (sm.lead_h < NO_BLEND_BELOW_H)
            if not np.array_equal(out["blend"][below], sm.q[below]):
                gates["blend_equals_below_60h"] = False
            gates["dropped"][f"{month}_{series}"] = sm.dropped
            gates["truth_mean"][f"{month}_{series}"] = float(np.nanmean(sm.y[sm.scored]))
            in_window = sm.lead_h < 14 * 24
            gates["scored_share"][f"{month}_{series}"] = float(sm.scored.sum() / in_window.sum())
            weight_rows.extend(
                {"month": month, "series": series, "lead_day": k, "u": float(v)}
                for k, v in enumerate(out["u"])
            )
            gates["short_windows"].extend(f"{month}_{series}_{o}" for o in sm.short_windows)
            if month != months[0]:
                records.extend(month_records(month=month, sm=sm, out=out))
                frames.append(row_frame(month=month, sm=sm, out=out))
        print(f"{month} done", flush=True)
    checks = [m for m in CHECK_MONTHS if m in data] or [months[-1]]
    gates["perturbation"] = [
        perturbation_check(data=data, series=s, last=m) for s in SERIES for m in checks
    ]
    pl.DataFrame(records).write_parquet(out_dir / "month_band_sums.parquet")
    pl.DataFrame(weight_rows).write_parquet(out_dir / "weights.parquet")
    pl.concat(frames).write_parquet(out_dir / "rows.parquet")
    ok = (
        gates["blend_equals_below_60h"]
        and not gates["short_windows"]
        and all(
            p["identical_after_cutoff"] and p["power_control_changes"]
            for p in gates["perturbation"]
        )
        and all(v >= MIN_SCORED_SHARE for v in gates["scored_share"].values())
    )  # fmt: skip
    gates["passed"] = bool(ok)
    (out_dir / "gates.json").write_text(json.dumps(gates, indent=1))
    return gates


def main() -> None:
    """Run the walk-forward scoring and exit with 3 if a gate failed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", nargs="+", default=list(DEV_MONTHS))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("E767_OUT", OUT_DEFAULT)))
    args = parser.parse_args()
    gates = run(months=tuple(args.months), out_dir=args.out)
    print(
        json.dumps(
            {k: v for k, v in gates.items() if k not in {"dropped", "truth_mean", "scored_share"}}
        )
    )
    raise SystemExit(0 if gates["passed"] else GATE_EXIT)


if __name__ == "__main__":
    main()
