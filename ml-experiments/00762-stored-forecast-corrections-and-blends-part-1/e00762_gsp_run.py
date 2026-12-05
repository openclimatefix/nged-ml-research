"""Experiment 762: score tests 1, 2, and 4 on the stored forecasts of the two grid supply points.

Streams one origin month at a time through the 12 months of experiment 750's arm R (10 seeds), and
the 8 months of experiment 756's M1 (5 seeds, seam-stitched). Every fitted number for a month reads
only earlier months, so every month is also a fit-only step for the months after it. Origin month
2025-11 is a warm-up and is never scored.

Two blocks, run by two invocations:

- `--block dev` loads origin months 2025-11 to 2026-06, scores 2025-12 to 2026-06, runs all three
  tests, and the delete-one-seed refits that feed the jackknife. It never opens a later month.
- `--block sealed` loads all 12 origin months, scores 2026-07 to 2026-10, and runs tests 1 and 4 on
  arm R only (the MSA stops at 2026-06). It refuses to run unless `--marker` names a file whose
  first word is the hash of the commit that holds the development verdict, which must be an
  ancestor of HEAD, and the development run's `gates.json` must say it passed.

Row set: the rows of experiment 750's `avg_all` losses (valid times with a cleaned reading). The
reading is experiment 756's `scores/truth.parquet` `observed` on those rows; the scorer checks that
it equals the reading that experiment 750's `avg_all` row implies (median minus `err` / 100) and
records the gap in `gates.json`. Leads are measured from the 12:00 UTC stamp.

Writes under `$E762_ROOT` (default `$DATA_PATH_INTERNAL/ml-experiments/00762-.../`)
`scores_{block}/`: `jack/`, `summary/`, `seam/`, `issue/`, `fits/`, and `null/` (one Parquet file
per scored month) and `gates.json`.

Usage: `python e00762_gsp_run.py --block dev [--months 2025-11 2025-12]`.
"""

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00761_core as base  # ty: ignore[unresolved-import]
import e00761_run as run761  # ty: ignore[unresolved-import]
import e00762_checks as checks
import e00762_core as core
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00762-stored-forecast-corrections-and-blends-part-1"
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = Path(os.environ.get("E762_ROOT", str(ML_EXPERIMENTS_DATA_DIR / NAME)))
R_ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00750-gsp-lag-network-ten-seeds"
R_PREDS: Final[Path] = R_ROOT / "arm_R" / "work" / "gsp" / "seed_preds13" / "K_LG35_B1"
R_LOSSES: Final[Path] = R_ROOT / "scores" / "losses"
TRUTH_PATH: Final[Path] = run761.SOURCE_DIR / "scores" / "truth.parquet"
KEYS: Final[list[str]] = run761.KEYS
SERIES: Final[tuple[int, ...]] = (28, 27)
SEEDS_R: Final[tuple[int, ...]] = tuple(range(10))
HALVES: Final[tuple[tuple[int, ...], tuple[int, ...]]] = ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9))
ALL_MONTHS: Final[tuple[str, ...]] = (
    "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
    "2026-07", "2026-08", "2026-09", "2026-10",
)  # fmt: skip
DEV_MONTHS: Final[tuple[str, ...]] = ALL_MONTHS[:8]
DEV_SCORED: Final[tuple[str, ...]] = DEV_MONTHS[1:]
SEALED_SCORED: Final[tuple[str, ...]] = ALL_MONTHS[8:]
NO_DELETION: Final[int] = -1
ORIGIN_RELABEL_US: Final[int] = 3 * core.HOUR_US
WINDOW_US: Final[int] = 14 * core.DAY_US
GRID_START_US: Final[int] = int(datetime(2025, 10, 1, tzinfo=UTC).timestamp()) * 1_000_000
N_GRID: Final[int] = 14 * 31 * 48
DEV_TRUTH_END_US: Final[int] = int(datetime(2026, 7, 16, tzinfo=UTC).timestamp()) * 1_000_000
"""The development block reads no reading after this time (its last window ends 2026-07-15)."""
N_PERM: Final[int] = 200
NULL_SEED: Final[int] = 20261205
READING_TOLERANCE: Final[float] = 1e-5
"""The largest gap, in share of capacity, between experiment 756's reading and experiment 750's."""
CRPS_TOLERANCE: Final[float] = 1e-5
"""The largest per-row gap, in points of capacity, from experiment 750's `avg_all` CRPS."""
MISSING_MARKER_EXIT: Final[int] = 5
WINDOWS: Final[dict[str, tuple[float, float]]] = {
    "all": (0.0, 1e9), **dict(zip(core.BAND_NAMES, core.BANDS_H, strict=True)),
    "E1": core.E1_WINDOW_H, "E2": core.E2_WINDOW_H,
}  # fmt: skip
"""The lead windows (hours) of every contrast: all rows, the four reporting bands, E1, and E2."""
PAIRS_ROWS: Final[tuple[tuple[str, str], ...]] = (("A1", "R"), ("A3", "R"))
"""Arm minus control on arm R's rows."""
PAIRS_COVERED: Final[tuple[tuple[str, str], ...]] = (("D1", "R"),)
"""Arm minus control on the rows whose previous-origin forecast exists."""
PAIRS_COMMON: Final[tuple[tuple[str, str], ...]] = (
    ("B1", "better"), ("B1", "R_c"), ("M1st", "R_c"), ("better", "R_c"),
)  # fmt: skip
"""Arm minus control on the rows that arm R and M1-st both cover."""
PAIRS_FLOOR: Final[tuple[tuple[str, str], ...]] = (
    ("FLOOR_a", "FLOOR_a_better"), ("FLOOR_c", "FLOOR_c_better"),
)  # fmt: skip
"""The seed-split noise floors (full fit only)."""


class GateError(RuntimeError):
    """The sealed block was asked to run without a valid development marker."""


@dataclass
class SeriesMonth:
    """One series of one origin month, as the recipes read it.

    Attributes:
        series: The series.
        origin_us: The 12:00 UTC stamp of each row's window.
        valid_us: The valid time of each row.
        lead_h: Hours from the stamp to the valid time.
        y: The reading, NaN on rows outside experiment 750's row set.
        stack: Arm R's seeds, shape (10, rows, 13), float32.
        cutoff_us: 05:30 UTC on the month's first origin day; fits read only valid times before it.
        minute: The minute of the UTC day of each half-hour of the first window.
        common_r: Positions (in this series' rows) of the rows that arm R and M1 both cover.
        common_m: Matching positions in `stack_m`.
        stack_m: M1's 5 seeds for this series, shape (5, rows, 13), or None.
    """

    series: int
    origin_us: np.ndarray
    valid_us: np.ndarray
    lead_h: np.ndarray
    y: np.ndarray
    stack: np.ndarray
    cutoff_us: int
    minute: np.ndarray
    common_r: np.ndarray | None = None
    common_m: np.ndarray | None = None
    stack_m: np.ndarray | None = None


def read_arm_r_month(*, month: str) -> tuple[pl.DataFrame, np.ndarray]:
    """Read the 10 seeds of one month, cut to the 672 scored half-hours, origin stamped 12:00 UTC.

    Raises:
        ValueError: If the seeds disagree on their keys, a quantile is not finite, or a window does
            not hold 672 rows.
    """
    keys: pl.DataFrame | None = None
    stack = []
    for seed in SEEDS_R:
        start = pl.col("power_fcst_init_time") + pl.duration(hours=3)
        frame = (
            pl.read_parquet(R_PREDS / f"{month}_s{seed}.parquet")
            .with_columns(pl.col("time_series_id").cast(pl.Int32), stamp=start)
            .filter(
                pl.col("valid_time") >= pl.col("stamp"),
                pl.col("valid_time") < pl.col("stamp") + pl.duration(days=14),
            )
            .with_columns(power_fcst_init_time=pl.col("stamp"))
            .sort(KEYS)
        )
        if keys is None:
            keys = frame.select(KEYS)
        elif not keys.equals(frame.select(KEYS)):
            msg = f"arm R {month} seed {seed}: the keys differ from seed 0"
            raise ValueError(msg)
        stack.append(frame.select(list(base.COLUMNS)).to_numpy().astype(np.float32))
    if keys is None:
        msg = "no seed"
        raise ValueError(msg)
    counts = keys.group_by(["time_series_id", "power_fcst_init_time"]).len()["len"]
    array = np.stack(stack)
    if (counts != base.WINDOW).any() or not np.isfinite(array).all():
        msg = f"arm R {month}: a window is incomplete or a quantile is not finite"
        raise ValueError(msg)
    return keys, array


def month_context(*, month: str, keys: pl.DataFrame, truth: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return the reading and experiment 750's stored `err` and `crps13` of every row of a month.

    A row outside experiment 750's `avg_all` row set gets NaN in all three. The anti-joins that
    show a row-set mismatch are returned as `missing` (experiment 750 rows that this month lacks).
    """
    theirs = (
        pl.read_parquet(R_LOSSES / f"{month}.parquet")
        .filter(pl.col("model") == "avg_all")
        .select(*KEYS, err750=pl.col("err"), crps750=pl.col("crps13"))
    )
    joined = (
        keys.with_row_index("row")
        .join(theirs, on=KEYS, how="left", validate="1:1")
        .join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .sort("row")
    )
    in750 = joined["err750"].is_not_null().to_numpy()
    observed = joined["observed"].fill_null(float("nan")).to_numpy()
    if not np.isfinite(observed[in750]).all():
        msg = f"{month}: a row of experiment 750 has no reading in experiment 756's truth"
        raise ValueError(msg)
    missing = theirs.join(keys, on=KEYS, how="anti").height
    return {
        "y": np.where(in750, observed, np.nan),
        "observed": observed,
        "err750": joined["err750"].fill_null(float("nan")).to_numpy().astype(np.float64),
        "crps750": joined["crps750"].fill_null(float("nan")).to_numpy(),
        "in750": in750,
        "missing": np.array([missing]),
    }


def common_rows(*, keys_r: pl.DataFrame, keys_m: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions of the rows in complete windows that both arms hold."""
    left = keys_r.select(KEYS).with_row_index("ri")
    right = keys_m.select(KEYS).with_row_index("mi")
    joined = left.join(right, on=KEYS, how="inner").sort("ri")
    complete = (
        joined.group_by(["time_series_id", "power_fcst_init_time"])
        .len()
        .filter(pl.col("len") == base.WINDOW)
        .select(["time_series_id", "power_fcst_init_time"])
    )
    joined = joined.join(complete, on=["time_series_id", "power_fcst_init_time"], how="inner")
    joined = joined.sort("ri")
    return joined["ri"].to_numpy(), joined["mi"].to_numpy()


def build_series_month(
    *,
    series: int,
    keys: pl.DataFrame,
    y: np.ndarray,
    stack: np.ndarray,
    msa: tuple[pl.DataFrame, np.ndarray] | None,
) -> SeriesMonth:
    """Slice one series out of a month's arrays and attach the MSA rows that arm R shares."""
    rows = np.flatnonzero((keys["time_series_id"] == series).to_numpy())
    origin_us = keys["power_fcst_init_time"].dt.epoch("us").to_numpy()[rows]
    valid_us = keys["valid_time"].dt.epoch("us").to_numpy()[rows]
    if (valid_us % core.STEP_US).any():
        msg = "a valid time is not on the half-hour grid"
        raise ValueError(msg)
    minute = (valid_us[: base.WINDOW] // 60_000_000) % 1440
    sm = SeriesMonth(
        series=series,
        origin_us=origin_us,
        valid_us=valid_us,
        lead_h=core.lead_hours(origin_us=origin_us, valid_us=valid_us),
        y=y[rows],
        stack=stack[:, rows],
        cutoff_us=int(origin_us.min()) - core.ORIGIN_TO_CUT_US,
        minute=minute,
    )
    if msa is not None:
        keys_m, stack_m = msa
        in_m = np.flatnonzero((keys_m["time_series_id"] == series).to_numpy())
        ri, mi = common_rows(
            keys_r=keys.filter(pl.Series(keys["time_series_id"] == series)), keys_m=keys_m
        )
        local_m = np.searchsorted(in_m, mi)
        sm.common_r, sm.common_m = ri, local_m
        sm.stack_m = stack_m[:, in_m]
    return sm


def avg_r(*, stack: np.ndarray, deleted: int) -> np.ndarray:
    """Return arm R's sorted per-quantile mean over the seeds, leaving out `deleted` (-1: none)."""
    keep = [i for i, seed in enumerate(SEEDS_R) if seed != deleted]
    return np.sort(stack[keep].mean(axis=0, dtype=np.float64), axis=1)


def avg_half(*, stack: np.ndarray, seeds: tuple[int, ...]) -> np.ndarray:
    """Return the sorted per-quantile mean of the given seeds of arm R."""
    return np.sort(stack[list(seeds)].mean(axis=0, dtype=np.float64), axis=1)


def m1_stitched(*, stack_m: np.ndarray, deleted: int) -> np.ndarray:
    """Return M1's seam-stitched average over its seeds, leaving out `deleted` (-1: none)."""
    plain = run761.seed_average(stack=stack_m, deleted=deleted)
    return base.stitch(q=run761.windows_of(q=plain)).reshape(plain.shape)


def concat(*, history: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    """Concatenate one field over the stored months (an empty float array when none)."""
    if not history:
        return np.zeros(0)
    return np.concatenate([h[key] for h in history])


class RState:
    """Tests 1 and 4 for one series and one arm R seed deletion, month after month."""

    def __init__(self) -> None:
        """Start with an empty error grid and no history."""
        self.grid = np.full(N_GRID, np.nan)
        self.history: list[dict[str, np.ndarray]] = []
        self.carry: core.Carry | None = None

    def step(self, *, sm: SeriesMonth, q: np.ndarray) -> dict[str, Any]:
        """Return arm R, A1, A3, and D1 for the month, fitted on earlier months only.

        Args:
            sm: The series' month.
            q: Arm R's sorted average, shape (rows, 13).

        Returns:
            The forecasts by arm, the partner flag, the fitted parameters, and the per-origin shift
            and weights for the permutation null.
        """
        core.build_error_grid(
            grid=self.grid, grid_start_us=GRID_START_US, valid_us=sm.valid_us, lead_h=sm.lead_h,
            y=sm.y, q50=q[:, core.Q50],
        )  # fmt: skip
        unique, inverse = np.unique(sm.origin_us, return_inverse=True)
        s1_origin = core.origin_shifts(
            grid=self.grid, grid_start_us=GRID_START_US, origin_us=unique
        )
        s1 = s1_origin[inverse]
        s3 = core.origin_shifts(
            grid=self.grid, grid_start_us=GRID_START_US, origin_us=unique,
            stale_days=core.STALE_DAYS,
        )[inverse]  # fmt: skip
        error = sm.y - q[:, core.Q50]
        h = self.history
        w1, w3 = (
            core.fit_hat_weights(
                lead_h=concat(history=h, key="lead"), s=concat(history=h, key=key),
                e=concat(history=h, key="e"), valid_us=concat(history=h, key="valid"),
                cutoff_us=sm.cutoff_us,
            )
            for key in ("s1", "s3")
        )  # fmt: skip
        partner, has = core.partner_rows(
            origin_us=sm.origin_us, valid_us=sm.valid_us, q=q, carry=self.carry
        )
        if h:
            u = core.fit_u(
                q=np.concatenate([x["q"] for x in h]).astype(np.float64),
                partner=np.concatenate([x["partner"] for x in h]).astype(np.float64),
                has=concat(history=h, key="has").astype(bool),
                y=concat(history=h, key="y"), lead_h=concat(history=h, key="lead"),
                valid_us=concat(history=h, key="valid"), cutoff_us=sm.cutoff_us,
            )  # fmt: skip
        else:
            u = np.zeros(core.N_LEAD_DAYS)
        arms = {
            "R": q,
            "A1": core.apply_shift(q=q, lead_h=sm.lead_h, s=s1, w=w1),
            "A3": core.apply_shift(q=q, lead_h=sm.lead_h, s=s3, w=w3),
            "D1": core.blend_previous(
                q=q, partner=partner, has=has, u_row=core.u_at(lead_h=sm.lead_h, u=u)
            ),
        }
        keep = np.isfinite(sm.y)
        self.history.append(
            {
                "lead": sm.lead_h[keep], "s1": s1[keep], "s3": s3[keep], "e": error[keep],
                "valid": sm.valid_us[keep],
                "y": sm.y[keep], "q": q[keep].astype(np.float32),
                "partner": partner[keep].astype(np.float32), "has": has[keep].astype(np.float64),
            }
        )  # fmt: skip
        self.carry = core.last_window(origin_us=sm.origin_us, valid_us=sm.valid_us, q=q)
        return {
            "arms": arms, "has": has, "w1": w1, "w3": w3, "u": u, "s1_origin": s1_origin,
            "inverse": inverse, "origins_with_shift": int((s1_origin != 0).sum()),
            "origins": len(unique),
        }  # fmt: skip


class BlendState:
    """Test 2's weight-per-band blend of two forecasts, month after month."""

    def __init__(self) -> None:
        """Start with no history."""
        self.history: list[dict[str, np.ndarray]] = []

    def step(
        self, *, qa: np.ndarray, qb: np.ndarray, sm: SeriesMonth, rows: np.ndarray
    ) -> dict[str, Any]:
        """Return the blend and the better member, fitted on earlier months only.

        Args:
            qa: Member a's quantiles on `rows`.
            qb: Member b's quantiles on `rows`.
            sm: The series' month (readings, leads, valid times, cutoff).
            rows: The positions in `sm` that the two members cover.

        Returns:
            The blend, the better member's forecast, the band weights, and the member (0 or 1).
        """
        y, lead, valid = sm.y[rows], sm.lead_h[rows], sm.valid_us[rows]
        h = self.history
        if h:
            args = {
                "qa": np.concatenate([x["qa"] for x in h]).astype(np.float64),
                "qb": np.concatenate([x["qb"] for x in h]).astype(np.float64),
                "y": concat(history=h, key="y"), "valid_us": concat(history=h, key="valid"),
                "cutoff_us": sm.cutoff_us,
            }  # fmt: skip
            weights = core.fit_blend_weights(lead_h=concat(history=h, key="lead"), **args)
            member = core.better_member(**args)
        else:
            weights, member = np.zeros(len(core.BLEND_BANDS_H)), 0
        blended = core.blend(qa=qa, qb=qb, weight=core.blend_weight_at(lead_h=lead, w=weights))
        keep = np.isfinite(y)
        self.history.append(
            {
                "qa": qa[keep].astype(np.float32), "qb": qb[keep].astype(np.float32),
                "y": y[keep], "lead": lead[keep], "valid": valid[keep],
            }
        )  # fmt: skip
        return {
            "blend": blended, "better": qb if member == 1 else qa, "weights": weights,
            "member": member,
        }  # fmt: skip


def contrast_records(
    *,
    arms: dict[str, np.ndarray],
    pairs: tuple[tuple[str, str], ...],
    y: np.ndarray,
    lead_h: np.ndarray,
    extra: np.ndarray | None,
    label: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return, per pair and lead window, the sum over scored rows of CRPS(arm) minus CRPS(control).

    Args:
        arms: Each arm's quantiles over the same rows.
        pairs: The (arm, control) pairs to record.
        y: The readings; NaN rows are not scored.
        lead_h: The leads in hours.
        extra: An extra row mask (the rows with a previous-origin partner), or None.
        label: Fields copied into every record (scenario, deleted seed, series, month).
    """
    scored = np.isfinite(y) if extra is None else np.isfinite(y) & extra
    crps = {
        name: base.crps13(q=arms[name][scored], y=y[scored])
        for name in {n for pair in pairs for n in pair}
    }
    lead = lead_h[scored]
    out = []
    for arm, control in pairs:
        diff = crps[arm] - crps[control]
        for window, bounds in WINDOWS.items():
            mask = core.window_mask(lead_h=lead, window=bounds)
            out.append(
                {
                    **label, "pair": f"{arm}-{control}", "window": window,
                    "diff_sum": float(diff[mask].sum()), "rows": int(mask.sum()),
                }
            )  # fmt: skip
    return out


def summary_records(
    *,
    arms: dict[str, np.ndarray],
    y: np.ndarray,
    lead_h: np.ndarray,
    extra: np.ndarray | None,
    label: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return per arm and lead band the sums of CRPS, absolute median error, and q05-q95 hits.

    The absolute median error is in points of effective capacity (the reading and the forecast are
    shares of effective capacity), which is the normalisation of experiment 750's `abs_err`.
    """
    scored = np.isfinite(y) if extra is None else np.isfinite(y) & extra
    lead = lead_h[scored]
    out = []
    for name, q in arms.items():
        scores = base.row_scores(q=q[scored], y=y[scored])
        for window, bounds in WINDOWS.items():
            mask = core.window_mask(lead_h=lead, window=bounds)
            out.append(
                {
                    **label, "arm": name, "window": window, "rows": int(mask.sum()),
                    "crps_sum": float(scores["crps13"][mask].sum()),
                    "abs_err_sum": float(scores["abs_err"][mask].sum()),
                    "in90_sum": float(scores["in90"][mask].sum()),
                }
            )  # fmt: skip
    return out


def seam_records(
    *, arms: dict[str, np.ndarray], minute: np.ndarray, label: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return the seam excess (sum over windows, and the window count) of each arm."""
    out = []
    for name, q in arms.items():
        median = run761.windows_of(q=q[:, core.Q50 : core.Q50 + 1])[:, :, 0] * 100
        excess = base.seam_excess(median=median, valid_minute=minute)
        out.append(
            {
                **label,
                "arm": name,
                "seam_excess_sum": excess * median.shape[0],
                "windows": median.shape[0],
            }
        )
    return out


def permutation_null(
    *, sm: SeriesMonth, q: np.ndarray, step: dict[str, Any], seed: tuple[int, ...]
) -> pl.DataFrame:
    """Score A1 with its fitted weights fixed and the shift shuffled across the month's origins.

    Returns:
        One row per permutation: the sum over the E1 rows of CRPS(shifted) minus CRPS(arm R).
    """
    rows = np.isfinite(sm.y) & core.window_mask(lead_h=sm.lead_h, window=core.E1_WINDOW_H)
    weight = (core.hat_basis(lead_h=sm.lead_h[rows]) @ step["w1"])[:, None]
    inverse = step["inverse"][rows]
    y, own = sm.y[rows], q[rows]
    reference = base.crps13(q=own, y=y).sum()
    generator = np.random.default_rng(seed)
    sums = np.empty(N_PERM)
    for p in range(N_PERM):
        shuffled = generator.permutation(step["s1_origin"])[inverse][:, None]
        sums[p] = base.crps13(q=own + weight * shuffled, y=y).sum() - reference
    return pl.DataFrame(
        {"perm": np.arange(N_PERM), "diff_sum": sums, "rows": np.full(N_PERM, int(rows.sum()))}
    )


def require_dev_marker(*, marker: Path | None) -> str:
    """Refuse unless the marker names a commit of this history and the development run passed.

    Args:
        marker: A file whose first word is the hash of the commit that holds the development
            verdict.

    Returns:
        The commit hash.

    Raises:
        GateError: If the marker is missing or malformed, its commit is not an ancestor of HEAD, or
            the development run's `gates.json` is missing or failed.
    """
    if marker is None or not marker.exists():
        msg = f"the marker file {marker} is missing; the sealed block waits for the dev verdict"
        raise GateError(msg)
    words = marker.read_text().split()
    commit = words[0] if words else ""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        msg = f"{marker} does not start with a 40-character commit hash"
        raise GateError(msg)
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=CODE_DIR, capture_output=True, check=False,
    )  # fmt: skip
    if ancestor.returncode != 0:
        msg = f"commit {commit} is not an ancestor of HEAD"
        raise GateError(msg)
    gates = DATA_DIR / "scores_dev" / "gates.json"
    if not gates.exists() or not json.loads(gates.read_text())["passed"]:
        msg = f"{gates} is missing or records a failed development run"
        raise GateError(msg)
    return commit


def write_table(*, rows: list[dict[str, Any]] | pl.DataFrame, path: Path) -> None:
    """Write a table through a temporary name so a crash leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(rows)
    temporary = path.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)


def fit_records(
    *, label: dict[str, Any], test: str, name: str, values: np.ndarray | list[float]
) -> list[dict[str, Any]]:
    """Return one record per fitted number of a parameter vector."""
    return [
        {**label, "test": test, "name": f"{name}_{i}", "value": float(v)}
        for i, v in enumerate(values)
    ]


@dataclass
class States:
    """Everything that carries from one origin month to the next."""

    r: dict[tuple[int, int], RState]
    b: dict[tuple[str, int, int], BlendState]
    floor_a: dict[int, BlendState]
    floor_c: dict[int, BlendState]
    issue_carry: dict[tuple[str, int], core.Carry]


@dataclass
class Output:
    """The tables of one origin month."""

    tables: dict[str, list[dict[str, Any]]]
    issue: list[pl.DataFrame]
    nulls: list[pl.DataFrame]
    gates: list[dict[str, Any]]


def common_scenario(
    *, sm: SeriesMonth, q_r: np.ndarray, q_m: np.ndarray, state: BlendState
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Blend arm R with stitched M1 on their shared rows; return the arms and the blend's fit."""
    assert sm.common_r is not None
    assert sm.common_m is not None
    ri, mi = sm.common_r, sm.common_m
    b = state.step(qa=q_r[ri], qb=q_m[mi], sm=sm, rows=ri)
    arms = {"R_c": q_r[ri], "M1st": q_m[mi], "B1": b["blend"], "better": b["better"]}
    return arms, b


def floor_arms(
    *, sm: SeriesMonth, floor_a: BlendState, floor_c: BlendState
) -> dict[str, np.ndarray]:
    """Return the seed-split noise floors of tests 2 and 4 (full fit only).

    The floor is the blend of arm R's seeds 0 to 4 with its seeds 5 to 9, on the same weight grid,
    and the better half; on arm R's rows (`FLOOR_a`, for test 4) and on the rows shared with M1
    (`FLOOR_c`, for test 2).
    """
    first, second = (avg_half(stack=sm.stack, seeds=h) for h in HALVES)
    a = floor_a.step(qa=first, qb=second, sm=sm, rows=np.arange(len(sm.y)))
    out = {"FLOOR_a": a["blend"], "FLOOR_a_better": a["better"]}
    if sm.common_r is not None:
        c = floor_c.step(qa=first[sm.common_r], qb=second[sm.common_r], sm=sm, rows=sm.common_r)
        out |= {"FLOOR_c": c["blend"], "FLOOR_c_better": c["better"]}
    return out


def issue_frames(
    *,
    arms: dict[str, np.ndarray],
    origin_us: np.ndarray,
    valid_us: np.ndarray,
    lead_h: np.ndarray,
    states: States,
    series: int,
    universe: str,
) -> list[pl.DataFrame]:
    """Return each arm's change of the median between consecutive issues, per row with a partner.

    The first origin of the month is partnered with the last window of the month before, which this
    function then replaces with the current month's last window.
    """
    out = []
    for name, q in arms.items():
        key = (f"{universe}_{name}", series)
        partner, has = core.partner_rows(
            origin_us=origin_us, valid_us=valid_us, q=q, carry=states.issue_carry.get(key)
        )
        change = core.issue_changes(q=q, partner=partner, has=has)
        out.append(
            pl.DataFrame(
                {
                    "arm": [name] * len(change),
                    "lead_h": lead_h[has].astype(np.float32),
                    "change": change.astype(np.float32),
                }
            ).with_columns(series=pl.lit(series), universe=pl.lit(universe))
        )
        states.issue_carry[key] = core.last_window(origin_us=origin_us, valid_us=valid_us, q=q)
    return out


def gate_row(
    *, sm: SeriesMonth, q: np.ndarray, ctx: dict[str, np.ndarray], rows: np.ndarray
) -> dict[str, Any]:
    """Return the row-set, reading, and CRPS-reproduction gaps of one series and month."""
    in750 = ctx["in750"][rows]
    implied = q[:, core.Q50] - ctx["err750"][rows] / 100.0
    reading_gap = np.abs(implied - ctx["observed"][rows])[in750]
    crps_gap = np.abs(base.crps13(q=q[in750], y=sm.y[in750]) - ctx["crps750"][rows][in750])
    return {
        "series": sm.series, "rows_750": int(in750.sum()),
        "missing_750_rows": int(ctx["missing"][0]),
        "reading_gap_max": float(reading_gap.max()),
        "reading_gap_rows_above_tolerance": int((reading_gap > READING_TOLERANCE).sum()),
        "crps_gap_max": float(crps_gap.max()),
    }  # fmt: skip


def process_series(  # noqa: PLR0912, PLR0915
    *,
    sm: SeriesMonth,
    month: str,
    scored: bool,
    states: States,
    out: Output,
    ctx: dict[str, np.ndarray],
    rows: np.ndarray,
    deletions: tuple[int, ...],
    m_deletions: tuple[int, ...],
) -> None:
    """Run every test for one series of one month, and record the tables if the month is scored."""
    series = sm.series
    has_msa = sm.stack_m is not None and sm.common_r is not None
    m_st = (
        {e: m1_stitched(stack_m=sm.stack_m, deleted=e) for e in m_deletions}
        if has_msa and sm.stack_m is not None
        else {}
    )
    full_r: tuple[np.ndarray, dict[str, Any]] | None = None
    full_common: tuple[dict[str, np.ndarray], dict[str, Any]] | None = None
    jack = out.tables["jack"]
    for d in deletions:
        q = avg_r(stack=sm.stack, deleted=d)
        step = states.r[(d, series)].step(sm=sm, q=q)
        label = {"scenario": "R", "del_seed": d, "series": series, "month": month}
        if scored:
            jack += contrast_records(
                arms=step["arms"],
                pairs=PAIRS_ROWS,
                y=sm.y,
                lead_h=sm.lead_h,
                extra=None,
                label=label,
            )
            jack += contrast_records(
                arms=step["arms"], pairs=PAIRS_COVERED, y=sm.y, lead_h=sm.lead_h,
                extra=step["has"], label=label,
            )  # fmt: skip
        if has_msa:
            ri = sm.common_r
            arms, b = common_scenario(
                sm=sm, q_r=q, q_m=m_st[NO_DELETION], state=states.b[("R", d, series)]
            )
            if scored:
                jack += contrast_records(
                    arms=arms, pairs=PAIRS_COMMON, y=sm.y[ri], lead_h=sm.lead_h[ri],
                    extra=None, label=label,
                )  # fmt: skip
        if d == NO_DELETION:
            full_r = (q, step)
            if has_msa:
                full_common = (arms, b)
    assert full_r is not None
    q_full, step_full = full_r
    out.gates.append(gate_row(sm=sm, q=q_full, ctx=ctx, rows=rows))
    for e in m_deletions:
        if e == NO_DELETION or not has_msa:
            continue
        arms, _ = common_scenario(sm=sm, q_r=q_full, q_m=m_st[e], state=states.b[("M", e, series)])
        if scored:
            jack += contrast_records(
                arms=arms, pairs=PAIRS_COMMON, y=sm.y[sm.common_r], lead_h=sm.lead_h[sm.common_r],
                extra=None,
                label={"scenario": "M", "del_seed": e, "series": series, "month": month},
            )  # fmt: skip
    floors = (
        floor_arms(sm=sm, floor_a=states.floor_a[series], floor_c=states.floor_c[series])
        if has_msa
        else {}
    )
    r_issue = issue_frames(
        arms=step_full["arms"], origin_us=sm.origin_us, valid_us=sm.valid_us, lead_h=sm.lead_h,
        states=states, series=series, universe="R",
    )  # fmt: skip
    common_issue: list[pl.DataFrame] = []
    if full_common is not None:
        ri = sm.common_r
        assert ri is not None
        common_issue = issue_frames(
            arms=full_common[0], origin_us=sm.origin_us[ri], valid_us=sm.valid_us[ri],
            lead_h=sm.lead_h[ri], states=states, series=series, universe="common",
        )  # fmt: skip
    if not scored:
        return
    out.issue += r_issue + common_issue
    label = {"series": series, "month": month}
    arms_r = step_full["arms"]
    out.tables["summary"] += summary_records(
        arms=arms_r, y=sm.y, lead_h=sm.lead_h, extra=None, label={**label, "universe": "R"}
    )
    out.tables["summary"] += summary_records(
        arms={"R": arms_r["R"], "D1": arms_r["D1"]}, y=sm.y, lead_h=sm.lead_h,
        extra=step_full["has"], label={**label, "universe": "R_covered"},
    )  # fmt: skip
    out.tables["seam"] += seam_records(
        arms=arms_r, minute=sm.minute, label={**label, "universe": "R"}
    )
    fits = out.tables["fits"]
    fits += fit_records(label=label, test="1", name="a1_w", values=step_full["w1"])
    fits += fit_records(label=label, test="1", name="a3_w", values=step_full["w3"])
    fits += fit_records(label=label, test="4", name="u_day", values=step_full["u"])
    fits += fit_records(
        label=label, test="1", name="origins_with_shift_and_origins",
        values=[step_full["origins_with_shift"], step_full["origins"]],
    )  # fmt: skip
    full_label = {"scenario": "R", "del_seed": NO_DELETION, **label}
    if "FLOOR_a" in floors:
        jack += contrast_records(
            arms=floors, pairs=(PAIRS_FLOOR[0],), y=sm.y, lead_h=sm.lead_h, extra=None,
            label=full_label,
        )  # fmt: skip
    out.nulls.append(
        permutation_null(
            sm=sm, q=q_full, step=step_full,
            seed=(NULL_SEED, ALL_MONTHS.index(month), series),
        ).with_columns(series=pl.lit(series), month=pl.lit(month))
    )  # fmt: skip
    if full_common is None:
        return
    arms_c, b = full_common
    ri = sm.common_r
    assert ri is not None
    y_c, lead_c = sm.y[ri], sm.lead_h[ri]
    summary_arms = {**arms_c, "FLOOR_c": floors["FLOOR_c"]}
    out.tables["summary"] += summary_records(
        arms=summary_arms, y=y_c, lead_h=lead_c, extra=None, label={**label, "universe": "common"}
    )
    out.tables["seam"] += seam_records(
        arms=arms_c, minute=sm.minute, label={**label, "universe": "common"}
    )
    jack += contrast_records(
        arms={"FLOOR_c": floors["FLOOR_c"], "FLOOR_c_better": floors["FLOOR_c_better"]},
        pairs=(PAIRS_FLOOR[1],), y=y_c, lead_h=lead_c, extra=None, label=full_label,
    )  # fmt: skip
    fits += fit_records(label=label, test="2", name="blend_w", values=b["weights"])
    fits += fit_records(label=label, test="2", name="better_member", values=[b["member"]])


def gates_pass(*, gates: dict[str, Any]) -> bool:
    """Return whether every perturbation check, row set, reading, and CRPS reproduction passed."""
    checks_ok = all(gates["perturbation"].values())
    rows_ok = all(
        g["reading_gap_rows_above_tolerance"] == 0
        and g["crps_gap_max"] < CRPS_TOLERANCE
        and g["missing_750_rows"] == 0
        for month_rows in gates["months"].values()
        for g in month_rows
    )
    return checks_ok and rows_ok


def run(*, block: str, months: tuple[str, ...]) -> dict[str, Any]:
    """Score a block and write its tables; return the gates.

    Args:
        block: `dev` or `sealed`.
        months: The origin months to load, a prefix of the block's months (every fit is
            walk-forward, so a month needs all months before it).

    Returns:
        The gates (row-set, reading, and reproduction checks, and the perturbation checks).
    """
    dev = block == "dev"
    scored_months = DEV_SCORED if dev else SEALED_SCORED
    out_dir = DATA_DIR / f"scores_{block}"
    truth = pl.read_parquet(TRUTH_PATH)
    if dev:
        end = datetime.fromtimestamp(DEV_TRUTH_END_US / 1e6, UTC)
        truth = truth.filter(pl.col("valid_time") < pl.lit(end))
    deletions = (NO_DELETION, *SEEDS_R) if dev else (NO_DELETION,)
    m_deletions = (NO_DELETION, *run761.SEEDS) if dev else (NO_DELETION,)
    states = States(
        r={(d, s): RState() for d in deletions for s in SERIES},
        b={
            **{("R", d, s): BlendState() for d in deletions for s in SERIES},
            **{("M", e, s): BlendState() for e in m_deletions if e != NO_DELETION for s in SERIES},
        },
        floor_a={s: BlendState() for s in SERIES},
        floor_c={s: BlendState() for s in SERIES},
        issue_carry={},
    )
    gates: dict[str, Any] = {"perturbation": checks.run_checks(), "months": {}}
    for month in months:
        keys, stack = read_arm_r_month(month=month)
        ctx = month_context(month=month, keys=keys, truth=truth)
        msa = run761.read_seed_stack(arm="M1", fold=month) if dev else None
        scored = month in scored_months
        out = Output(
            tables={k: [] for k in ("jack", "summary", "seam", "fits")},
            issue=[], nulls=[], gates=[],
        )  # fmt: skip
        for series in SERIES:
            sm = build_series_month(series=series, keys=keys, y=ctx["y"], stack=stack, msa=msa)
            rows = np.flatnonzero((keys["time_series_id"] == series).to_numpy())
            process_series(
                sm=sm, month=month, scored=scored, states=states, out=out, ctx=ctx, rows=rows,
                deletions=deletions, m_deletions=m_deletions,
            )  # fmt: skip
        gates["months"][month] = out.gates
        if scored:
            for name, table in out.tables.items():
                write_table(rows=table, path=out_dir / name / f"{month}.parquet")
            write_table(rows=pl.concat(out.issue), path=out_dir / "issue" / f"{month}.parquet")
            write_table(rows=pl.concat(out.nulls), path=out_dir / "null" / f"{month}.parquet")
        print(f"{month} done", flush=True)
    gates["passed"] = gates_pass(gates=gates)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gates.json").write_text(json.dumps(gates, indent=1, default=float))
    return gates


def main() -> None:
    """Parse the arguments, run the block, and exit non-zero if a gate failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", choices=("dev", "sealed"), required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--marker", type=Path, default=None)
    args = parser.parse_args()
    block_months = DEV_MONTHS if args.block == "dev" else ALL_MONTHS
    months = tuple(args.months) if args.months else block_months
    if months != block_months[: len(months)]:
        msg = f"--months must be a prefix of {block_months}"
        raise SystemExit(msg)
    if args.block == "sealed":
        try:
            commit = require_dev_marker(marker=args.marker)
        except GateError as error:
            print(f"REFUSED: {error}", flush=True)
            raise SystemExit(MISSING_MARKER_EXIT) from error
        print(f"development marker found: {commit}", flush=True)
    gates = run(block=args.block, months=months)
    print(json.dumps(gates, indent=1, default=float))
    if not gates["passed"]:
        raise SystemExit(MISSING_MARKER_EXIT)


if __name__ == "__main__":
    main()
