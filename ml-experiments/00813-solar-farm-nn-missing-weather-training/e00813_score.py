r"""Score experiment 813's stage 1: arms A, B, and C against the fallback F, with the judge lines.

For each refit the five-seed mean of each arm's sorted 13-level quantiles (capped at 1.025 times the
capacity scale) is scored on the refit's own month against the cleaned power, together with the
fallback F (the month-by-half-hour power climatology). Every cut-off, short-run, and cells
pattern is a row subset of the whole-run forecast (a masked row's input does not depend on the other
rows of its run). Judge lines J1 to J4 follow the plan page. Intervals are block bootstrap
intervals with one valid day per block, paired across systems.

    PYTHONPATH=<folders of experiments 666 and 795, and this one> OMP_NUM_THREADS=1 \
        .venv/bin/python ml-experiments/00813-*/e00813_score.py [--refits 2025-09-01] [--out DIR]
"""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00795_common as p795
import e00813_common as paths
import e00813_masks as masks
import numpy as np
import polars as pl
from contracts.common import DELIVERY_QUANTILES

LEVELS: Final[np.ndarray] = np.asarray(DELIVERY_QUANTILES)
LEVEL_NAMES: Final[tuple[str, ...]] = tuple(f"q{round(q * 100):02d}" for q in DELIVERY_QUANTILES)
I05, I95, I01, I99, I50 = (LEVEL_NAMES.index(n) for n in ("q05", "q95", "q01", "q99", "q50"))
BANDS: Final[dict[str, tuple[int, int]]] = {"1-3": (1, 3), "4-7": (4, 7), "8-14": (8, 14)}
RESAMPLES: Final[int] = 20_000
MIN_ROWS: Final[int] = 500
FIRST_LEAD_HOURS: Final[float] = 12.0
N_LEAD_DAYS: Final[int] = 14
"""Lead day 1 is 12 to 35.5 hours and lead day 14 is 324 to 347.5 hours."""
DECISIVE_MONTHS: Final[int] = 14
TIE_MARGIN: Final[float] = 0.01
CONFIRMATORY: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
LEVEL_DECIDING: Final[float] = 98.75
LEVEL_REPORT: Final[float] = 95.0
J1_MARGIN: Final[float] = 0.01
J2_MARGIN: Final[float] = 0.015
J3_POOLED: Final[float] = 0.005
J3_BAND: Final[float] = 0.01
J4_TOLERANCE: Final[float] = 0.02
CELLS_SALT: Final[int] = 7001
MEMBER_ORDER: Final[tuple[str, ...]] = ("full", "members25", "members10", "members2", "whole")


def half_hour_of(time: np.ndarray) -> np.ndarray:
    """Return the half-hour index of the UTC period-end time (0 is the period ending at 00:30)."""
    t = time.astype("datetime64[m]")
    minutes = (t - t.astype("datetime64[D]").astype("datetime64[m]")).astype(np.int64)
    return (minutes // 30 - 1) % 48


def pattern_rows(
    *, lead: np.ndarray, run_day: np.ndarray, farm: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the boolean row subset of every masked pattern, on the whole-run forecast."""
    out: dict[str, np.ndarray] = {"whole": np.ones(len(lead), dtype=bool)}
    for c in paths.CUTOFF_HOURS:
        out[f"cutoff{c}"] = lead >= c
    for c in paths.SHORT_RUN_HOURS:
        out[f"short{c}"] = lead >= c
    u = masks.uniform(keys=run_day * 64 + farm, salt=CELLS_SALT)
    for p in paths.CELL_SHARES:
        out[f"cells{round(p * 100)}"] = u < p
    return out


def seed_mean(*, tables: list[pl.DataFrame], config: str) -> np.ndarray:
    """Return the five-seed mean of the sorted quantiles of one configuration, capped, sorted."""
    cube = np.stack(
        [
            t.select([f"{config}_{n}" for n in LEVEL_NAMES]).to_numpy().astype(np.float64)
            for t in tables
        ]
    )
    return np.sort(np.minimum(np.sort(cube, axis=2).mean(axis=0), paths.QUANTILE_CAP), axis=1)


def fallback_quantiles(*, refit: datetime, keys: pl.DataFrame) -> np.ndarray:
    """Return F's 13 levels as fractions of `new_mw` for each row of `keys`, sorted and capped."""
    folder = paths.FALLBACK_DIR / f"refit={refit:%Y-%m-%d}"
    levels = [f"p{round(q * 100)}" for q in DELIVERY_QUANTILES]
    out = np.zeros((keys.height, len(levels)))
    time = keys["time"].to_numpy()
    month = keys["time"].dt.month().to_numpy()
    hh = half_hour_of(time)
    series = keys["series"].to_numpy()
    new_mw = keys["new_mw"].to_numpy()
    for farm in np.unique(series):
        table = pl.read_parquet(folder / f"{farm}.parquet")
        lookup = {
            (int(m), int(h)): row
            for m, h, row in zip(
                table["month"], table["half_hour"], table.select(levels).iter_rows(), strict=True
            )
        }
        for i in np.flatnonzero(series == farm):
            out[i] = lookup[(int(month[i]), int(hh[i]))]
    out = out / new_mw[:, None]
    return np.sort(np.minimum(out, paths.QUANTILE_CAP), axis=1)


def row_losses(*, q: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-row CRPS (points), band width (points), inside, tails, calibration flags, MAE."""
    d = y[:, None] - q
    crps = 100.0 * np.maximum(LEVELS * d, (LEVELS - 1.0) * d).mean(axis=1)
    return {
        "crps": crps,
        "width": 100.0 * (q[:, I95] - q[:, I05]),
        "inside": ((y >= q[:, I05]) & (y <= q[:, I95])).astype(float),
        "below01": (y < q[:, I01]).astype(float),
        "above99": (y > q[:, I99]).astype(float),
        "mae": 100.0 * np.abs(d[:, I50]),
        "below": (y[:, None] < q).astype(float),
    }


@dataclass(frozen=True)
class Rows:
    """The scored rows of one or more refits and each system's quantiles on them."""

    refit: datetime
    lead: np.ndarray
    y: np.ndarray
    valid_day: np.ndarray
    run_day: np.ndarray
    farm: np.ndarray
    stale_valid: np.ndarray
    systems: dict[str, np.ndarray]


def load_month(*, refit: datetime, seeds: tuple[int, ...]) -> Rows | None:
    """Return one refit's rows and per-system quantiles, or None if no fit exists yet."""
    tables: dict[str, list[pl.DataFrame]] = {}
    for arm in paths.ARMS:
        found = [
            paths.FIT_DIR / f"arm={arm}" / f"refit={refit:%Y-%m-%d}_seed={s}.parquet" for s in seeds
        ]
        if not all(f.exists() for f in found):
            return None
        tables[arm] = [pl.read_parquet(f) for f in found]
    base = tables["A"][0].select("series", "init_time", "time", "lead_hours", "y", "new_mw")
    for arm, items in tables.items():
        for t in items:
            if not t.select("series", "init_time", "time").equals(
                base.select("series", "init_time", "time")
            ):
                msg = f"refit {refit:%Y-%m}: arm {arm} covers different row keys"
                raise AssertionError(msg)
    if paths.SMOKE:
        latest = base.select(pl.col("time").max()).item()
        cut = refit - timedelta(days=p795.REFIT_GAP_DAYS)
        if latest >= cut:
            msg = f"smoke run: refit {refit:%Y-%m} scores rows at or after its cut-off"
            raise AssertionError(msg)
    keep = base["y"].is_not_null() & base["y"].is_finite()
    systems: dict[str, np.ndarray] = {}
    for arm in ("A", "B"):
        for config in paths.CONFIGS:
            systems[f"{arm}_{config}"] = seed_mean(tables=tables[arm], config=config)
    systems["C_full"] = seed_mean(tables=tables["C"], config="full")
    systems["C_stale"] = seed_mean(tables=tables["C"], config="stale")
    systems["F"] = fallback_quantiles(refit=refit, keys=base)
    stale_valid = np.all([t["stale_valid"].to_numpy() for t in tables["C"]], axis=0)
    mask = keep.to_numpy()
    series = base["series"].to_numpy()
    farm = np.searchsorted(np.unique(series), series)
    return Rows(
        refit=refit,
        lead=base["lead_hours"].to_numpy()[mask],
        y=base["y"].to_numpy()[mask],
        valid_day=base["time"].dt.date().cast(pl.Int32).to_numpy()[mask],
        run_day=masks.day_number(init_time=base["init_time"].to_numpy())[mask],
        farm=farm[mask],
        stale_valid=stale_valid[mask],
        systems={k: v[mask] for k, v in systems.items()},
    )


def stack_months(*, months: list[Rows]) -> Rows:
    """Concatenate the months' row arrays and system quantiles."""
    first = months[0]
    return Rows(
        refit=first.refit,
        lead=np.concatenate([m.lead for m in months]),
        y=np.concatenate([m.y for m in months]),
        valid_day=np.concatenate([m.valid_day for m in months]),
        run_day=np.concatenate([m.run_day for m in months]),
        farm=np.concatenate([m.farm for m in months]),
        stale_valid=np.concatenate([m.stale_valid for m in months]),
        systems={n: np.concatenate([m.systems[n] for m in months]) for n in first.systems},
    )


def block_bootstrap(
    *,
    blocks: np.ndarray,
    numerator: np.ndarray,
    denominator: np.ndarray | None,
    rng_seed: int = 813,
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """Return the point estimate and the deciding and 95% intervals of a block-resampled ratio.

    Args:
        blocks: The block index of each row (one valid day per block).
        numerator: The per-row quantity summed in the numerator.
        denominator: The per-row quantity summed in the denominator, or None for a mean.
        rng_seed: The generator seed (fixed, so every comparison resamples the same blocks).

    Returns:
        The point estimate, the interval at `LEVEL_DECIDING`, and the interval at `LEVEL_REPORT`.
    """
    _, index = np.unique(blocks, return_inverse=True)
    n_blocks = index.max() + 1
    num = np.bincount(index, weights=numerator, minlength=n_blocks)
    den = (
        np.bincount(index, minlength=n_blocks).astype(float)
        if denominator is None
        else np.bincount(index, weights=denominator, minlength=n_blocks)
    )
    point = num.sum() / den.sum()
    rng = np.random.default_rng(rng_seed)
    draws = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=RESAMPLES)
    stat = (draws @ num) / (draws @ den)

    def interval(level: float) -> tuple[float, float]:
        tail = (100.0 - level) / 2.0
        lo, hi = np.percentile(stat, [tail, 100.0 - tail])
        return float(lo), float(hi)

    return float(point), interval(LEVEL_DECIDING), interval(LEVEL_REPORT)


def calibration_error(*, below: np.ndarray) -> float:
    """Return the mean over the 13 levels of the gap between the share below and the level."""
    return float(np.abs(below.mean(axis=0) - LEVELS).mean())


def stage1_decision(*, passes: dict[str, dict[str, bool]], b_wins: bool) -> dict[str, object]:
    """Return the stage 1 outcome from each arm's pass flags and the tie rule.

    An arm is selected if it passes J1 to J4 (the coverage flag is reported and decides nothing).
    With both selected, arm B wins only if `b_wins`. With none selected, the verdict is
    `not supported` if every arm fails J1 or J3 (evidence against the hypothesis); otherwise stage 2
    runs for the arm with fewer failed lines among J2 and J4 (arm A on a tie).
    """
    selected = [a for a in ("A", "B") if all(passes[a][k] for k in ("J1", "J2", "J3", "J4"))]
    if len(selected) == 2:
        return {"outcome": "selected", "arm": "B" if b_wins else "A"}
    if len(selected) == 1:
        return {"outcome": "selected", "arm": selected[0]}
    if all(not (passes[a]["J1"] and passes[a]["J3"]) for a in ("A", "B")):
        return {"outcome": "not supported", "arm": None}
    candidates = [a for a in ("A", "B") if passes[a]["J1"] and passes[a]["J3"]]
    failures = {a: sum(not passes[a][k] for k in ("J2", "J4")) for a in candidates}
    best = min(candidates, key=lambda a: (failures[a], a))
    return {"outcome": "stage 2 with failed lines", "arm": best, "failures": failures}


def score(*, data: Rows) -> dict[str, object]:  # noqa: PLR0912, PLR0915
    """Compute every table and judge line from the stacked rows."""
    lead, y, systems = data.lead, data.y, data.systems
    lead_day = np.floor((lead - FIRST_LEAD_HOURS) / 24.0).astype(int) + 1
    if lead_day.min() < 1 or lead_day.max() > N_LEAD_DAYS:
        msg = f"scored rows fall outside lead days 1 to 14: {lead_day.min()} to {lead_day.max()}"
        raise AssertionError(msg)
    patterns = pattern_rows(lead=lead, run_day=data.run_day, farm=data.farm)
    losses = {name: row_losses(q=q, y=y) for name, q in systems.items()}
    blocks = data.valid_day
    result: dict[str, object] = {"rows": len(y), "valid_days": len(np.unique(blocks))}

    # J1 and J2 per arm, pattern, lead day.
    j1: dict[str, dict] = {}
    low_rows: list[str] = []
    for arm in ("A", "B"):
        for pattern, rows in patterns.items():
            for day in range(1, N_LEAD_DAYS + 1):
                sel = rows & (lead_day == day)
                if sel.sum() < MIN_ROWS:
                    low_rows.append(f"{pattern}|{day}")
                    continue
                diff = losses[f"{arm}_whole"]["crps"] - losses["F"]["crps"]
                point, deciding, _ = block_bootstrap(
                    blocks=blocks[sel], numerator=diff[sel], denominator=None
                )
                f_crps = float(losses["F"]["crps"][sel].mean())
                err_x = calibration_error(below=losses[f"{arm}_whole"]["below"][sel])
                err_f = calibration_error(below=losses["F"]["below"][sel])
                j1[f"{arm}|{pattern}|{day}"] = {
                    "n": int(sel.sum()),
                    "diff_crps": point,
                    "upper_deciding": deciding[1],
                    "f_crps": f_crps,
                    "j1_pass": bool(deciding[1] <= J1_MARGIN * f_crps),
                    "cal_err_x": err_x,
                    "cal_err_f": err_f,
                    "j2_pass": bool(err_x <= err_f + J2_MARGIN),
                    "inside_x": float(losses[f"{arm}_whole"]["inside"][sel].mean()),
                    "inside_f": float(losses["F"]["inside"][sel].mean()),
                    "cov_pass": bool(
                        losses[f"{arm}_whole"]["inside"][sel].mean()
                        >= losses["F"]["inside"][sel].mean()
                    ),
                }
    result["j1_j2"] = j1

    # J3: full weather against control C, pooled and by band.
    j3: dict[str, dict] = {}
    for arm in ("A", "B"):
        diff = losses[f"{arm}_full"]["crps"] - losses["C_full"]["crps"]
        for band, (lo, hi) in {"pooled": (1, 14), **BANDS}.items():
            sel = (lead_day >= lo) & (lead_day <= hi)
            point, deciding, report = block_bootstrap(
                blocks=blocks[sel], numerator=diff[sel], denominator=None
            )
            c_crps = float(losses["C_full"]["crps"][sel].mean())
            limit = (J3_POOLED if band == "pooled" else J3_BAND) * c_crps
            j3[f"{arm}|{band}"] = {
                "diff_crps": point,
                "deciding": deciding,
                "report95": report,
                "c_crps": c_crps,
                "pass": bool(deciding[1] <= limit),
            }
    result["j3"] = j3

    # J4: paired width ratio whole/full on each pattern's rows, by band.
    j4: dict[str, dict] = {}
    for arm in ("A", "B"):
        for pattern, rows in patterns.items():
            for band, (lo, hi) in BANDS.items():
                sel = rows & (lead_day >= lo) & (lead_day <= hi)
                if sel.sum() < MIN_ROWS:
                    low_rows.append(f"J4|{pattern}|{band}")
                    continue
                point, deciding, report = block_bootstrap(
                    blocks=blocks[sel],
                    numerator=losses[f"{arm}_whole"]["width"][sel],
                    denominator=losses[f"{arm}_full"]["width"][sel],
                )
                j4[f"{arm}|{pattern}|{band}"] = {
                    "ratio": point,
                    "deciding": deciding,
                    "report95": report,
                    "pass": bool(deciding[0] > 1.0),
                }
    result["j4_ratio"] = j4
    result["lead_days_under_minimum_rows"] = sorted(set(low_rows))
    mono: dict[str, dict] = {}
    for arm in ("A", "B"):
        widths = [float(losses[f"{arm}_{c}"]["width"].mean()) for c in MEMBER_ORDER]
        mono[arm] = {
            "order": list(MEMBER_ORDER),
            "mean_width_points": widths,
            "pass": bool(all(b >= a * (1 - J4_TOLERANCE) for a, b in pairwise(widths))),
        }
    result["j4_monotone"] = mono

    # Descriptive tables: per system, per band, on all rows and on masked (whole) rows.
    tables: dict[str, dict] = {}
    for name, loss in losses.items():
        for band, (lo, hi) in {"pooled": (1, 14), **BANDS}.items():
            sel = (lead_day >= lo) & (lead_day <= hi)
            if name == "C_stale":
                sel &= data.stale_valid
            tables[f"{name}|{band}"] = {
                "n": int(sel.sum()),
                **{
                    k: float(loss[k][sel].mean())
                    for k in ("crps", "width", "inside", "below01", "above99", "mae")
                },
            }
    result["tables"] = tables
    result["stale_coverage_by_lead_day"] = {
        int(d): float(data.stale_valid[lead_day == d].mean())
        for d in range(1, 15)
        if (lead_day == d).any()
    }

    def judged_j2(key: str) -> bool:
        return not key.split("|")[1].startswith("cells")

    passes: dict[str, dict[str, bool]] = {
        arm: {
            "J1": all(v["j1_pass"] for k, v in j1.items() if k.startswith(f"{arm}|")),
            "J2": all(
                v["j2_pass"] for k, v in j1.items() if k.startswith(f"{arm}|") and judged_j2(k)
            ),
            "J3": all(v["pass"] for k, v in j3.items() if k.startswith(f"{arm}|")),
            "J4": all(v["pass"] for k, v in j4.items() if k.startswith(f"{arm}|")),
            "COVERAGE": all(
                v["cov_pass"] for k, v in j1.items() if k.startswith(f"{arm}|") and judged_j2(k)
            ),
        }
        for arm in ("A", "B")
    }
    result["arm_passes"] = passes
    crps_a = float(losses["A_whole"]["crps"].mean())
    tie_point, tie_deciding, _ = block_bootstrap(
        blocks=blocks,
        numerator=losses["B_whole"]["crps"] - losses["A_whole"]["crps"],
        denominator=None,
    )
    b_wins = bool(tie_deciding[1] < -TIE_MARGIN * crps_a)
    result["tie"] = {
        "b_minus_a_whole_crps": tie_point,
        "deciding": tie_deciding,
        "a_whole_crps": crps_a,
        "b_wins": b_wins,
    }
    result["stage1_decision"] = stage1_decision(passes=passes, b_wins=b_wins)
    return result


def main() -> None:
    """Score every refit that has all fits and write the judge file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refits", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=paths.SCORE_DIR)
    args = parser.parse_args()
    refits = (
        [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
        if args.refits
        else [datetime(d.year, d.month, 1, tzinfo=UTC) for d in p795.ORIGIN_MONTHS]
    )
    months: list[Rows] = []
    for refit in refits:
        month = load_month(refit=refit, seeds=paths.SEEDS)
        if month is None:
            msg = f"refit {refit:%Y-%m-%d}: a fit is missing"
            raise FileNotFoundError(msg)
        months.append(month)
    decisive = [m for m in months if m.refit < CONFIRMATORY]
    confirm = [m for m in months if m.refit >= CONFIRMATORY]
    expected = {datetime(2025 + (8 + k) // 12, (8 + k) % 12 + 1, 1, tzinfo=UTC) for k in range(14)}
    if not paths.SMOKE and {m.refit for m in decisive} != expected:
        msg = "the decisive months are not exactly 2025-09 to 2026-10"
        raise AssertionError(msg)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, group in (("stage1_judge", decisive), ("stage1_confirmatory_2026-11", confirm)):
        if not group:
            continue
        result = score(data=stack_months(months=group))
        result["refits"] = [f"{m.refit:%Y-%m-%d}" for m in group]
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=1, default=float))
        print(name, json.dumps(result["arm_passes"]), flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
