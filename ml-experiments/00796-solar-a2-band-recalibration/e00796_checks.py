r"""Look-ahead assertions and known-answer checks of experiment 796.

1. **Verdict mapping.** Synthetic facts drive `e00796_score.candidate_verdict` and `decide` through
   every row of the registered table, and the expected verdict is written next to the actual one.
2. **Synthetic known answer.** Forecasts from a normal distribution of spread 1 against 200,000
   observations of spread 2 must give the factor 2.00 within 0.05 on both sides.
3. **Look-ahead, brute force.** For example runs and bands of every origin month, the window is
   rebuilt from the stored rows with explicit time filters (valid time from origin - 28 d to before
   origin - 1 d, run before the origin), every grid value's loss is computed by an independent
   loop, and the stored factor must reach the brute-force minimum within 1e-9 (relative) and the
   row count must match. The first and last valid time of each window are recorded (private).

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, and 796> \
        .venv/bin/python ml-experiments/00796-*/e00796_checks.py
"""

import json
from datetime import UTC, date, datetime, timedelta
from statistics import NormalDist
from typing import Any, Final

import e00666_common as common
import e00795_score as e795
import e00796_arms as arms
import e00796_common as paths
import e00796_score as score
import numpy as np
import polars as pl

EXAMPLE_BANDS: Final[tuple[int, ...]] = (0, 6, 13)
SYNTHETIC_ROWS: Final[int] = 200_000
SYNTHETIC_TOLERANCE: Final[float] = 0.05
RELATIVE_LOSS_TOLERANCE: Final[float] = 1e-9


def synthetic_known_answer() -> dict[str, Any]:
    """Return the recovered factors of forecasts that are half as wide as the observations."""
    rng = np.random.default_rng(796)
    z = {q: NormalDist().inv_cdf(arms.LEVEL_OF[q]) for q in common.QUANTILES}
    n = SYNTHETIC_ROWS
    base = 50.0
    frame = pl.DataFrame(
        {
            "valid_day": np.repeat(np.arange(40), n // 40),
            "band": np.zeros(n, dtype=np.int64),
            "y": base + 2.0 * rng.standard_normal(n),
            "cap_mw": np.full(n, 100.0),
            "new_mw": np.full(n, 100.0),
            **{q: np.full(n, base + z[q]) for q in common.QUANTILES},
        }
    )
    cubes = arms.loss_cubes(rows=frame)
    found = arms.factors(cubes=cubes, run_days=[41])
    row = found.filter(pl.col("band") == 0).to_dicts()[0]
    passed = (
        abs(row["s_lo"] - 2.0) <= SYNTHETIC_TOLERANCE
        and abs(row["s_hi"] - 2.0) <= SYNTHETIC_TOLERANCE
    )
    return {
        "s_lo": row["s_lo"],
        "s_hi": row["s_hi"],
        "window_rows": row["window_rows"],
        "passed": passed,
    }


def brute_force_window(*, rows: pl.DataFrame, run_init: Any, band: int) -> tuple[pl.DataFrame, Any]:
    """Return the rows of a run's window with explicit time filters, and the origin."""
    origin = run_init + paths.RUN_TO_ORIGIN
    window = rows.filter(
        (pl.col("time") >= origin - timedelta(days=paths.WINDOW_FIRST_DAYS_BEFORE))
        & (pl.col("time") < origin - timedelta(days=1))
        & (pl.col("init_time") < origin)
        & (pl.col("band") == band)
    )
    return window, origin


def brute_force_losses(*, window: pl.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    """Return the summed loss of the quantiles `names` at every grid value, by explicit loops."""
    losses = np.zeros(len(paths.GRID))
    q50 = window["q50"].to_numpy()
    for g, scale in enumerate(paths.GRID):
        for name in names:
            level = arms.LEVEL_OF[name]
            scaled = np.clip(
                q50 + scale * (window[name].to_numpy() - q50), 0.0, window["new_mw"].to_numpy()
            )
            error = window["y"].to_numpy() - 100.0 * scaled / window["cap_mw"].to_numpy()
            losses[g] += float(np.maximum(level * error, (level - 1.0) * error).sum())
    return losses


def look_ahead(*, family: str, name: str, bands: tuple[int, ...]) -> dict[str, Any]:
    """Compare the stored factors of A2S or E0R with a brute-force rebuild for example runs."""
    seeds = e795.finished_seeds(families=("E0", "A2"))
    tables = [e795.served(family=family, refit=r, seeds=seeds) for r in paths.REFITS]
    rows = arms.daylight_rows(tables=tables)
    stored = pl.read_parquet(paths.ARM_DIR / f"factors_{name}.parquet")
    examples = []
    passed = True
    runs = rows.select("init_time").unique().sort("init_time")["init_time"]
    for month in paths.ORIGIN_MONTHS[: 2 if paths.SMOKE else None]:
        first_run = runs.filter((runs.dt.date() >= month) & (runs.dt.month() == month.month)).head(
            1
        )
        if first_run.is_empty():
            continue
        run_init = first_run.item()
        run_day = (run_init.date() - date(1970, 1, 1)).days
        for band in bands:
            window, origin = brute_force_window(rows=rows, run_init=run_init, band=band)
            fast = stored.filter(
                (pl.col("init_day") == run_day) & (pl.col("band") == band)
            ).to_dicts()[0]
            entry: dict[str, Any] = {
                "run": f"{run_init}",
                "origin": f"{origin}",
                "band": band,
                "rows": window.height,
                "stored_rows": fast["window_rows"],
                "s_lo": fast["s_lo"],
                "s_hi": fast["s_hi"],
            }
            ok = window.height == fast["window_rows"]
            if window.height:
                entry["first_valid"] = f"{window['time'].min()}"
                entry["last_valid"] = f"{window['time'].max()}"
                ok = ok and bool((window["time"] < origin - timedelta(days=1)).all())
                ok = ok and bool((window["init_time"] < origin).all())
            for side, names in (("lo", paths.LOW_QUANTILES), ("hi", paths.HIGH_QUANTILES)):
                if window.height < paths.MIN_WINDOW_ROWS:
                    ok = ok and fast[f"s_{side}"] == 1.0
                    continue
                losses = brute_force_losses(window=window, names=names)
                at_fast = losses[paths.GRID.index(fast[f"s_{side}"])]
                ok = ok and (at_fast - losses.min()) <= RELATIVE_LOSS_TOLERANCE * abs(losses.min())
            entry["passed"] = bool(ok)
            passed = passed and bool(ok)
            examples.append(entry)
    return {"passed": passed, "examples": examples}


def band_swap_known_answer() -> dict[str, Any]:
    """Return whether `band_swap` keeps the base median and moves E0's offsets around it."""
    names = list(common.QUANTILES)
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    frame = {
        "time_series_id": pl.Series([1, 1], dtype=pl.Int8),
        "init_time": [stamp, stamp],
        "time": [stamp, stamp.replace(hour=1)],
        "new_mw": [10.0, 10.0],
        "mean_mw": [5.0, 5.0],
    }
    base = pl.DataFrame(
        {**frame, **{q: [4.0 + i * 0.1, 4.0 + i * 0.1] for i, q in enumerate(names)}}
    )
    donor = pl.DataFrame(
        {**frame, "mean_mw": [3.0, 3.0], **{q: [1.0 + i, 1.0 + i] for i, q in enumerate(names)}}
    )
    swapped = arms.band_swap(base=base, donor=donor)
    median = names.index("q50")
    expected = [4.0 + median * 0.1 + (i - median) for i in range(len(names))]
    got = swapped.select(names).row(0)
    clipped = [min(max(v, 0.0), 10.0) for v in expected]
    passed = (
        all(abs(g - e) < 1e-12 for g, e in zip(got, clipped, strict=True))
        and swapped["q50"].to_list() == base["q50"].to_list()
        and abs(swapped["mean_mw"][0] - (base["q50"][0] + 3.0 - donor["q50"][0])) < 1e-12
    )
    return {"got": list(got), "expected": clipped, "passed": passed}


def verdict_mapping() -> dict[str, bool]:
    """Return whether each row of the registered verdict table is reproduced by the code."""

    def dev(
        *, point: float, low: float, high: float, d: float, inside: float, above: float
    ) -> dict[str, Any]:
        h = {"point": point, "interval": [low, high]}
        return {
            "H": {"X": {"Y": h, "D": {"point": d}, "K": {}}},
            "arm_table": {
                "X": {"Y": {"inside90": {"point": inside}, "share_above_q99": {"point": above}}}
            },
        }

    def verdict(
        *,
        point: float,
        low: float,
        high: float,
        calibration: dict[str, float] | None = None,
        k_low: float | None = None,
        invalid: bool = False,
    ) -> str:
        c = calibration or {"d": 0.0, "inside": 90.0, "above": 2.0}
        confirm = None if k_low is None else {"H": {"X": {"K": {"interval": [k_low, k_low + 1]}}}}
        return score.candidate_verdict(
            x="X",
            dev=dev(
                point=point, low=low, high=high, d=c["d"], inside=c["inside"], above=c["above"]
            ),
            confirm=confirm,
            invalid=invalid,
        )["verdict"]

    return {
        "supported_gain": verdict(point=-0.2, low=-0.4, high=-0.05) == "supported, gain",
        "supported": verdict(point=-0.05, low=-0.2, high=0.05) == "supported",
        "partly_interval": verdict(point=0.0, low=-0.2, high=0.15) == "partly supported",
        "partly_calibration": verdict(
            point=-0.2, low=-0.4, high=-0.05, calibration={"d": 0.0, "inside": 80.0, "above": 2.0}
        )
        == "partly supported",
        "partly_D": verdict(
            point=-0.2, low=-0.4, high=-0.05, calibration={"d": 0.2, "inside": 90.0, "above": 2.0}
        )
        == "partly supported",
        "not_supported": verdict(point=0.2, low=0.0, high=0.4) == "not supported",
        "refuted": verdict(point=0.5, low=0.3, high=0.7) == "refuted",
        "invalid": verdict(point=-0.2, low=-0.4, high=-0.05, invalid=True) == "invalid",
        "k_demotes_supported": verdict(point=-0.05, low=-0.2, high=0.05, k_low=0.2)
        == "partly supported",
        "k_demotes_gain": verdict(point=-0.2, low=-0.4, high=-0.05, k_low=0.2)
        == "partly supported",
        "k_keeps_supported": verdict(point=-0.05, low=-0.2, high=0.05, k_low=0.05) == "supported",
    }


def main() -> None:
    """Run the checks and write `checks.json`."""
    mapping = verdict_mapping()
    checks: dict[str, Any] = {
        "verdict_mapping": {"passed": all(mapping.values()), "cases": mapping},
        "synthetic_known_answer": synthetic_known_answer(),
        "band_swap_known_answer": band_swap_known_answer(),
    }
    bands = EXAMPLE_BANDS
    a2 = look_ahead(family="A2", name="A2S", bands=bands)
    e0 = look_ahead(family="E0", name="E0R", bands=bands[:1])
    checks["look_ahead"] = {
        "passed": a2["passed"] and e0["passed"],
        "A2S_examples": a2["examples"],
        "E0R_examples": e0["examples"],
        "A2W": "reads only the E0 and A2 quantiles of the same row keys; no observed power",
    }
    paths.CHECKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.CHECKS_PATH.write_text(json.dumps(checks, indent=2, default=str))
    print(json.dumps({k: v["passed"] for k, v in checks.items()}), flush=True)
    if not all(v["passed"] for v in checks.values()):
        msg = "a check failed; see checks.json"
        raise SystemExit(msg)


if __name__ == "__main__":
    paths.guarded_main(main)
