"""Experiment 762: the counted contrasts E1, E2, B1, and D1, the reported tables, and the verdicts.

Reads the tables of `e00762_gsp_run.py` (`scores_dev/`, and `scores_sealed/` if it exists),
prints the report, and writes `scores_dev/verdict.json`.

A contrast is the mean 13-level CRPS of an arm minus a control's, in points of effective capacity,
over the scored rows of a series and a lead window. Its interval is the point plus or minus
`Z_COUNTED` times the square root of the fold-block bootstrap data variance (the origin months are
the blocks) plus the delete-one-seed jackknife variance (experiment 761's helpers). E1, E2, and D1
compare transforms of the same fits, so the jackknife is taken on the difference over arm R's 10
deletions. B1 compares blends that need two groups of seeds, so the jackknife variance over arm R's
deletions and over M1's 5 deletions are added. The noise floors have no jackknife (the seeds are
the data), so their seed variance is 0 and the table says so.

The normalised mean absolute error of the median is the mean of |median - reading| in points of
effective capacity (the readings and forecasts are shares of effective capacity, times 100), the
normalisation of experiment 750's `abs_err`.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Final

import e00761_report as rep761  # ty: ignore[unresolved-import]
import e00762_core as core
import e00762_gsp_run as run
import numpy as np
import polars as pl

Z_COUNTED: Final[float] = 2.498
"""The normal quantile of a two-sided interval at level 1 - 0.05/4 (four counted contrasts)."""
GAIN_THRESHOLD: Final[float] = -0.05
"""The port cost: a gain of at least this many points of CRPS (negative is better)."""
E2_MARGIN: Final[float] = 0.02
COLLAPSE_WEIGHT: Final[float] = 0.2
COLLAPSE_FOLDS: Final[int] = 5
SERIES_28: Final[int] = 28
COUNTED: Final[dict[str, dict[str, Any]]] = {
    "E1": {"pair": "A1-R", "window": "E1", "two_groups": False},
    "E2": {"pair": "A1-R", "window": "E2", "two_groups": False},
    "B1": {"pair": "B1-better", "window": "all", "two_groups": True},
    "D1": {"pair": "D1-R", "window": "d7_14", "two_groups": False},
}
TWO_GROUP_PAIRS: Final[frozenset[str]] = frozenset(
    {"B1-better", "B1-R_c", "M1st-R_c", "better-R_c"}
)
NO_JACKKNIFE_PAIRS: Final[frozenset[str]] = frozenset(
    {"FLOOR_a-FLOOR_a_better", "FLOOR_c-FLOOR_c_better", "M1st_D1-M1st"}
)
FLOOR_LABEL: Final[str] = (
    "seed-split averaging floor (test 4): arm R seeds 0 to 4 blended with seeds 5 to 9 on test 2's "
    "band grid of weights, on all of arm R's rows (not only the rows with a partner), "
    "minus the better half"
)


def scores_dir(*, block: str) -> Path:
    """Return the folder of a block's tables."""
    return run.DATA_DIR / f"scores_{block}"


def read_table(*, block: str, name: str) -> pl.DataFrame:
    """Return every scored month of one table of a block."""
    return pl.read_parquet(scores_dir(block=block) / name / "*.parquet")


def seed_thetas(
    *, jack: pl.DataFrame, scenario: str, pair: str, window: str, series: int
) -> np.ndarray:
    """Return the mean contrast with each seed deleted (scenario `R` or `M`), over scored months."""
    frame = (
        jack.filter(
            pl.col("scenario") == scenario,
            pl.col("del_seed") >= 0,
            pl.col("pair") == pair,
            pl.col("window") == window,
            pl.col("series") == series,
        )
        .group_by("del_seed")
        .agg(pl.col("diff_sum").sum(), pl.col("rows").sum())
        .sort("del_seed")
    )
    return (frame["diff_sum"] / frame["rows"]).to_numpy()


def contrast(
    *, jack: pl.DataFrame, pair: str, window: str, series: int, z: float = Z_COUNTED
) -> dict[str, Any]:
    """Return a contrast with its interval, and the number of origin months in which it is negative.

    Args:
        jack: The `jack` table.
        pair: `arm-control`, for example `A1-R`.
        window: The lead window.
        series: The series.
        z: The normal quantile of the interval.

    Returns:
        The point (points of CRPS), the data and seed standard errors, the interval, the number of
        origin months, how many of them are negative, and the monthly means.
    """
    blocks = (
        jack.filter(
            pl.col("scenario") == "R",
            pl.col("del_seed") == run.NO_DELETION,
            pl.col("pair") == pair,
            pl.col("window") == window,
            pl.col("series") == series,
        )
        .group_by("month")
        .agg(total=pl.col("diff_sum").sum(), count=pl.col("rows").sum())
        .filter(pl.col("count") > 0)
        .sort("month")
    )
    totals, counts = blocks["total"].to_numpy(), blocks["count"].to_numpy()
    if len(counts) == 0:
        return {"pair": pair, "window": window, "series": series, "point": math.nan}
    point = float(totals.sum() / counts.sum())
    se_data = rep761.block_se(totals=totals, counts=counts)
    seed_variance = 0.0
    if pair not in NO_JACKKNIFE_PAIRS:
        groups = ("R", "M") if pair in TWO_GROUP_PAIRS else ("R",)
        for scenario in groups:
            thetas = seed_thetas(
                jack=jack, scenario=scenario, pair=pair, window=window, series=series
            )
            if len(thetas) > 1:
                seed_variance += rep761.jackknife_variance(thetas=thetas)
    half = z * math.sqrt(se_data**2 + seed_variance)
    return {
        "pair": pair, "window": window, "series": series, "rows": int(counts.sum()),
        "n_blocks": len(counts), "point": point, "se_data": se_data,
        "se_seed": math.sqrt(seed_variance), "lower": point - half, "upper": point + half,
        "months_negative": int((totals < 0).sum()),
        "by_month": dict(zip(blocks["month"].to_list(), (totals / counts).tolist(), strict=True)),
    }  # fmt: skip


def gain_reading(*, result: dict[str, Any]) -> str:
    """Return the plan's reading of a gain contrast (E1, B1, D1)."""
    if result["upper"] < 0:
        return "gain" if result["point"] <= GAIN_THRESHOLD else "small gain"
    if result["lower"] > 0:
        return "harm"
    return "no gain"


def null_check(*, block: str) -> dict[str, Any]:
    """Return how A1's E1 change compares with the permutation null, per series."""
    null = read_table(block=block, name="null")
    jack = read_table(block=block, name="jack")
    out = {}
    for series in run.SERIES:
        pooled = (
            null.filter(pl.col("series") == series)
            .group_by("perm")
            .agg(diff=pl.col("diff_sum").sum(), rows=pl.col("rows").sum())
            .with_columns(change=pl.col("diff") / pl.col("rows"))
        )["change"].to_numpy()
        actual = contrast(jack=jack, pair="A1-R", window="E1", series=series)["point"]
        low, high = np.percentile(pooled, [2.5, 97.5])
        out[str(series)] = {
            "a1_change": actual, "null_p2_5": float(low), "null_p97_5": float(high),
            "null_mean": float(pooled.mean()), "beyond_null": bool(actual < low),
        }  # fmt: skip
    return out


def collapsed(*, fits: pl.DataFrame) -> dict[str, Any]:
    """Return whether test 2's weight on M1-st collapsed at series 28 (plan's label)."""
    weights = (
        fits.filter(
            pl.col("series") == SERIES_28,
            pl.col("test") == "2",
            pl.col("name").str.starts_with("blend_w_"),
        )
        .group_by("month")
        .agg(top=pl.col("value").max())
        .sort("month")
    )
    low = int((weights["top"] < COLLAPSE_WEIGHT).sum())
    return {
        "folds_with_every_weight_below_0_2": low, "folds": weights.height,
        "collapsed": low >= COLLAPSE_FOLDS,
        "max_weight_by_month": dict(
            zip(weights["month"].to_list(), weights["top"].to_list(), strict=True)
        ),
    }  # fmt: skip


def test_verdict(
    *,
    gates_ok: bool,
    reading: str,
    e2_ok: bool | None,
    sealed_point: float | None,
    collapsed_: bool,
    has_sealed_readout: bool,
) -> tuple[str, str]:
    """Return a test's verdict and its label, by the plan's first-row-that-applies rule.

    Args:
        gates_ok: Whether the perturbation checks and the reproduction gates passed.
        reading: The gain reading of the counted contrast.
        e2_ok: Whether E2 holds (None for tests that have no E2).
        sealed_point: The sealed block's point for the same contrast, or None if not run.
        collapsed_: Whether test 2's weight collapsed.
        has_sealed_readout: Whether the test has a sealed readout (tests 1 and 4; test 2 has none).

    Returns:
        The verdict and its label. A test that would reach `supported` or `partly supported` by its
        sealed sign, and whose sealed result is missing, returns `pending`.
    """
    if not gates_ok:
        return "invalid", "invalid"
    if collapsed_ or reading in ("no gain", "harm"):
        # Row 4: the contrast reads "no gain" or "harm", or test 2 is labelled "collapsed".
        return "not supported", "not supported"
    gain_holds = reading == "gain" and e2_ok is not False
    if gain_holds and not has_sealed_readout:
        return "partly supported", "supported, unconfirmed, no port"
    if gain_holds and sealed_point is None:
        return "pending", "development: gain"
    if gain_holds and sealed_point is not None and sealed_point < 0:
        return "supported", "supported"
    return "partly supported", "partly supported"


def experiment_verdict(*, verdicts: dict[str, tuple[str, str]]) -> str:
    """Return the experiment's verdict from tests 1, 2, and 4 (test 3 never sets it).

    The verdict is `pending` while any test is pending (and no test is invalid).
    """
    if any(v[0] == "invalid" for v in verdicts.values()):
        return "invalid"
    if any(v[0] == "pending" for v in verdicts.values()):
        return "pending"
    full = all(v[1] in ("supported", "supported, unconfirmed, no port") for v in verdicts.values())
    if full:
        return "supported"
    if any(v[0] in ("supported", "partly supported") for v in verdicts.values()):
        return "partly supported"
    return "not supported"


def arm_table(*, summary: pl.DataFrame) -> pl.DataFrame:
    """Return CRPS, nMAE of the median, and q05-q95 coverage per arm, series, universe, and band."""
    return (
        summary.group_by(["universe", "series", "arm", "window"])
        .agg(
            rows=pl.col("rows").sum(),
            crps=pl.col("crps_sum").sum() / pl.col("rows").sum(),
            nmae=pl.col("abs_err_sum").sum() / pl.col("rows").sum(),
            coverage=pl.col("in90_sum").sum() / pl.col("rows").sum(),
        )
        .sort(["universe", "series", "arm", "window"])
    )


def seam_table(*, seam: pl.DataFrame) -> pl.DataFrame:
    """Return the seam excess at 12:00 UTC per arm, series, and universe."""
    return (
        seam.group_by(["universe", "series", "arm"])
        .agg(seam_excess=pl.col("seam_excess_sum").sum() / pl.col("windows").sum())
        .sort(["universe", "series", "arm"])
    )


def issue_table(*, issue: pl.DataFrame) -> pl.DataFrame:
    """Return the median absolute change of the q50 between consecutive issues, per arm and band."""
    bands = [(name, lo, hi) for name, (lo, hi) in zip(core.BAND_NAMES, core.BANDS_H, strict=True)]
    frames = []
    for name, lo, hi in [("all", 0.0, 1e9), *bands]:
        frames.append(
            issue.filter(pl.col("lead_h") >= lo, pl.col("lead_h") < hi)
            .group_by(["universe", "series", "arm"])
            .agg(median_change=pl.col("change").median(), rows=pl.len())
            .with_columns(window=pl.lit(name))
        )
    return pl.concat(frames).sort(["universe", "series", "arm", "window"])


TABLE_KEYS: Final[tuple[str, ...]] = (
    "pair", "series", "window", "rows", "point", "lower", "upper", "months_negative", "n_blocks",
)  # fmt: skip


def flat_table(*, records: list[dict[str, Any]]) -> pl.DataFrame:
    """Return the printable columns of contrast records (a missing field becomes null)."""
    return pl.DataFrame(
        [{k: r.get(k) for k in TABLE_KEYS} for r in records], infer_schema_length=None
    )


def floor_readouts(*, jack: pl.DataFrame) -> list[dict[str, Any]]:
    """Return the seed-split averaging floor of test 4 per series and lead window."""
    out = []
    for series in run.SERIES:
        for window in ("all", "E1", *core.BAND_NAMES):
            result = contrast(
                jack=jack, pair="FLOOR_a-FLOOR_a_better", window=window, series=series
            )
            out.append({"label": FLOOR_LABEL, **result})
    return out


def d1_m1_readouts(*, jack: pl.DataFrame) -> list[dict[str, Any]]:
    """Return D1's recipe on M1-st (reported, not counted) per series and lead window."""
    return [
        contrast(jack=jack, pair="M1st_D1-M1st", window=window, series=series)
        for series in run.SERIES
        for window in ("all", "d7_14", *core.BAND_NAMES)
    ]


def plain_terms(*, jack: pl.DataFrame) -> pl.DataFrame:
    """Return every pair's CRPS change and interval per series and lead band (uncounted)."""
    pairs = sorted(jack["pair"].unique().to_list())
    records = []
    for pair in pairs:
        for series in run.SERIES:
            for window in ("all", *core.BAND_NAMES):
                result = contrast(jack=jack, pair=pair, window=window, series=series)
                if "lower" in result:
                    records.append(
                        {
                            k: result[k]
                            for k in (
                                "pair",
                                "series",
                                "window",
                                "rows",
                                "point",
                                "lower",
                                "upper",
                                "months_negative",
                                "n_blocks",
                            )
                        }
                    )
    return pl.DataFrame(records)


def sealed_points(*, block_dir: Path) -> dict[str, float] | None:
    """Return the sealed block's point for E1 and D1 at series 28, or None if it was not run."""
    if not (block_dir / "jack").exists():
        return None
    jack = pl.read_parquet(block_dir / "jack" / "*.parquet")
    out = {}
    for name in ("E1", "E2", "D1"):
        spec = COUNTED[name]
        out[name] = contrast(jack=jack, pair=spec["pair"], window=spec["window"], series=SERIES_28)[
            "point"
        ]
    return out


def report() -> int:
    """Print every reading and write `verdict.json`; return the exit code."""
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(250)
    dev_dir = scores_dir(block="dev")
    gates = json.loads((dev_dir / "gates.json").read_text())
    jack = read_table(block="dev", name="jack")
    counted = {
        name: contrast(jack=jack, pair=spec["pair"], window=spec["window"], series=SERIES_28)
        for name, spec in COUNTED.items()
    }
    readings = {name: gain_reading(result=counted[name]) for name in ("E1", "B1", "D1")}
    e2_ok = counted["E2"]["upper"] < E2_MARGIN
    collapse = collapsed(fits=read_table(block="dev", name="fits"))
    nulls = null_check(block="dev")
    sealed = sealed_points(block_dir=scores_dir(block="sealed"))
    ok = bool(gates["passed"])
    verdicts = {
        "test_1": test_verdict(
            gates_ok=ok, reading=readings["E1"], e2_ok=e2_ok,
            sealed_point=None if sealed is None else sealed["E1"], collapsed_=False,
            has_sealed_readout=True,
        ),
        "test_2": test_verdict(
            gates_ok=ok, reading=readings["B1"], e2_ok=None, sealed_point=None,
            collapsed_=collapse["collapsed"], has_sealed_readout=False,
        ),
        "test_4": test_verdict(
            gates_ok=ok, reading=readings["D1"], e2_ok=None,
            sealed_point=None if sealed is None else sealed["D1"], collapsed_=False,
            has_sealed_readout=True,
        ),
    }  # fmt: skip
    verdict = experiment_verdict(verdicts=verdicts)
    summary = read_table(block="dev", name="summary")
    print(
        json.dumps({"counted": counted, "readings": readings, "e2_non_inferior": e2_ok}, indent=1)
    )
    print(f"permutation null (series, E1): {json.dumps(nulls, indent=1)}")
    print(f"test 2 collapse: {json.dumps(collapse, indent=1)}")
    print(f"sealed points: {sealed}")
    floor = floor_readouts(jack=jack)
    print(f"{FLOOR_LABEL}:\n{flat_table(records=floor)}")
    d1_m1 = d1_m1_readouts(jack=jack)
    print(f"D1 on the stitched M1 (reported, not counted):\n{flat_table(records=d1_m1)}")
    print(arm_table(summary=summary))
    print(seam_table(seam=read_table(block="dev", name="seam")))
    print(issue_table(issue=read_table(block="dev", name="issue")))
    print(plain_terms(jack=jack))
    rows = summary.filter(
        pl.col("window") == "all", pl.col("arm") == "R", pl.col("series") == SERIES_28
    )
    by_universe = rows.group_by("universe").agg(rows=pl.col("rows").sum())
    print(f"rows of arm R at series 28 (R minus R_covered = rows with no partner):\n{by_universe}")
    print(f"gates passed: {ok}; test verdicts {verdicts}; experiment verdict: {verdict}")
    (dev_dir / "verdict.json").write_text(
        json.dumps(
            {
                "counted": counted,
                "readings": readings,
                "e2_non_inferior": e2_ok,
                "null": nulls,
                "collapse": collapse,
                "sealed_points": sealed,
                "seed_split_averaging_floor": floor,
                "d1_on_m1_stitched": d1_m1,
                "test_verdicts": verdicts,
                "verdict": verdict,
                "gates_passed": ok,
            },
            indent=1,
            default=float,
        )
    )
    return 0


def main() -> None:
    """Run the report."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    raise SystemExit(report())


if __name__ == "__main__":
    main()
