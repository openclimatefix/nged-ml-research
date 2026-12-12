"""Experiment 793: score every arm and benchmark, read the planned contrasts, and print the report.

Rows. A national row is scored where INDO and NESO's 09:00 UTC forecast both exist for the hour
and the GAM forecast it; every arm at an origin is scored on the same rows. Errors are absolute
errors in MW against INDO.

Contrasts (09:00 UTC, 97.5% intervals over 20,000 resamples of whole months, with a t-test over
the monthly mean differences), through experiment 778's `contrast`:

- C1: `gk` minus 1.25 times `neso` (the verdict);
- C2: `gk` minus `g`.

Each is also read with two sensitivity resamplings that change no verdict: months resampled within
their season, and blocks of 3 consecutive months. The report also prints the paired 95% interval
half-width of every pair of arms, the predictions P1 to P5 against their ranges, the regional
benchmarks per group on SF, on R3, and on the rows whose estimated share is under 5%, and the
`GK-era5` check.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_score.py [--smoke]
```
"""

import argparse
import itertools
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_score import contrast, t_interval
from e00793_gate import gate_or_smoke
from e00793_settings import EXPERIMENT_DIR, GB_793

NATIONAL_ARMS: Final[tuple[str, ...]] = (
    "gk",
    "g",
    "neso",
    "neso_debiased",
    "last_week",
    "climatology",
)
GATE_ARM: Final[str] = "neso_x1_25"
PREDICTIONS: Final[dict[str, tuple[float, float]]] = {
    "P1 NESO hourly MAE, MW": (550.0, 800.0),
    "P2 GK MAE over NESO MAE": (1.05, 1.30),
    "P3 filter gain over G, percent": (5.0, 15.0),
    "P4 debiased NESO against NESO, percent": (-3.0, 3.0),
    "P5 climatology MAE over NESO MAE": (3.0, 8.0),
}
SEASONS: Final[dict[int, str]] = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "autumn",
    10: "autumn",
    11: "autumn",
}
LOW_ESTIMATE_SHARE: Final[float] = 0.05
SEED: Final[int] = 793


def scored_rows(*, root: Path, origin: str) -> pl.DataFrame:
    """Join the GAM's and the benchmarks' forecasts of one origin on the scored rows.

    Args:
        root: The experiment's data folder (or the smoke folder).
        origin: The origin's name.

    Returns:
        One row per scored hour with every arm, `fold_month`, and `season`.

    Raises:
        ValueError: If an arm is missing on a scored row.
    """
    gam = pl.read_parquet(root / "fits" / f"gam_{origin}.parquet").select("time", "g", "gk", "temp")
    bench = pl.read_parquet(root / "benchmarks" / f"national_{origin}.parquet")
    headline = pl.read_parquet(
        root / "benchmarks" / f"national_{GB_793.headline.name}.parquet", columns=["time", "scored"]
    ).rename({"scored": "scored_headline"})
    rows = (
        bench.join(gam, on="time", how="inner")
        .join(headline, on="time", how="left")
        .filter(pl.col("scored_headline") & pl.col("target").is_not_null())
    )
    missing = rows.filter(pl.any_horizontal(pl.col(arm).is_null() for arm in NATIONAL_ARMS))
    if missing.height:
        msg = f"{origin}: {missing.height} scored rows lack an arm"
        raise ValueError(msg)
    return rows.with_columns(
        season=pl.col("local_date").dt.month().replace_strict(SEASONS, return_dtype=pl.String)
    )


def metrics(*, rows: pl.DataFrame, arms: tuple[str, ...], actual: str = "target") -> pl.DataFrame:
    """Return the MAE, MAPE, normalised MAE, and mean error of each arm over the rows."""
    return pl.DataFrame(
        [
            {
                "arm": arm,
                "hours": rows.height,
                "mae_mw": rows.select((pl.col(arm) - pl.col(actual)).abs().mean()).item(),
                "mape_pct": rows.select(
                    ((pl.col(arm) - pl.col(actual)).abs() / pl.col(actual).abs()).mean() * 100
                ).item(),
                "nmae_pct": rows.select(
                    (pl.col(arm) - pl.col(actual)).abs().mean() / pl.col(actual).abs().mean() * 100
                ).item(),
                "mean_error_mw": rows.select((pl.col(arm) - pl.col(actual)).mean()).item(),
            }
            for arm in arms
        ],
        schema_overrides={"hours": pl.Int64},
    )


def losses(*, rows: pl.DataFrame, block: str) -> pl.DataFrame:
    """Return every arm's per-row loss, plus `neso_x1_25`, in `studies.bootstrap`'s layout.

    Args:
        rows: The scored rows of one origin.
        block: The resampling block column.

    Returns:
        Columns `arm`, `site`, `time`, `seed`, `month`, and `loss`.
    """
    frames = [
        rows.select(
            arm=pl.lit(arm),
            site=pl.lit("national"),
            time="time",
            seed=pl.lit(0),
            month=pl.col(block).cast(pl.String),
            loss=(pl.col(arm) - pl.col("target")).abs(),
        )
        for arm in NATIONAL_ARMS
    ]
    frames.append(
        rows.select(
            arm=pl.lit(GATE_ARM),
            site=pl.lit("national"),
            time="time",
            seed=pl.lit(0),
            month=pl.col(block).cast(pl.String),
            loss=GB_793.gate_factor * (pl.col("neso") - pl.col("target")).abs(),
        )
    )
    return pl.concat(frames)


def seasonal_bootstrap(
    *, rows: pl.DataFrame, treatment: str, reference: str, level: float, n_resamples: int
) -> tuple[float, float]:
    """Return a bootstrap interval of the mean difference, resampling months within seasons.

    Args:
        rows: The scored rows with `fold_month` and `season`.
        treatment: The treatment arm (`neso_x1_25` allowed).
        reference: The reference arm.
        level: The coverage, percent.
        n_resamples: Resamples.

    Returns:
        The lower and upper bounds, MW.
    """
    loss = losses(rows=rows, block="fold_month")
    paired = (
        loss.filter(pl.col("arm") == treatment)
        .select("time", "month", treatment="loss")
        .join(loss.filter(pl.col("arm") == reference).select("time", reference="loss"), on="time")
        .group_by("month")
        .agg(total=(pl.col("treatment") - pl.col("reference")).sum(), hours=pl.len())
        .with_columns(season=pl.col("month").str.slice(5, 2).cast(pl.Int64).replace_strict(SEASONS))
    )
    generator = np.random.default_rng(SEED)
    totals = np.zeros(n_resamples)
    hours = np.zeros(n_resamples)
    for _, group in paired.group_by("season"):
        values, counts = group["total"].to_numpy(), group["hours"].to_numpy()
        picks = generator.integers(0, values.size, size=(n_resamples, values.size))
        totals += values[picks].sum(axis=1)
        hours += counts[picks].sum(axis=1)
    means = totals / hours
    tail = (100.0 - level) / 2.0
    return float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))


def read_contrasts(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return C1 and C2 with their verdicts and both sensitivity readings."""
    level = GB_793.contrast_level
    blocks3 = rows.with_columns(
        block3=(
            (
                pl.col("fold_month").str.slice(0, 4).cast(pl.Int64) * 12
                + pl.col("fold_month").str.slice(5, 2).cast(pl.Int64)
                - 1
            )
            // 3
        ).cast(pl.String)
    )
    out = []
    for name, treatment, reference in (("C1", "gk", GATE_ARM), ("C2", "gk", "g")):
        main = contrast(
            loss=losses(rows=rows, block="fold_month"),
            treatment=treatment,
            reference=reference,
            level=level,
        )
        seasonal = seasonal_bootstrap(
            rows=rows,
            treatment=treatment,
            reference=reference,
            level=level,
            n_resamples=GB_793.n_resamples,
        )
        three = contrast(
            loss=losses(rows=blocks3, block="block3"),
            treatment=treatment,
            reference=reference,
            level=level,
        )
        out.append(
            {
                "contrast": name,
                **main,
                "season_lower_mw": seasonal[0],
                "season_upper_mw": seasonal[1],
                "block3_lower_mw": three["bootstrap_lower_mw"],
                "block3_upper_mw": three["bootstrap_upper_mw"],
            }
        )
    return pl.DataFrame(out)


def half_widths(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the paired 95% t-interval half-width of every pair of arms, MW."""
    loss = losses(rows=rows, block="fold_month")
    out = []
    for first, second in itertools.combinations(NATIONAL_ARMS, 2):
        lower, upper = t_interval(
            loss=loss, treatment=first, reference=second, level=GB_793.resolution_level
        )
        out.append({"first": first, "second": second, "half_width_mw": (upper - lower) / 2})
    return pl.DataFrame(out)


def predictions(*, overall: pl.DataFrame) -> pl.DataFrame:
    """Return P1 to P5 against their ranges."""
    mae = dict(overall.select("arm", "mae_mw").iter_rows())
    values = {
        "P1 NESO hourly MAE, MW": mae["neso"],
        "P2 GK MAE over NESO MAE": mae["gk"] / mae["neso"],
        "P3 filter gain over G, percent": (1 - mae["gk"] / mae["g"]) * 100,
        "P4 debiased NESO against NESO, percent": (mae["neso_debiased"] / mae["neso"] - 1) * 100,
        "P5 climatology MAE over NESO MAE": mae["climatology"] / mae["neso"],
    }
    return pl.DataFrame(
        [
            {
                "prediction": name,
                "value": value,
                "low": PREDICTIONS[name][0],
                "high": PREDICTIONS[name][1],
                "within": PREDICTIONS[name][0] <= value <= PREDICTIONS[name][1],
            }
            for name, value in values.items()
        ]
    )


def regional_scores(*, root: Path, origin: str) -> pl.DataFrame:
    """Return the regional benchmarks' MAE per group on SF, R3, and low-estimate rows."""
    frame = pl.read_parquet(root / "benchmarks" / f"regional_{origin}.parquet")
    slices = {
        "sf": (pl.col("sf_mw").is_not_null(), "sf_mw"),
        "r3": (pl.col("r3_mw").is_not_null(), "r3_mw"),
        "low_estimate_sf": (pl.col("estimated_share") < LOW_ESTIMATE_SHARE, "sf_mw"),
    }
    out = []
    for name, (mask, actual) in slices.items():
        part = frame.filter(
            mask & pl.col("last_week").is_not_null() & pl.col("climatology").is_not_null()
        )
        for (group,), rows in part.group_by("gsp_group"):
            scored = metrics(rows=rows, arms=("last_week", "climatology"), actual=actual)
            out.append(scored.with_columns(slice=pl.lit(name), gsp_group=pl.lit(group)))
    return pl.concat(out).sort("slice", "gsp_group", "arm") if out else pl.DataFrame()


def main() -> None:
    """Score every origin and print the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, marker="smoke_review")
    source = root if args.smoke else EXPERIMENT_DIR
    out = root / "scores"
    out.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(20)
    for origin in GB_793.origins:
        rows = scored_rows(root=source, origin=origin.name)
        overall = metrics(rows=rows, arms=NATIONAL_ARMS)
        overall.write_parquet(out / f"metrics_{origin.name}.parquet")
        print(f"## Origin {origin.name}: {rows.height} scored hours\n{overall}")
        if "neso_0930" in rows.columns:
            print(metrics(rows=rows, arms=("neso_0930",)))
        if origin == GB_793.headline:
            contrasts = read_contrasts(rows=rows)
            contrasts.write_parquet(out / "contrasts.parquet")
            print(contrasts)
            print(predictions(overall=overall))
            print(half_widths(rows=rows))
            check_path = source / "fits" / f"gam_{origin.name}_era5_check.parquet"
            if check_path.exists():
                check = pl.read_parquet(check_path).select("time", gk_era5="gk")
                joined = rows.join(check, on="time", how="inner")
                print(metrics(rows=joined, arms=("gk", "gk_era5")))
        regional = regional_scores(root=source, origin=origin.name)
        regional.write_parquet(out / f"regional_{origin.name}.parquet")
        print(regional)


if __name__ == "__main__":
    main()
