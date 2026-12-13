"""Score experiment 794's matched windows by the decision rule in `result.md`.

Reads `matched.parquet` (`e00794_match.py`), computes each product's bias against the station by
station-month and clear-sky-index bin, the year-on-year change D_p, block-bootstrap intervals,
the gate, leave-one-station-out and station-drift checks, and the verdict. This file holds no
threshold the plan does not state: F is 1% of the pooled matched station mean, the bins have
fixed edges, and the bootstrap resamples 7-day blocks of days 20,000 times at 95%, jointly across
stations and separately for each year.

Run: `taskset -c 18-23 env OMP_NUM_THREADS=1 .venv/bin/python
ml-experiments/00794-*/e00794_analyse.py`
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00794-surface-irradiance-drift-of-ens-and-cams"
DATA_DIR: Final[Path] = (
    Path(".claude/scratch/794_smoke")
    if os.environ.get("E00794_SMOKE") == "1"
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
RESAMPLES: Final[int] = 20_000
SEED: Final[int] = 794
LEVEL: Final[float] = 95.0
BIN_EDGES: Final[tuple[float, ...]] = (0.2, 0.4, 0.6, 0.8)
N_BINS: Final[int] = 5
MONTHS: Final[tuple[int, ...]] = (4, 5, 6, 7, 8, 9, 10)
FLOOR_SHARE: Final[float] = 0.01
BLOCK_DAYS: Final[int] = 7
PRODUCTS: Final[tuple[str, ...]] = ("ens", "cams", "sarah", "era5")
SENSITIVITY_PRODUCTS: Final[tuple[str, ...]] = ("ens3", "sarah3", "era53")
DRIFT_FLAG_SHARE_OF_F: Final[float] = 1.0
D2_TOLERANCE: Final[float] = 0.01


def load(*, flag6_only: bool = False, reliable_only: bool = False) -> pl.DataFrame:
    """Return daytime windows with every product present, for the Apr to Oct months of 2024-2026."""
    frame = pl.read_parquet(DATA_DIR / "matched.parquet").with_columns(
        year=pl.col("window_end").dt.offset_by("-1s").dt.year(),
        month=pl.col("window_end").dt.offset_by("-1s").dt.month(),
        doy=pl.col("window_end").dt.offset_by("-1s").dt.ordinal_day(),
    )
    frame = frame.filter(
        (pl.col("elevation") >= 5.0)
        & (pl.col("members") == 51)
        & (pl.col("nulls") == 0)
        & pl.col("month").is_in(list(MONTHS))
    ).with_columns(
        k=(pl.col("station") / pl.col("clear_sky")).clip(0.0, None),
    )
    if flag6_only:
        frame = frame.filter(pl.col("flag6") == 1.0)
    if reliable_only:
        frame = frame.filter(pl.col("reliability") == 1.0)
    return frame.with_columns(bin=sum((pl.col("k") >= edge).cast(pl.Int64) for edge in BIN_EDGES))


class Cells:
    """Per year, block, and (site, month, bin) cell: counts and sums of each tracked series."""

    def __init__(
        self,
        *,
        frame: pl.DataFrame,
        series: dict[str, pl.Expr],
        years: tuple[int, int],
        one_bin: bool = False,
    ) -> None:
        """Bin the frame's rows into cells and sum each series per year and block."""
        self.names = list(series)
        self.sites = sorted(frame["site"].unique().to_list())
        months = sorted(frame["month"].unique().to_list())
        self.cells = [(s, m, b) for s in self.sites for m in months for b in range(N_BINS)]
        index = {c: i for i, c in enumerate(self.cells)}
        self.station_of_cell = np.array([self.sites.index(c[0]) for c in self.cells])
        self.bin_of_cell = np.array([c[2] for c in self.cells])
        self.years = years
        self.blocks = 53
        self.count = np.zeros((2, self.blocks, len(self.cells)))
        self.sums = {n: np.zeros((2, self.blocks, len(self.cells))) for n in self.names}
        data = frame.with_columns(
            block=(pl.col("doy") // BLOCK_DAYS).cast(pl.Int64),
            **{f"_{n}": e for n, e in series.items()},
        )
        for y_index, year in enumerate(years):
            part = data.filter(pl.col("year") == year)
            for r in part.iter_rows(named=True):
                c = index[(r["site"], r["month"], 0 if one_bin else r["bin"])]
                self.count[y_index, r["block"], c] += 1
                for n in self.names:
                    self.sums[n][y_index, r["block"], c] += r[f"_{n}"]

    def draw(self, *, rng: np.random.Generator, draws: int) -> np.ndarray:
        """Return block multiplicities, shape (2, draws, blocks), resampled per year."""
        out = np.zeros((2, draws, self.blocks))
        for y in range(2):
            present = np.flatnonzero(self.count[y].sum(axis=1) > 0)
            picks = rng.choice(present, size=(draws, len(present)))
            for k in range(len(present)):
                np.add.at(out[y], (np.arange(draws), picks[:, k]), 1.0)
        return out

    def cell_means(
        self, *, weights: np.ndarray | None, keep: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Return the cell means per year, shape (2, draws, cells); NaN where a cell is empty."""
        w = np.ones((2, 1, self.blocks)) if weights is None else weights
        n = np.einsum("ydb,ybc->ydc", w, self.count)
        out = {}
        for name in self.names:
            s = np.einsum("ydb,ybc->ydc", w, self.sums[name])
            with np.errstate(invalid="ignore", divide="ignore"):
                m = np.where(n > 0, s / n, np.nan)
            if keep is not None:
                m[:, :, ~keep] = np.nan
            out[name] = m
        out["_n"] = n
        return out

    def bin_means(self, *, means: dict[str, np.ndarray], name: str) -> np.ndarray:
        """Average cell means over (site, month) cells in each bin: shape (2, draws, bins)."""
        m = means[name]
        out = np.full((m.shape[0], m.shape[1], N_BINS), np.nan)
        for b in range(N_BINS):
            sel = self.bin_of_cell == b
            with np.errstate(invalid="ignore"):
                out[:, :, b] = np.nanmean(np.where(sel[None, None, :], m, np.nan), axis=2)
        return out

    def bin_shares(self, *, means: dict[str, np.ndarray]) -> np.ndarray:
        """Pooled share of rows per bin over both years: shape (draws, bins)."""
        n = means["_n"].sum(axis=0)
        out = np.stack([n[:, self.bin_of_cell == b].sum(axis=1) for b in range(N_BINS)], axis=1)
        return out / out.sum(axis=1, keepdims=True)


def shares_over_valid(*, shares: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Renormalise the bin shares over the bins where every compared number exists."""
    weights = np.where(valid, shares, 0.0)
    return weights / weights.sum(axis=-1, keepdims=True)


def estimates(
    *, cells: Cells, weights: np.ndarray | None, keep: np.ndarray | None, raw: bool
) -> dict[str, np.ndarray]:
    """Return D_p (second year minus first year) for each series, per bootstrap draw.

    With `raw` the cells must come from a `Cells` built with `one_bin=True`, so that every
    station-month is averaged equally over all its rows.
    """
    means = cells.cell_means(weights=weights, keep=keep)
    out: dict[str, np.ndarray] = {}
    if raw:
        for name in cells.names:
            with np.errstate(invalid="ignore"):
                y = np.nanmean(means[name], axis=2)
            out[name] = y[1] - y[0]
        return out
    shares = cells.bin_shares(means=means)
    per_bin = {name: cells.bin_means(means=means, name=name) for name in cells.names}
    for name in cells.names:
        d = per_bin[name][1] - per_bin[name][0]
        out[name] = np.nansum(shares_over_valid(shares=shares, valid=~np.isnan(d)) * d, axis=1)
    return out


def interval(*, draws: np.ndarray) -> list[float]:
    """Return the central `LEVEL`% interval of the draws."""
    tail = (100.0 - LEVEL) / 2.0
    return [float(x) for x in np.nanpercentile(draws, [tail, 100.0 - tail])]


def verdict(*, e: float, ie: list[float], c: float, ic: list[float], floor: float) -> str:
    """Return the letter verdict of clauses (d1), (a), (b), (c), (e) for one set of numbers."""
    if (ie[0] > 0 and e >= floor) or (ic[1] < 0 and c <= -floor):
        return "d1"
    ens_down = ie[1] < 0 and e <= -floor
    cams_up = ic[0] > 0 and c >= floor
    if ens_down and cams_up:
        return "c"
    if ens_down and c < floor:
        return "a"
    if cams_up and e > -floor:
        return "b"
    return "e"


def gate_fall(*, cells: Cells, weights: np.ndarray | None, raw: bool) -> np.ndarray:
    """Return the fall of the ENS-to-CAMS ratio from the first to the second year, in percent."""
    means = cells.cell_means(weights=weights, keep=None)
    if raw:
        e = np.nanmean(means["ens"], axis=2)
        c = np.nanmean(means["cams"], axis=2)
    else:
        shares = cells.bin_shares(means=means)
        eb = cells.bin_means(means=means, name="ens")
        cb = cells.bin_means(means=means, name="cams")
        valid = ~(np.isnan(eb).any(axis=0) | np.isnan(cb).any(axis=0))
        sh = shares_over_valid(shares=shares, valid=valid)
        e = np.nansum(sh[None] * eb, axis=2)
        c = np.nansum(sh[None] * cb, axis=2)
    ratio = e / c
    return 100.0 * (ratio[0] - ratio[1]) / ratio[0]


def series_of_rule() -> dict[str, pl.Expr]:
    """Return the series the decision rule tracks, as expressions over the matched columns."""
    series = {
        f"bias_{p}": pl.col(p) - pl.col("station") for p in (*PRODUCTS, *SENSITIVITY_PRODUCTS)
    }
    series |= {f"{p}_minus_era5": pl.col(p) - pl.col("era5") for p in ("ens", "cams", "sarah")}
    series |= {
        "ens_minus_cams": pl.col("ens") - pl.col("cams"),
        "ens": pl.col("ens"),
        "cams": pl.col("cams"),
        "station": pl.col("station"),
    }
    return series


def core(
    *, complete: pl.DataFrame, years: tuple[int, int], floor: float, seed: int, intervals: bool
) -> dict[str, Any]:
    """Estimate every D_p, the gate, and the clauses on complete windows.

    With `intervals` false only point estimates are returned (used for the station-level D).
    """
    series = series_of_rule()
    cells = Cells(frame=complete, series=series, years=years)
    cells_raw = Cells(frame=complete, series=series, years=years, one_bin=True)
    out: dict[str, Any] = {"cells": cells}
    point = estimates(cells=cells, weights=None, keep=None, raw=False)
    point_raw = estimates(cells=cells_raw, weights=None, keep=None, raw=True)
    out["point"] = {n: float(v[0]) for n, v in point.items()}
    out["point_raw"] = {n: float(v[0]) for n, v in point_raw.items()}
    if not intervals:
        return out
    draws = cells.draw(rng=np.random.default_rng(seed), draws=RESAMPLES)
    boot = estimates(cells=cells, weights=draws, keep=None, raw=False)
    boot_raw = estimates(cells=cells_raw, weights=draws, keep=None, raw=True)
    out["interval"] = {n: interval(draws=v) for n, v in boot.items()}
    out["interval_raw"] = {n: interval(draws=v) for n, v in boot_raw.items()}
    gate: dict[str, Any] = {}
    for is_raw, source in ((False, cells), (True, cells_raw)):
        falls = np.concatenate(
            [
                gate_fall(cells=source, weights=draws[:, lo : lo + 2000], raw=is_raw)
                for lo in range(0, RESAMPLES, 2000)
            ]
        )
        ci = interval(draws=falls)
        gate["raw" if is_raw else "adjusted"] = {
            "fall_percent": float(gate_fall(cells=source, weights=None, raw=is_raw)[0]),
            "interval": ci,
            "passes": bool(ci[0] > 0),
        }
    out["gate"] = gate
    out["clause"] = verdict(
        e=out["point"]["bias_ens"],
        ie=out["interval"]["bias_ens"],
        c=out["point"]["bias_cams"],
        ic=out["interval"]["bias_cams"],
        floor=floor,
    )
    raw_clause = verdict(
        e=out["point_raw"]["bias_ens"],
        ie=out["interval_raw"]["bias_ens"],
        c=out["point_raw"]["bias_cams"],
        ic=out["interval_raw"]["bias_cams"],
        floor=floor,
    )
    out["clause_raw"] = raw_clause if gate["raw"]["passes"] else "gate-fails"
    return out


COMPLETE_COLUMNS: Final[list[str]] = [
    "station",
    "cams",
    "sarah",
    "era5",
    "ens",
    "ens3",
    "sarah3",
    "era53",
    "clear_sky",
]


def run_rule(
    *, frame: pl.DataFrame, seed: int, years: tuple[int, int] = (2024, 2025)
) -> dict[str, Any]:
    """Apply the plan's decision rule to the complete windows of two years.

    Args:
        frame: The matched table, one row per station window.
        seed: The seed of the block bootstrap.
        years: The first and second year to compare.

    Returns:
        The report: D by product (adjusted and raw), the gate, the clauses, the leave-one-station
        -out clauses (each a rerun without that station), the station-level D, the flagged
        stations, and the verdict.
    """
    complete = frame.filter(pl.col("year").is_in(list(years))).drop_nulls(COMPLETE_COLUMNS)
    s = float(complete["station"].mean())  # ty: ignore[invalid-argument-type]
    floor = FLOOR_SHARE * s
    main_run = core(complete=complete, years=years, floor=floor, seed=seed, intervals=True)
    report: dict[str, Any] = {
        "rows_by_year": {
            str(r["year"]): r["len"]
            for r in complete.group_by("year").len().sort("year").to_dicts()
        },
        "pooled_station_mean_w_m2": s,
        "F_w_m2": round(floor, 1),
        "D": {
            n: {
                "adjusted": [main_run["point"][n], main_run["interval"][n]],
                "raw": [main_run["point_raw"][n], main_run["interval_raw"][n]],
            }
            for n in main_run["point"]
        },
        "D_percent_of_station_mean": {
            p: [
                100.0 * main_run["point"][f"bias_{p}"] / s,
                [100.0 * x / s for x in main_run["interval"][f"bias_{p}"]],
            ]
            for p in PRODUCTS
        },
        "gate": main_run["gate"],
        "adjusted_clause": main_run["clause"],
        "raw_clause": main_run["clause_raw"],
    }
    residual = (
        main_run["point"]["bias_ens"]
        - main_run["point"]["bias_cams"]
        - main_run["point"]["ens_minus_cams"]
    )
    report["d2_residual_w_m2"] = residual
    report["d2_fires"] = abs(residual) > D2_TOLERANCE
    loso: dict[str, str] = {}
    station_d: dict[str, dict[str, float]] = {}
    for i, site in enumerate(main_run["cells"].sites):
        without = core(
            complete=complete.filter(pl.col("site") != site),
            years=years,
            floor=floor,
            seed=seed + 100 + i,
            intervals=True,
        )
        loso[site] = without["clause"] if without["gate"]["adjusted"]["passes"] else "gate-fails"
        alone = core(
            complete=complete.filter(pl.col("site") == site),
            years=years,
            floor=floor,
            seed=seed,
            intervals=False,
        )
        station_d[site] = {p: alone["point"][f"bias_{p}"] for p in PRODUCTS}
    report["leave_one_station_out_clauses"] = loso
    report["station_level_D"] = station_d
    flagged = [
        site
        for site, d in station_d.items()
        if all(abs(v) > floor for v in d.values()) and len({np.sign(v) for v in d.values()}) == 1
    ]
    report["flagged_stations"] = flagged
    if report["d2_fires"]:
        final = "d2: arithmetic check failed, debug the code"
    elif len(flagged) >= 3:
        final = "cannot say: possible network-wide station drift"
    elif not main_run["gate"]["adjusted"]["passes"]:
        final = "stations do not show the effect; cannot attribute"
    elif main_run["clause"] in ("a", "b", "c") and (
        main_run["clause_raw"] != main_run["clause"]
        or any(v != main_run["clause"] for v in loso.values())
    ):
        final = "cannot say (override)"
    else:
        final = main_run["clause"]
    report["verdict_all_stations"] = final
    report["clause_names"] = {
        "a": "ENS changed",
        "b": "CAMS changed",
        "c": "both changed",
        "d1": "a product moved against the hypothesised direction; cannot attribute",
        "e": "cannot say",
    }
    return report


def run_reference(
    *,
    frame: pl.DataFrame,
    reference: str,
    others: tuple[str, ...],
    years: tuple[int, int],
    months: tuple[int, ...],
) -> dict[str, Any]:
    """Return the change of ENS, CAMS, and `others` against a satellite or reanalysis reference.

    The estimator is the plan's regime-adjusted one, with `reference` standing where the station
    stands (and the clear-sky index taken from it). It reports changes and intervals only, no
    verdict: a reference shared with a product cannot separate the two.
    """
    names = ("ens", "cams", *others)
    complete = (
        frame.filter(pl.col("year").is_in(list(years)) & pl.col("month").is_in(list(months)))
        .drop_nulls([reference, "clear_sky", *names])
        .with_columns(station=pl.col(reference))
        .with_columns(k=(pl.col("station") / pl.col("clear_sky")).clip(0.0, None))
        .with_columns(bin=sum((pl.col("k") >= edge).cast(pl.Int64) for edge in BIN_EDGES))
    )
    series = {f"bias_{n}": pl.col(n) - pl.col("station") for n in names}
    series |= {"ens": pl.col("ens"), "cams": pl.col("cams")}
    cells = Cells(frame=complete, series=series, years=years)
    draws = cells.draw(rng=np.random.default_rng(SEED + 10), draws=RESAMPLES)
    point = estimates(cells=cells, weights=None, keep=None, raw=False)
    boot = estimates(cells=cells, weights=draws, keep=None, raw=False)
    s = float(complete["station"].mean())  # ty: ignore[invalid-argument-type]
    return {
        "reference": reference,
        "years": list(years),
        "months": list(months),
        "rows_by_year": {
            str(r["year"]): r["len"]
            for r in complete.group_by("year").len().sort("year").to_dicts()
        },
        "reference_mean_w_m2": s,
        "D_w_m2": {
            n: [float(point[f"bias_{n}"][0]), interval(draws=boot[f"bias_{n}"])] for n in names
        },
        "D_percent_of_reference_mean": {
            n: [
                100.0 * float(point[f"bias_{n}"][0]) / s,
                [100.0 * x / s for x in interval(draws=boot[f"bias_{n}"])],
            ]
            for n in names
        },
        "gate_ens_to_cams_fall_percent": [
            float(gate_fall(cells=cells, weights=None, raw=False)[0]),
            interval(
                draws=np.concatenate(
                    [
                        gate_fall(cells=cells, weights=draws[:, lo : lo + 2000], raw=False)
                        for lo in range(0, RESAMPLES, 2000)
                    ]
                )
            ),
        ],
    }


def monthly_table(*, frame: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """Return the monthly mean bias of each product against the station, with 95% intervals.

    Each row is a year, a month, and a product. The mean averages the stations equally, and the
    interval resamples 7-day blocks of days, jointly across stations, 2,000 times.
    """
    complete = frame.drop_nulls(["station", "cams", "sarah", "era5", "ens", "clear_sky"]).filter(
        pl.col("year").is_in([2024, 2025])
    )
    rows = []
    for (year, month), part in complete.group_by("year", "month"):
        blocks = (part["doy"] // BLOCK_DAYS).to_numpy()
        unique = np.unique(blocks)
        sites = sorted(part["site"].unique().to_list())
        for product in PRODUCTS:
            bias = (part[product] - part["station"]).to_numpy()
            site_index = np.array([sites.index(s) for s in part["site"].to_list()])
            sums = np.zeros((len(unique), len(sites)))
            counts = np.zeros_like(sums)
            for b_i, b in enumerate(unique):
                for s_i in range(len(sites)):
                    sel = (blocks == b) & (site_index == s_i)
                    sums[b_i, s_i] = bias[sel].sum()
                    counts[b_i, s_i] = sel.sum()

            def statistic(
                weights: np.ndarray, sums: np.ndarray = sums, counts: np.ndarray = counts
            ) -> float:
                n = weights @ counts
                with np.errstate(invalid="ignore", divide="ignore"):
                    per_site = np.where(n > 0, (weights @ sums) / n, np.nan)
                return float(np.nanmean(per_site))

            point = statistic(np.ones(len(unique)))
            draws = [
                statistic(
                    np.bincount(
                        rng.integers(0, len(unique), len(unique)), minlength=len(unique)
                    ).astype(float)
                )
                for _ in range(2000)
            ]
            low, high = interval(draws=np.array(draws))
            rows.append(
                {
                    "year": int(year),
                    "month": int(month),
                    "product": product,
                    "bias_w_m2": point,
                    "low": low,
                    "high": high,
                    "rows": part.height,
                }
            )
    return pl.DataFrame(rows).sort("product", "year", "month")


def main() -> None:
    """Run the rule on 2024 against 2025 and its sensitivities, and write the report."""
    frame = load()
    raw_rows = pl.read_parquet(DATA_DIR / "matched.parquet").with_columns(
        year=pl.col("window_end").dt.offset_by("-1s").dt.year(),
        month=pl.col("window_end").dt.offset_by("-1s").dt.month(),
    )
    funnel = {}
    for label, part in (
        ("matched windows", raw_rows),
        ("daytime, 51 members, April to October", frame),
        ("all products present", frame.drop_nulls(COMPLETE_COLUMNS)),
    ):
        funnel[label] = {
            str(r["year"]): r["len"] for r in part.group_by("year").len().sort("year").to_dicts()
        }
    report: dict[str, Any] = {
        "row_funnel_by_year": funnel,
        "primary": run_rule(frame=frame, seed=SEED),
    }
    flagged = report["primary"]["flagged_stations"]
    report["verdict"] = report["primary"]["verdict_all_stations"]
    if 1 <= len(flagged) <= 2:
        rerun = run_rule(frame=frame.filter(~pl.col("site").is_in(flagged)), seed=SEED + 1)
        report["rerun_without_flagged_stations"] = rerun
        report["verdict"] = rerun["verdict_all_stations"]
        report["verdict_note"] = (
            f"rerun without {len(flagged)} flagged stations; all-station verdict reported beside it"
        )
    report["sensitivity_flag6_only"] = run_rule(frame=load(flag6_only=True), seed=SEED + 2)
    report["sensitivity_reliability_1_only"] = run_rule(
        frame=load(reliable_only=True), seed=SEED + 3
    )
    apr_aug = (4, 5, 6, 7, 8)
    apr_jul = (4, 5, 6, 7)
    report["reference_comparisons"] = {
        "sarah_2024_to_2025_apr_to_aug": run_reference(
            frame=frame, reference="sarah", others=("era5",), years=(2024, 2025), months=apr_aug
        ),
        "sarah_2025_to_2026_apr_to_aug": run_reference(
            frame=frame, reference="sarah", others=("era5",), years=(2025, 2026), months=apr_aug
        ),
        "era5_2024_to_2025_apr_to_jul": run_reference(
            frame=frame, reference="era5", others=("sarah",), years=(2024, 2025), months=apr_jul
        ),
        "era5_2025_to_2026_apr_to_jul": run_reference(
            frame=frame, reference="era5", others=("sarah",), years=(2025, 2026), months=apr_jul
        ),
    }
    monthly_table(frame=frame, rng=np.random.default_rng(SEED + 20)).write_parquet(
        DATA_DIR / "monthly_bias.parquet"
    )
    (DATA_DIR / "analysis_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
