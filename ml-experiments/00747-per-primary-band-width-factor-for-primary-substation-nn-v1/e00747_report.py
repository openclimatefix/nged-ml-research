# ruff: noqa: E501, PLR0915
"""Experiment 747: print every number the page quotes, the gates, and the pre-registered verdict.

Usage: python e00747_report.py [score folder]   (default: the experiment's `score/` folder)

Reads the tables that `e00747_calibrate.py` wrote and fits nothing.
"""

import sys
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final = "00747-per-primary-band-width-factor-for-primary-substation-nn-v1"
MARGIN: Final = 0.03
NOMINAL: Final = {"cov_50%": 50.0, "cov_80%": 80.0, "cov_90%": 90.0, "cov_98%": 98.0}
TOLERANCE: Final = {"cov_50%": 3.0, "cov_80%": 3.0, "cov_90%": 3.0, "cov_98%": 1.5}
MIN_PRIMARIES: Final = 12
STEP_FLOOR: Final = 0.1


def main() -> None:
    """Print the tables and apply the decision rule of the front matter."""
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ML_EXPERIMENTS_DATA_DIR / NAME / "score"
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_float_precision(4)
    scores = pl.read_csv(folder / "scores_long.csv")
    contrasts = pl.read_csv(folder / "contrasts.csv")
    factors = pl.read_csv(folder / "factors.csv")
    steps = pl.read_csv(folder / "steps.csv")
    served = pl.read_csv(folder / "served_scores_long.csv")
    served_c = pl.read_csv(folder / "served_contrasts.csv")
    per_primary = pl.read_csv(folder / "per_primary_coverage.csv")

    def wide(kind: str, metrics: list[str], frame: pl.DataFrame = scores) -> pl.DataFrame:
        return (
            frame.filter((pl.col("scope_kind") == kind) & pl.col("metric").is_in(metrics))
            .pivot(on="system", index=["scope", "metric"], values="value")
            .sort("metric", "scope")
        )

    print(
        "=== factors (parent, walk-forward; CF fixed; served = fitted on the served arm's own months)"
    )
    print(
        factors.group_by("origin_month", "source")
        .agg(
            pl.col("f_K").median().alias("median f_K"),
            pl.col("f_C").median().alias("median f_C"),
            pl.col("f_C").min().alias("min f_C"),
            pl.col("f_C").max().alias("max f_C"),
            pl.col("f_P").first(),
            pl.col("C_capped").sum().alias("C capped"),
            pl.col("fallback_to_P").sum().alias("fallbacks"),
        )
        .sort("source", "origin_month")
    )
    print(
        factors.filter(pl.col("origin_month") == "production").select(
            "label", "fit_rows", "f_K", "f_C", "f_P"
        )
    )
    both = factors.filter(pl.col("source") == "served").join(
        factors.filter(pl.col("source") == "parent"), on=["origin_month", "label"], suffix="_parent"
    )
    diff = both.with_columns(
        dC=(pl.col("f_C") - pl.col("f_C_parent")).abs(),
        dK=(pl.col("f_K") - pl.col("f_K_parent")).abs(),
    )
    print("served-fitted minus parent-fitted factors: Primaries within 0.05, per month")
    print(
        diff.group_by("origin_month")
        .agg(
            (pl.col("dC") <= 0.05).sum().alias("C within 0.05"),
            (pl.col("dK") <= 0.05).sum().alias("K within 0.05"),
        )
        .sort("origin_month")
    )

    metrics = ["crps", "mae", "cov_50%", "cov_80%", "cov_90%", "cov_98%", "width", "mmm"]
    tails = ["pin_q01", "pin_q05", "pin_q95", "pin_q99", "cov_q01", "cov_q05", "cov_q95", "cov_q99"]
    print(
        "\n=== all scored rows, parent (points of capacity; coverage in percent; cov_qXX share at or below)"
    )
    print(wide("all", metrics + tails))
    for kind in ("group", "month", "lead band", "scenario", "night", "cf months"):
        print(f"\n=== by {kind}")
        print(wide(kind, ["crps", "cov_90%", "cov_50%", "cov_98%"]))
    print("\n=== by lead day: q05-to-q95 coverage")
    print(wide("lead day", ["cov_90%"]))
    print("\n=== by Primary")
    print(wide("primary", ["crps", "cov_90%", "mmm"]))
    print(per_primary.filter(pl.col("arm") == "C"))

    print("\n=== planned contrasts (two-sided 98.33% block interval; month interval beside it)")
    print(contrasts)

    # ---- gates
    allrows = scores.filter(pl.col("scope_kind") == "all")

    def value(system: str, metric: str, frame: pl.DataFrame = allrows) -> float:
        return float(
            frame.filter((pl.col("system") == system) & (pl.col("metric") == metric))["value"][0]
        )

    def contrast(name: str, metric: str) -> dict:
        return contrasts.filter((pl.col("contrast") == name) & (pl.col("metric") == metric)).row(
            0, named=True
        )

    def coverage_gate(arm: str) -> tuple[bool, bool, int]:
        bands_ok = all(abs(value(arm, m) - NOMINAL[m]) <= TOLERANCE[m] for m in NOMINAL)
        prim = scores.filter(
            (pl.col("scope_kind") == "primary")
            & (pl.col("system") == arm)
            & (pl.col("metric") == "cov_90%")
        )
        n_ok = int(((prim["value"] - 90.0).abs() <= 3.0).sum())
        return bands_ok, n_ok >= MIN_PRIMARIES, n_ok

    def crps_gate(name: str) -> tuple[bool, bool]:
        c = contrast(name, "crps")
        powered = c["half_width"] < MARGIN
        return powered and c["hi"] < MARGIN, powered

    def step_gate(arm: str) -> bool:
        applied = factors.filter(pl.col("source") == "parent")
        if arm == "CF":
            applied = applied.filter(pl.col("origin_month") == "CF")
        else:
            applied = applied.filter(~pl.col("origin_month").is_in(["CF", "production"]))
        column = applied[f"f_{'C' if arm == 'CF' else arm}"]
        extremes = (float(column.min()), float(column.max()))  # ty: ignore[invalid-argument-type]
        s = steps.pivot(on="band", index=["arm", "kind"], values="excess")
        u = s.filter(pl.col("arm") == "U")
        a = s.filter(pl.col("arm") == arm)
        joined = a.join(u, on="kind", suffix="_u")
        ok = True
        for band in ("q05", "q95"):
            u_band = np.abs(joined[f"{band}_u"].to_numpy())
            u_mid = np.abs(joined["q50_u"].to_numpy())
            bound = np.max([f * u_band + abs(1 - f) * u_mid for f in extremes], axis=0)
            bound = bound + STEP_FLOOR
            ok &= bool(np.all(joined[band].to_numpy() <= bound))
        return ok

    print("\n=== steps (excess of S over controls, points of capacity)")
    print(steps.pivot(on="band", index=["arm", "kind"], values="excess").sort("kind", "arm"))

    cov_c, count_c, n_c = coverage_gate("C")
    crps_c, pow1 = crps_gate("C1")
    crps_k, pow2 = crps_gate("C2")
    crps_cf, _ = crps_gate("C4")
    raise_k = contrast("C2", "cov_90%")["lo"] > 0
    step_c, step_k = step_gate("C"), step_gate("K")
    cfm = scores.filter(pl.col("scope_kind") == "cf months")
    fixed_ok = crps_cf and abs(value("CF", "cov_90%", cfm) - 90.0) <= 3.0
    sall = served.filter(pl.col("scope_kind") == "all")
    tc = served_c.filter((pl.col("contrast") == "T-C") & (pl.col("metric") == "crps")).row(
        0, named=True
    )
    tk = served_c.filter((pl.col("contrast") == "T-K") & (pl.col("metric") == "crps")).row(
        0, named=True
    )
    transfer_c = abs(value("C", "cov_90%", sall) - 90.0) <= 3.0 and tc["mean"] < MARGIN
    transfer_k = value("K", "cov_90%", sall) > value("U", "cov_90%", sall) and tk["mean"] < MARGIN
    print("\n=== served arm (transfer gate)")
    print(wide("all", ["crps", "mae", "cov_50%", "cov_90%", "cov_98%"], served))
    print(wide("month", ["crps", "cov_90%"], served))
    print(served_c)

    gates = {
        "C coverage bands": cov_c,
        f"C per-Primary count ({n_c} of 16)": count_c,
        "C CRPS (C1)": crps_c,
        "C1 powered": pow1,
        "K CRPS (C2)": crps_k,
        "C2 powered": pow2,
        "K coverage raise": raise_k,
        "C step": step_c,
        "K step": step_k,
        "CF fixed-factor": fixed_ok,
        "C transfer": transfer_c,
        "K transfer": transfer_k,
    }
    print("\n=== gates")
    for k, v in gates.items():
        print(f"{k}: {'pass' if v else 'FAIL'}")
    c_core = cov_c and crps_c and step_c
    if not pow1 and not pow2:
        verdict = "inconclusive"
    elif c_core and count_c and fixed_ok and transfer_c:
        verdict = "supported"
    elif c_core and sum(not x for x in (count_c, fixed_ok, transfer_c)) == 1:
        verdict = "partly supported"
    elif (not crps_c or not (cov_c and count_c)) and crps_k and raise_k and step_k and transfer_k:
        verdict = "small gain"
    else:
        verdict = "not supported"
    recommendation = {
        "supported": "arm C's rule",
        "partly supported": "arm C's rule",
        "small gain": "arm K's rule",
    }.get(verdict, "none")
    if recommendation == "arm C's rule" and not fixed_ok:
        recommendation += ", refitted at every refit of the network"
    print(f"\nVERDICT: {verdict}; recommendation: {recommendation}")


if __name__ == "__main__":
    main()
