# ruff: noqa: D103, E501, PLR0915, PLR0912
"""Experiment 815: the pre-registered cells, tests, and verdict from the scored rows.

Usage:

```bash
python e00815_report.py SCORE_DIR OUT_DIR GATES.json
python e00815_report.py --selftest
```

The gates file is mandatory: G1 to G6 as booleans, where any false or missing gate gives `invalid` or
an error. SCORE_DIR holds `rows.parquet` and
`rows_seed.parquet` of `e00815_score.py`. Writes `cells.csv` (score cells), `calibration.csv`,
`widening.csv`, `lead_day.csv`, `bias.csv`, and `summary.json` (tests, gates, audit triggers, and the
verdict map of the plan page). Scoring rows are those scored in every arm and pattern of the month.
The bootstrap resamples whole weeks of origin time, pooling the folds.
"""

import itertools
import json
import sys
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

BANDS: Final = ((0.0, 24.0), (24.0, 72.0), (72.0, 168.0), (168.0, 339.0))
CUTS: Final = {"cut24": 24.0, "cut72": 72.0, "cut120": 120.0, "cut168": 168.0, "cut240": 240.0}
FAMILIES: Final = {
    "whole": ("whole",),
    "cutoff": ("cut24", "cut72", "cut168", "cut240"),
    "short": ("cut120",),
}
SHARE: Final = {
    "cut240": 1 - 240 / 339,
    "cut168": 1 - 168 / 339,
    "cut72": 1 - 72 / 339,
    "cut24": 1 - 24 / 339,
    "whole": 1.0,
}
REQUIRED_GATES: Final = ("G1", "G2", "G3", "G4", "G5", "G6")
N_BOOT: Final = 2000
MARGIN_FLOOR: Final = 0.01
WEEK_STEPS: Final = 48 * 7


def masked_rows(df: pl.DataFrame, pattern: str) -> pl.DataFrame:
    """Rows a pattern masks: all of them for the whole run, leads past the cut-off otherwise."""
    return df if pattern == "whole" else df.filter(pl.col("lead_h") > CUTS[pattern])


def band_rows(df: pl.DataFrame, band: tuple[float, float]) -> pl.DataFrame:
    return df.filter((pl.col("lead_h") >= band[0]) & (pl.col("lead_h") < band[1]))


def week_sums(df: pl.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return the sorted week ids and the per-week sums of `cols` (weeks x cols)."""
    g = (
        df.with_columns(week=pl.col("week"))
        .group_by("week")
        .agg([pl.col(c).sum() for c in cols])
        .sort("week")
    )
    return g["week"].to_numpy(), g.select(cols).to_numpy().astype(np.float64)


def boot_ratio(*, num: np.ndarray, den: np.ndarray, seed: int = 815) -> tuple[float, float, float]:
    """Return the point value and 95% interval of sum(num)/sum(den) over weeks resampled with replacement."""
    rng = np.random.default_rng(seed)
    n = len(num)
    pick = rng.integers(0, n, size=(N_BOOT, n))
    draws = num[pick].sum(axis=1) / den[pick].sum(axis=1)
    return (
        float(num.sum() / den.sum()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def verdict_of(*, tests: dict, gates: dict) -> tuple[str, list[str]]:
    """Return the plan's verdict map, in order, and the arms that pass all four tests.

    `invalid` if any gate is false; `refuted` if every arm has two or more failing masked cells;
    `supported` if an arm passes the four tests; `partly supported` if an arm passes the masked-row
    and full-weather tests; `inconclusive` otherwise.
    """
    cands = [
        a for a, t in tests.items()
        if all(t[k] for k in ("masked_pass", "full_pass", "calibration_pass", "widening_pass"))
    ]  # fmt: skip
    if not all(gates.get(g) is True for g in REQUIRED_GATES):
        return "invalid", cands
    if all(t["masked_fail_cells"] >= 2 for t in tests.values()):
        return "refuted", cands
    if cands:
        return "supported", cands
    if any(t["masked_pass"] and t["full_pass"] for t in tests.values()):
        return "partly supported", cands
    return "inconclusive", cands


def selftest() -> None:
    """Exercise every branch of the verdict map."""
    ok = {
        "masked_pass": True,
        "full_pass": True,
        "calibration_pass": True,
        "widening_pass": True,
        "masked_fail_cells": 0,
        "masked_unresolved": 0,
    }
    bad = {**ok, "masked_pass": False, "masked_fail_cells": 3}
    unres = {**ok, "masked_pass": False, "masked_unresolved": 2}
    cal = {**ok, "calibration_pass": False}
    all_ok = dict.fromkeys(REQUIRED_GATES, True)
    cases = [
        ({"A": ok, "B": bad}, all_ok, "supported"),
        ({"A": bad, "B": bad}, all_ok, "refuted"),
        ({"A": cal, "B": unres}, all_ok, "partly supported"),
        ({"A": unres, "B": unres}, all_ok, "inconclusive"),
        ({"A": ok, "B": ok}, {**all_ok, "G3": False}, "invalid"),
        ({"A": bad, "B": unres}, {**all_ok, "G1": False}, "invalid"),
    ]
    for tests, gates, want in cases:
        got, _ = verdict_of(tests=tests, gates=gates)
        assert got == want, (tests, gates, want, got)
    print(
        "verdict map self-test passed: supported, refuted, partly supported, inconclusive, invalid"
    )


def main(score_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = pl.read_parquet(score_dir / "rows.parquet")
    seeds = pl.read_parquet(score_dir / "rows_seed.parquet")
    arms = [a for a in ("C", "A", "B") if a in rows["arm"].unique().to_list()]
    key = ["month", "row"]
    good = rows.group_by(key).agg(ok=pl.col("ok").all(), n=pl.len()).filter(pl.col("ok"))
    assert good["n"].n_unique() == 1, "a row is missing in some arm or pattern"
    rows = rows.join(good.select(key), on=key).with_columns(week=pl.col("origin_idx") // WEEK_STEPS)
    seeds = seeds.join(good.select(key), on=key).with_columns(
        week=pl.col("origin_idx") // WEEK_STEPS
    )
    cells = []

    # --- score cells -----------------------------------------------------------------------
    def crps_of(df: pl.DataFrame, arm: str, pattern: str, seed: int | None = None) -> pl.DataFrame:
        src = seeds if seed is not None else rows
        q = src.filter((pl.col("arm") == arm) & (pl.col("pattern") == pattern))
        if seed is not None:
            q = q.filter(pl.col("seed") == seed)
        return q.select(*key, "lead_h", "week", "crps")

    def cell(*, arm: str, kind: str, family: str, band: tuple[float, float]) -> dict | None:
        """One score cell: arm minus C of the summed CRPS over the cell's rows, over C's, with its bootstrap interval."""
        pats = ("full",) if kind == "full" else FAMILIES[family]
        parts = {}
        for seed in (None, 0, 1, 2):
            xs = []
            for pat in pats:
                x = crps_of(rows, arm, pat, seed).rename({"crps": "x"})
                c = crps_of(rows, "C", pat, seed).rename({"crps": "c"})
                j = x.join(c.select(*key, "c"), on=key)
                j = band_rows(j if pat == "full" else masked_rows(j, pat), band)
                xs.append(j)
            parts[seed] = pl.concat(xs)
        ens = parts[None]
        if ens.height == 0:
            return None
        _, sums = week_sums(ens.with_columns(d=pl.col("x") - pl.col("c")), ["d", "c"])
        point, lo, hi = boot_ratio(num=sums[:, 0], den=sums[:, 1])
        d_s = np.array(
            [
                (p["x"].sum() - p["c"].sum()) / p["c"].sum()
                for s, p in parts.items()
                if s is not None
            ]
        )
        scatter = float(np.abs(d_s - d_s.mean()).max())
        m = max(MARGIN_FLOOR, scatter)
        outcome = "pass" if hi <= m else ("fail" if lo > m else "unresolved")
        return {
            "arm": arm, "kind": kind, "family": family, "band": f"{band[0]:.0f}-{band[1]:.0f}", "rows": ens.height,
            "c_score": float(ens["c"].mean()), "diff_share": point, "lo": lo, "hi": hi,
            "seed_d": ";".join(f"{v:.4f}" for v in d_s), "margin": m, "outcome": outcome,
            "seed_sign_disagree": bool(len({int(np.sign(v)) for v in d_s}) > 1),
        }  # fmt: skip

    for arm in arms:
        if arm == "C":
            continue
        for fam in FAMILIES:
            for band in BANDS:
                r = cell(arm=arm, kind="masked", family=fam, band=band)
                if r:
                    cells.append(r)
        for band in BANDS:
            r = cell(arm=arm, kind="full", family="full", band=band)
            if r:
                cells.append(r)
    cdf = pl.DataFrame(cells)
    cdf.write_csv(out_dir / "cells.csv")

    # --- calibration ------------------------------------------------------------------------
    cal = []
    for arm in arms:
        for fam, pats in {**FAMILIES, "full": ("full",)}.items():
            for band in BANDS:
                parts = []
                for pat in pats:
                    a = rows.filter((pl.col("arm") == arm) & (pl.col("pattern") == pat))
                    parts.append(
                        band_rows(a if pat in ("full", "whole") else masked_rows(a, pat), band)
                    )
                df = pl.concat(parts)
                if df.height:
                    cal.append(
                        {
                            "arm": arm, "family": fam, "band": f"{band[0]:.0f}-{band[1]:.0f}", "rows": df.height,
                            "in90": df["in90"].mean(), "above99": df["above99"].mean(), "below01": df["below01"].mean(),
                            "width": df["width"].mean(), "crps": df["crps"].mean(),
                        }
                    )  # fmt: skip
    cal = pl.DataFrame(cal).with_columns(
        ok=(pl.col("in90").is_between(0.85, 0.95))
        & (pl.col("above99") <= 0.02)
        & (pl.col("below01") <= 0.02)
    )
    cal.write_csv(out_dir / "calibration.csv")

    # --- widening ---------------------------------------------------------------------------
    wid, widening_ok = [], {}
    for arm in arms:
        if arm == "C":
            continue
        ok_all = True
        for band, pats in (
            ((240.0, 339.0), ("cut240", "cut168", "cut72", "cut24", "whole")),
            ((72.0, 168.0), ("cut72", "cut24", "whole")),
        ):
            widths = {}

            def same_rows(df: pl.DataFrame, band: tuple[float, float] = band) -> pl.DataFrame:
                """The rows every pattern of the comparison masks: lead past the band's lower edge."""
                return df.filter((pl.col("lead_h") > band[0]) & (pl.col("lead_h") < band[1]))

            for pat in ("full", *pats):
                a = rows.filter((pl.col("arm") == arm) & (pl.col("pattern") == pat))
                widths[pat] = float(same_rows(a)["width"].mean())
            full_rows = rows.filter((pl.col("arm") == arm) & (pl.col("pattern") == "full"))
            whole_rows = rows.filter((pl.col("arm") == arm) & (pl.col("pattern") == "whole"))
            jj = same_rows(whole_rows).join(
                same_rows(full_rows).select(*key, w0=pl.col("width")), on=key
            )
            _, s = week_sums(jj, ["width", "w0"])
            ratio, lo, hi = boot_ratio(num=s[:, 0], den=s[:, 1])
            seq = [widths[p] for p in pats]
            monotone = all(b >= a - 1e-9 for a, b in itertools.pairwise(seq))
            ok = lo > 1.0 and monotone
            ok_all &= ok
            wid.append(
                {
                    "arm": arm,
                    "band": f"{band[0]:.0f}-{band[1]:.0f}",
                    **{f"w_{k}": v for k, v in widths.items()},
                    "ratio_whole_full": ratio,
                    "ratio_lo": lo,
                    "ratio_hi": hi,
                    "monotone": monotone,
                    "pass": ok,
                }
            )
        widening_ok[arm] = ok_all
    pl.DataFrame(wid).write_csv(out_dir / "widening.csv")

    # --- lead days, bias ----------------------------------------------------------------------
    cut_of = {"full": -1.0, "whole": -1.0, **CUTS}
    masked_only = rows.filter(
        pl.col("lead_h") > pl.col("pattern").replace_strict(cut_of, return_dtype=pl.Float64)
    )
    ld = (
        masked_only.with_columns(day=(pl.col("lead_h") // 24).cast(pl.Int32).clip(0, 13) + 1)
        .group_by("arm", "pattern", "day").agg(crps=pl.col("crps").mean(), in90=pl.col("in90").mean(), width=pl.col("width").mean())
        .sort("arm", "pattern", "day")
    )  # fmt: skip
    cc = ld.filter(pl.col("arm") == "C").select("pattern", "day", c=pl.col("crps"))
    ld = ld.join(cc, on=["pattern", "day"]).with_columns(worse=(pl.col("crps") / pl.col("c") - 1.0))
    ld.write_csv(out_dir / "lead_day.csv")
    flagged = ld.filter(
        (pl.col("arm") != "C") & (pl.col("pattern") != "full") & (pl.col("worse") > 0.03)
    )
    bias = rows.group_by("arm", "pattern", "series").agg(
        err_mean=pl.col("err_mean").mean(), err_median=pl.col("err_median").mean()
    ).with_columns(median_minus_mean=pl.col("err_median") - pl.col("err_mean")).sort("arm", "pattern", "series")  # fmt: skip
    bias.write_csv(out_dir / "bias.csv")

    # --- tests and verdict ---------------------------------------------------------------------
    tests = {}
    for arm in arms:
        if arm == "C":
            continue
        c = cdf.filter(pl.col("arm") == arm)
        m_cells, f_cells = c.filter(pl.col("kind") == "masked"), c.filter(pl.col("kind") == "full")
        cm = cal.filter((pl.col("arm") == arm) & (pl.col("family") != "full"))
        tests[arm] = {
            "masked_pass": bool((m_cells["outcome"] == "pass").all()),
            "masked_fail_cells": int((m_cells["outcome"] == "fail").sum()),
            "masked_unresolved": int((m_cells["outcome"] == "unresolved").sum()),
            "full_pass": bool((f_cells["outcome"] == "pass").all()),
            "calibration_pass": bool(cm["ok"].all()),
            "widening_pass": bool(widening_ok[arm]),
        }
    summary = {"tests": tests}
    gates = json.loads(Path(sys.argv[3]).read_text())
    missing = [g for g in REQUIRED_GATES if not isinstance(gates.get(g), bool)]
    assert not missing, f"the gates file lacks boolean entries for {missing}"
    verdict, cands = verdict_of(tests=tests, gates=gates)
    summary["gates"] = gates
    summary["verdict"] = verdict
    summary["best_arm"] = cands
    summary["audit"] = {
        "seed_sign_disagree_cells": int(cdf["seed_sign_disagree"].sum()),
        "full_weather_coverage_outside_80_98": bool(
            (cal.filter(pl.col("family") == "full")["in90"].is_between(0.80, 0.98).not_()).any()
        ),
        "lead_days_over_3pct_worse": int(flagged.height),
    }
    # the preference for A over B needs the pooled masked-row paired difference
    if {"A", "B"} <= set(arms):
        ab = []
        for pat in ("whole", "cut24", "cut72", "cut120", "cut168", "cut240"):
            a = rows.filter((pl.col("arm") == "A") & (pl.col("pattern") == pat)).select(
                *key, "week", "lead_h", a=pl.col("crps")
            )
            b = rows.filter((pl.col("arm") == "B") & (pl.col("pattern") == pat)).select(
                *key, b=pl.col("crps")
            )
            ab.append(masked_rows(a.join(b, on=key), pat))
        d = pl.concat(ab).with_columns(d=pl.col("a") - pl.col("b"))
        _, s = week_sums(d, ["d", "b"])
        point, lo, hi = boot_ratio(num=s[:, 0], den=s[:, 1])
        summary["A_minus_B_masked_share"] = {
            "point": point,
            "lo": lo,
            "hi": hi,
            "a_preferred": bool(hi <= 0.01 and "A" in cands),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
