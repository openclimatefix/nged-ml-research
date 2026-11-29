# ruff: noqa: E501, PLR0915
"""Experiment 735 part 2: print every number the write-up quotes, and run the audit checks.

README. Run after `e00735b_score.py`, with the experiment folders on `PYTHONPATH` (source
`ml-experiments/00524*/env.sh`), inside a memory-capped `systemd-run` scope. It reads the scorer's
outputs under experiment 735 part 2's data folder (`scores/readings.csv`, `readings.json`,
`metrics.csv`, `median_minus_mean.csv`, `row_counts.csv`, `gate.json`, `by_fit.csv`, and the cell files),
the stage-gate files under `arms/*/work/checks/`, the loss histories under `arms/*/work/history*`, and
`logs/phase_times.csv`. It writes `scores/audit_loo.csv`, `scores/per_primary_c1.csv`, and
`scores/report.txt` (the same text it prints). It refits and rescores nothing from raw forecasts.
The script runs on the CPU only.

Parts (`--part`):

- `readings`: checks the readings the plan's verdict rests on, against the numbers quoted in the
  hand-off, and prints the verdict, the window breakdown, the error of the median beside each CRPS
  contrast, the interval widths against part 1's, and the R1-minus-R0 reproduction check.
- `audit`: the leave-one-Primary-out readings and the per-Primary C1 table (part 1's bootstrap, imported
  through `e00735b_score`, at the plan's 99% level for the leave-one-out readings and 95% for the
  per-Primary readings), and the post hoc check that tests the first-weekend explanation.
- `tables`: absolute scores, tails, median minus mean per Primary, the stage-gate table, the calendar
  check, and the GPU-process-hours.

The bootstrap is part 1's (20,000 draws), so no shortcut is taken.
"""

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Final

import e00735b_check_stages as stages  # ty: ignore[unresolved-import]
import e00735b_columns as cal  # ty: ignore[unresolved-import]
import e00735b_score as score  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl

s1 = score.s1
win = score.win
ROOT: Final[Path] = score.ROOT
SCORES: Final[Path] = ROOT / "scores"
ROOT_PART_1: Final[Path] = score.ROOT_PART_1
SIX: Final = "six signed-MW"
EIGHT: Final = "eight MVA-only"
COASTAL: Final = "4 coastal"
INLAND: Final = "3 inland placebo"
GROUP_ORDER: Final = ("six", "eight", COASTAL, "all 16")
"""The group names that `readings.csv` uses in its `group` column."""

HAND_OFF: Final[dict[str, tuple[float, float, float]]] = {
    "C1 six": (0.013, -0.058, 0.122),
    "C1 eight": (0.052, -0.047, 0.169),
    "C2 six": (-0.010, -0.081, 0.084),
    "C2 eight": (0.041, -0.085, 0.200),
    "C3": (-0.004, -0.085, 0.088),
    "inland C3": (-0.029, -0.176, 0.105),
}
"""The estimate and interval of each planned reading, as the hand-off quoted them."""

_LINES: list[str] = []


def out(*parts: object) -> None:
    """Print a line and keep it for `scores/report.txt`."""
    line = " ".join(str(p) for p in parts)
    _LINES.append(line)
    print(line, flush=True)


def md_table(*, frame: pl.DataFrame, digits: int = 3) -> str:
    """Return a data frame as a markdown table, floats to `digits` decimals with a sign."""
    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = []
    for row in frame.iter_rows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("nan" if math.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, rule, *body])


def readings_frame() -> pl.DataFrame:
    """Return the scorer's `readings.csv`."""
    return pl.read_csv(SCORES / "readings.csv", infer_schema_length=None)


def get_reading(*, frame: pl.DataFrame, name: str) -> dict:
    """Return the one row of the readings table that has this name."""
    rows = frame.filter(pl.col("name") == name)
    assert rows.height == 1, (name, rows.height)
    return rows.row(0, named=True)


# ----------------------------------------------------------------------------- part: readings


def part_readings() -> None:
    """Check the headline readings against the hand-off and print the tables the Verdict section quotes."""
    frame = readings_frame()
    summary = json.loads((SCORES / "readings.json").read_text())
    out("## Verdict printed by e00735b_score.py")
    out(json.dumps(summary["verdict"]))
    out("unpaired rows per pair:", json.dumps(summary["unpaired_rows"]))
    out("replay gate (R0 replayed in 2026-03 against experiment 677's stored forecasts):")
    out(json.dumps(json.loads((SCORES / "gate.json").read_text())))

    out("\n## Headline readings against the hand-off (rounded to 3 decimals)")
    mismatches = 0
    for name, (est, lo, hi) in HAND_OFF.items():
        r = get_reading(frame=frame, name=name)
        got = (round(r["estimate"], 3), round(r["lower"], 3), round(r["upper"], 3))
        ok = all(abs(a - b) < 0.0015 for a, b in zip(got, (est, lo, hi), strict=True))
        mismatches += not ok
        out(
            f"{name}: level {r['level']}, rows {r['rows']}, estimate {r['estimate']:+.4f} ({r['lower']:+.4f} to {r['upper']:+.4f}); "
            f"hand-off {est:+.3f} ({lo:+.3f} to {hi:+.3f}) -> {'MATCH' if ok else 'DIFFERENT'}; "
            f"months negative {r['months_negative']} of {r['n_months']}, fits negative {r['fits_negative']} of {r['n_fits']}; "
            f"error of the median {r['mae_estimate']:+.3f} ({r['mae_lower']:+.3f} to {r['mae_upper']:+.3f})"
        )
    out(f"headline readings that differ from the hand-off: {mismatches}")

    out("\n## Placebo readings (95%)")
    for name in ("S21-R1 six", "S21-R1 eight", "CP-R1"):
        r = get_reading(frame=frame, name=name)
        out(
            f"{name}: {r['estimate']:+.3f} ({r['lower']:+.3f} to {r['upper']:+.3f}); error of the median {r['mae_estimate']:+.3f}; includes zero: {r['lower'] < 0 < r['upper']}"
        )
    out(
        "\n## No-harm readings (one-sided 95% upper bound, all days-1-to-10 rows of the 8 held-in months)"
    )
    for name in ("year held-in SKE six", "year held-in SKE eight", "year held-in SKE all 16"):
        r = get_reading(frame=frame, name=name)
        out(
            f"{name}: estimate {r['estimate']:+.3f}, upper bound {r['upper']:+.3f}, plan limit +0.02 -> {'within' if r['upper'] <= 0.02 else 'above'}"
        )

    out(
        "\n## Descriptive readings by window, 95% (arm minus reference; points of capacity; positive is worse)"
    )
    windows = (
        "school window", "school: 7 to 4 days before", "school: 3 to 1 days before", "school: first weekend",
        "school: rest of block", "school: first 3 days after", "school: 4 to 7 days after", "ordinary days",
    )  # fmt: skip
    for tag in ("SKE - R1", "SKE - SKE-S21", "SKE - SKE-CP", "SKE - R0", "R1 - R0"):
        for g in GROUP_ORDER:
            for w in windows:
                rows = frame.filter(
                    (pl.col("tag") == tag) & (pl.col("group") == g) & (pl.col("window") == w)
                )
                if rows.height != 1:
                    continue
                r = rows.row(0, named=True)
                out(
                    f"{tag} | {g} | {w} | rows {r['rows']} | {r['estimate']:+.4f} ({r['lower']:+.3f} to {r['upper']:+.3f}) | error of median {r['mae_estimate']:+.3f}"
                )

    out("\n## R1 minus R0 (re-pre-training moved nothing?)")
    for g in GROUP_ORDER:
        for w in ("school window", "ordinary days"):
            rows = frame.filter(
                (pl.col("tag") == "R1 - R0") & (pl.col("group") == g) & (pl.col("window") == w)
            )
            for r in rows.iter_rows(named=True):
                out(
                    f"R1 - R0 | {g} | {w} | estimate {r['estimate']:+.2e} ({r['lower']:+.2e} to {r['upper']:+.2e}) | error of median {r['mae_estimate']:+.2e}"
                )
    reproduction_check()

    out("\n## Interval widths against part 1 (sister experiment on the same 8 months)")
    part_1 = pl.read_csv(ROOT_PART_1 / "scores" / "readings.csv", infer_schema_length=None)
    pairs = (
        ("C1 six", "C1 six"),
        ("C1 eight", "C1 eight"),
        ("C2 six", "C2 six"),
        ("C2 eight", "C2 eight"),
        ("C3", "C4"),
    )
    for mine, theirs in pairs:
        a = get_reading(frame=frame, name=mine)
        b = get_reading(frame=part_1, name=theirs)
        wa, wb = a["upper"] - a["lower"], b["upper"] - b["lower"]
        out(
            f"{mine} width {wa:.3f} (level {a['level']}) vs part 1 {theirs} width {wb:.3f} (level {b['level']}): ratio {wa / wb:.2f}; fires if outside 0.5 to 2: {not 0.5 <= wa / wb <= 2.0}"
        )

    out("\n## Direction of CRPS and error-of-median contrasts (audit trigger 3)")
    disagree = 0
    for name in (*HAND_OFF, "S21-R1 six", "S21-R1 eight", "CP-R1"):
        r = get_reading(frame=frame, name=name)
        same = (r["estimate"] > 0) == (r["mae_estimate"] > 0)
        disagree += not same
        out(
            f"{name}: CRPS {r['estimate']:+.3f}, error of the median {r['mae_estimate']:+.3f}, same direction: {same}"
        )
    out(f"readings whose two directions disagree: {disagree}")


def reproduction_check() -> None:
    """Compare R1's cells with experiment 677's stored forecasts' cells, all rows, to show R1 reproduces R0."""
    arms = {a: s1.load_arm(arm=a, months=score.MONTHS) for a in ("R1", "stored")}
    assert all(v is not None for v in arms.values())
    pair = s1.pair_of(arms=arms, a="R1", b="stored", weather=None)  # ty: ignore[invalid-argument-type]
    assert pair is not None
    f = pair.frame
    per_cell = (f["d_crps"] / f["n"]).abs()
    per_cell_mae = (f["d_mae"] / f["n"]).abs()
    total = float(f["d_crps"].sum() / f["n"].sum())
    out(
        f"R1 against experiment 677's stored forecasts, all {f['n'].sum()} paired rows of {f.height} cells: pooled CRPS difference {total:+.2e} points; "
        f"largest cell difference in CRPS {per_cell.max():.2e}, in the error of the median {per_cell_mae.max():.2e}; "
        f"unpaired rows {pair.unpaired}"
    )


# ----------------------------------------------------------------------------- part: audit


def make_arms() -> tuple[dict[str, pl.DataFrame], dict[str, list[int]], list[str]]:
    """Load the cells of every arm and the Primary groups."""
    table = win.sites()
    labels = table["d_label"].to_list()
    groups = win.group_indices(labels=labels)
    arms: dict[str, pl.DataFrame] = {}
    for arm in (*score.NEW_ARMS, "stored"):
        loaded = s1.load_arm(arm=arm, months=score.MONTHS)
        assert loaded is not None, arm
        arms[arm] = loaded
    return arms, groups, labels


def part_audit() -> None:
    """Leave-one-Primary-out for C1, C2, and C3, the per-Primary C1 table, and the first-weekend test."""
    arms, groups, labels = make_arms()
    held = list(range(score.HELD_IN_MONTHS))
    pairs: dict[tuple[str, str], s1.Pair] = {}

    def get(a: str, b: str) -> s1.Pair:
        if (a, b) not in pairs:
            with contextlib.redirect_stdout(io.StringIO()):
                p = s1.pair_of(arms=arms, a=a, b=b, weather=None)
            assert p is not None
            pairs[(a, b)] = p
        return pairs[(a, b)]

    def base_mask(p: s1.Pair) -> np.ndarray:
        return p.masks[win.SCHOOL_WINDOW] & p.lead_ok & (p.period == "held-in")

    out("## Leave-one-Primary-out (school windows, days 1 to 10, 99% interval, 20,000 draws)")
    rows: list[dict] = []
    flips = 0
    for tag, a, b, members_of in (
        ("C1", "SKE", "R1", (SIX, EIGHT)),
        ("C2", "SKE", "SKE-S21", (SIX, EIGHT)),
        ("C3", "SKE", "SKE-CP", (COASTAL,)),
    ):
        p = get(a, b)
        base = base_mask(p)
        for gname in members_of:
            members = groups[gname]
            full = s1.reading(
                pair=p, mask=base & s1.group_mask(pair=p, indices=members),
                name=f"{tag} {gname} full", level=score.FAMILY_LEVEL, months=held,
            )  # fmt: skip
            out(
                f"{tag} {gname}: all members {full['estimate']:+.3f} ({full['lower']:+.3f} to {full['upper']:+.3f})"
            )
            for left_out in members:
                rest = [x for x in members if x != left_out]
                r = s1.reading(
                    pair=p, mask=base & s1.group_mask(pair=p, indices=rest),
                    name=f"LOO {tag} {gname} without {labels[left_out]}", level=score.FAMILY_LEVEL, months=held,
                )  # fmt: skip
                sign_flip = (r["estimate"] > 0) != (full["estimate"] > 0)
                excludes_zero = r["upper"] < 0 or r["lower"] > 0
                gain = bool(s1.is_gain(r=r))
                verdict_band = bool(s1.inside_band(r=r))
                flips += sign_flip or excludes_zero
                rows.append(
                    {
                        "contrast": tag, "group": gname, "left_out": labels[left_out], "estimate": r["estimate"],
                        "lower": r["lower"], "upper": r["upper"], "full_estimate": full["estimate"],
                        "sign_flip": sign_flip, "interval_excludes_zero": excludes_zero, "is_gain": gain,
                        "inside_plus_minus_0.05": verdict_band,
                    }
                )  # fmt: skip
                out(
                    f"  without {labels[left_out]}: {r['estimate']:+.3f} ({r['lower']:+.3f} to {r['upper']:+.3f}); sign flip {sign_flip}; interval excludes zero {excludes_zero}; gain by the plan's four conditions {gain}"
                )
    loo = pl.DataFrame(rows)
    loo.write_csv(SCORES / "audit_loo.csv")
    out(
        f"leave-one-out readings: {loo.height}; sign flips: {int(loo['sign_flip'].sum())}; intervals that exclude zero: {int(loo['interval_excludes_zero'].sum())}; gains: {int(loo['is_gain'].sum())}"
    )
    out(
        "largest and smallest leave-one-out estimate per contrast and group:\n"
        + md_table(
            frame=loo.group_by("contrast", "group", maintain_order=True).agg(
                pl.col("estimate").min().alias("min"), pl.col("estimate").max().alias("max"),
                pl.col("full_estimate").first().alias("all members"),
            )
        )
    )  # fmt: skip

    out("\n## Per-Primary readings (school windows, days 1 to 10, 95% interval)")
    per: list[dict] = []
    for tag, a, b in (("C1", "SKE", "R1"), ("C2", "SKE", "SKE-S21"), ("C3", "SKE", "SKE-CP")):
        p = get(a, b)
        base = base_mask(p)
        for i, lab in enumerate(labels):
            r = s1.reading(
                pair=p, mask=base & s1.group_mask(pair=p, indices=[i]), name=f"{tag} Primary {lab}",
                level=score.PLACEBO_LEVEL, months=held,
            )  # fmt: skip
            per.append(
                {
                    "contrast": tag, "primary": lab, "group": group_of(labels=labels, groups=groups, i=i), "rows": r["rows"],
                    "estimate": r["estimate"], "lower": r["lower"], "upper": r["upper"],
                    "mae_estimate": r["mae_estimate"],
                }
            )  # fmt: skip
    per_frame = pl.DataFrame(per)
    per_frame.write_csv(SCORES / "per_primary_c1.csv")
    c1 = per_frame.filter(pl.col("contrast") == "C1")
    out(md_table(frame=c1.drop("contrast")))
    med = float(c1["estimate"].median())  # ty: ignore[invalid-argument-type]
    out(
        f"C1 per Primary: {int((c1['estimate'] < 0).sum())} of 16 negative; median {med:+.3f}; largest {c1.sort('estimate').row(-1, named=True)['primary']} {c1['estimate'].max():+.3f}; smallest {c1.sort('estimate').row(0, named=True)['primary']} {c1['estimate'].min():+.3f}; Primaries with an interval wholly above zero: {c1.filter(pl.col('lower') > 0)['primary'].to_list()}; wholly below zero: {c1.filter(pl.col('upper') < 0)['primary'].to_list()}"
    )
    for tag in ("C2", "C3"):
        x = per_frame.filter(pl.col("contrast") == tag)
        out(
            f"{tag} per Primary: {int((x['estimate'] < 0).sum())} of 16 negative; wholly above zero {x.filter(pl.col('lower') > 0)['primary'].to_list()}; wholly below zero {x.filter(pl.col('upper') < 0)['primary'].to_list()}"
        )

    out("\n## Post hoc: the school window without its first weekend (95% interval)")
    for tag, a, b in (("C1", "SKE", "R1"), ("C2", "SKE", "SKE-S21")):
        p = get(a, b)
        for gname in (SIX, EIGHT):
            window = base_mask(p)
            for label, mask in (
                ("school window", window),
                ("without the first weekend", window & ~p.masks["school: first weekend"]),
                ("first weekend only", window & p.masks["school: first weekend"]),
            ):
                r = s1.reading(
                    pair=p, mask=mask & s1.group_mask(pair=p, indices=groups[gname]),
                    name=f"post hoc {tag} {gname} {label}", level=score.PLACEBO_LEVEL, months=held,
                )  # fmt: skip
                out(
                    f"{tag} {gname} {label}: rows {r['rows']}, {r['estimate']:+.3f} ({r['lower']:+.3f} to {r['upper']:+.3f}); months negative {r['months_negative']} of {r['n_months']}"
                )
    out(
        "post hoc first-weekend share of the school-window rows: "
        + ", ".join(
            f"{g} {float((base_mask(get('SKE', 'R1')) & get('SKE', 'R1').masks['school: first weekend'] & s1.group_mask(pair=get('SKE', 'R1'), indices=groups[g])).sum() / (base_mask(get('SKE', 'R1')) & s1.group_mask(pair=get('SKE', 'R1'), indices=groups[g])).sum()):.3f}"
            for g in (SIX, EIGHT)
        )
    )


def group_of(*, labels: list[str], groups: dict[str, list[int]], i: int) -> str:
    """Return the counted group of a Primary, or `reported only` for the two outside the groups."""
    for g in (SIX, EIGHT):
        if i in groups[g]:
            return g
    return "reported only"


# ----------------------------------------------------------------------------- part: tables


def part_tables() -> None:
    """Absolute scores, tails, median minus mean, the stage gate, the calendar check, and the GPU-hours."""
    metrics = pl.read_csv(SCORES / "metrics.csv")
    sel = metrics.filter(
        (pl.col("weather") == "any weather") & (pl.col("lead") == "days 1 to 10") & (pl.col("period") == "held-in")
    )  # fmt: skip
    order = ["R0", "R1", "SKE", "SKE-S21", "SKE-CP", "heuristic", "climatology"]
    for window in ("school window", "ordinary days", "all rows"):
        for g in (SIX, EIGHT, COASTAL, "all 16"):
            x = sel.filter((pl.col("window") == window) & (pl.col("group") == g)).with_columns(
                o=pl.col("arm").replace_strict({a: i for i, a in enumerate(order)}, default=99)
            )
            x = x.filter(pl.col("o") < 99).sort("o")
            out(
                f"\n## Absolute scores, {window}, {g}, days 1 to 10, held-in months (points of capacity)"
            )
            out(
                md_table(
                    frame=x.select(
                        "arm", "rows", "crps", "mae", "signed", "cov01", "cov05", "cov95", "cov99", "pin01", "pin05", "pin95", "pin99"
                    )
                )
            )  # fmt: skip
    out("\n## Is the R0 arm of the metrics table experiment 677's stored forecasts?")
    stored = sel.filter(
        (pl.col("arm") == "stored")
        & (pl.col("window") == "school window")
        & (pl.col("group") == SIX)
    )
    r0 = sel.filter(
        (pl.col("arm") == "R0") & (pl.col("window") == "school window") & (pl.col("group") == SIX)
    )
    out(f"stored CRPS {stored['crps'][0]:.6f}, R0 CRPS {r0['crps'][0]:.6f}")

    out(
        "\n## Median forecast minus mean forecast per Primary (points of capacity, all scored rows of the 8 months and days 1 to 14)"
    )
    gap = pl.read_csv(SCORES / "median_minus_mean.csv")
    labels = win.sites()["d_label"].to_list()
    wide = (
        gap.filter(pl.col("arm").is_in(["R1", "SKE", "SKE-S21", "SKE-CP"]))
        .pivot(on="arm", index="primary", values="median_minus_mean")
        .sort("primary")
    )
    wide = wide.with_columns(
        Primary=pl.Series([labels[i] for i in wide["primary"].to_list()]),
        ske_minus_r1=pl.col("SKE") - pl.col("R1"),
    ).drop("primary")
    out(md_table(frame=wide.select("Primary", "R1", "SKE", "SKE-S21", "SKE-CP", "ske_minus_r1")))
    out(
        f"largest absolute median-minus-mean over arms and Primaries: {gap.filter(pl.col('arm').is_in(['R1', 'SKE', 'SKE-S21', 'SKE-CP']))['median_minus_mean'].abs().max():.3f}; "
        f"largest absolute SKE-minus-R1 change in it: {wide['ske_minus_r1'].abs().max():.3f}; "
        f"mean of the 16 SKE-minus-R1 changes {wide['ske_minus_r1'].mean():+.4f}"
    )

    loss_summary()
    stage_gate_table()
    calendar_check()
    gpu_hours()
    row_counts()


def loss_summary() -> None:
    """Print each arm's stored validation loss and stored epoch per stage, averaged over the 24 fits."""
    out(
        "\n## Stored validation loss (negative log-likelihood) and stored epoch, mean of the 24 fits"
    )
    rows = []
    for arm in ("R1", "SKE", "SKE-S21", "SKE-CP"):
        base = ROOT / "arms" / f"k1_{arm}_sp1" / "work"
        for stage, folder, pattern in (
            (1, "history_pre", "*_s?.json"), (2, "history_step2", "*_s?.json"), (3, "history", "*_d0_s?.json"),
        ):  # fmt: skip
            recs = [json.loads(f.read_text()) for f in sorted((base / folder).glob(pattern))]
            assert len(recs) == 24, (arm, stage, len(recs))
            val = [float(r.get("val_nll", r.get("val_nll_in_log"))) for r in recs]
            rows.append(
                {
                    "arm": arm, "stage": stage, "mean stored validation loss": float(np.mean(val)),
                    "mean stored epoch": float(np.mean([r["stored_epoch"] for r in recs])),
                    "fits that store epoch 1": int(sum(r["stored_epoch"] == 1 for r in recs)),
                    "mean epochs run": float(np.mean([r["epochs_run"] for r in recs])),
                }
            )  # fmt: skip
    out(md_table(frame=pl.DataFrame(rows), digits=4))


def stage_gate_table() -> None:
    """Print the every-stage gate as a markdown table, one row per arm and stage.

    Each row covers 3 paths, 24 fits, and the training batch.
    """
    out("\n## Every-stage gate (training batch of each fit; 8 months x 3 seeds = 24 fits per cell)")
    folder = ROOT / "arms"
    frame = stages.read_json_checks(folder=folder)  # raises on any failure
    widths: dict[tuple[str, int], set[int]] = {}
    for file in sorted(folder.rglob("checks_stage_*_s*.json")):
        rec = json.loads(file.read_text())
        widths.setdefault((rec["arm"], rec["stage"]), set()).add(int(rec["encoder_input_width"]))
    rows = []
    for arm in ("R1", "SKE", "SKE-S21", "SKE-CP"):
        for stage in (1, 2, 3):
            x = frame.filter(
                (pl.col("arm") == arm) & (pl.col("stage") == stage) & (pl.col("batch") == "train")
            )
            w = sorted(widths[(arm, stage)])
            if arm == "R1":
                rows.append(
                    {"arm": arm, "stage": stage, "encoder input columns": "/".join(map(str, w)), "new columns seen": "none (all 3 paths)", "school columns, share of ones": "n/a", "coast columns, distinct values": "n/a"}
                )  # fmt: skip
                continue
            school = x.filter(pl.col("column").str.starts_with("S"))
            coast = x.filter(pl.col("column").str.starts_with("K"))
            rows.append(
                {
                    "arm": arm, "stage": stage, "encoder input columns": "/".join(map(str, w)),
                    "new columns seen": f"{x['column'].n_unique()} (all 3 paths)",
                    "school columns, share of ones": f"{school['share_of_ones'].min():.3f} to {school['share_of_ones'].max():.3f}",
                    "coast columns, distinct values": f"{coast['distinct'].min()} to {coast['distinct'].max()}",
                }
            )  # fmt: skip
    out(md_table(frame=pl.DataFrame(rows)))
    out(
        f"gate files read: {frame.select('arm', 'stage', 'month', 'seed').unique().height} (4 arms x 3 stages x 8 months x 3 seeds = 288); every assertion of read_json_checks held"
    )


def calendar_check() -> None:
    """Print the school-calendar check: ordered terms, no overlap, and holiday gaps by season."""
    out("\n## Calendar check (e00735b_columns.terms and blocks)")
    table = cal.terms()
    firsts, lasts = table["first_day"].to_list(), table["last_day"].to_list()
    ordered = all(firsts[i] <= lasts[i] for i in range(len(firsts))) and all(
        lasts[i] < firsts[i + 1] for i in range(len(firsts) - 1)
    )
    out(
        f"terms {len(firsts)}, from {firsts[0]} to {lasts[-1]}; each term ends before the next begins: {ordered}"
    )
    blocks = cal.blocks()
    seasons: dict[str, list[int]] = {
        "Christmas": [],
        "Easter": [],
        "summer": [],
        "half-term and other": [],
    }
    for b in blocks:
        gap = (b.next_term_first - b.first).days
        if b.first.month == 12 or (b.first.month == 1 and b.first.day < 10):
            seasons["Christmas"].append(gap)
        elif b.first.month in (3, 4) and gap >= 10:
            seasons["Easter"].append(gap)
        elif b.first.month == 7 and gap >= 30:
            seasons["summer"].append(gap)
        else:
            seasons["half-term and other"].append(gap)
    for k, v in seasons.items():
        out(
            f"{k}: {len(v)} blocks, lengths (days from the first holiday day to the next term's first day) {sorted(v)}"
        )
    out(
        f"blocks {len(blocks)}; Christmas and Easter blocks are meant to be 16 to 19 days and summer 43 to 51 days"
    )
    bad = [
        (b.first, b.last, (b.last - b.first).days + 1)
        for b in blocks
        if (b.last - b.first).days + 1 > 51
    ]
    out(f"blocks longer than 51 days: {bad}")
    first_blocks = [(b.first, b.last, b.days) for b in blocks[:4]]
    out(f"first blocks: {first_blocks}")
    out(
        f"first term of the file: {firsts[0]} to {lasts[0]}; share of the 2019-20 and 2020-21 terms parsed from the academy's PDF: 12 of 12 terms plus 1 assumed row"
    )


def gpu_hours() -> None:
    """Sum the GPU-process-hours from phase_times.csv."""
    out("\n## GPU-process-hours (logs/phase_times.csv)")
    t = pl.read_csv(ROOT / "logs" / "phase_times.csv").with_columns(
        start=pl.col("start_utc").str.to_datetime(format="%Y-%m-%dT%H:%M:%SZ"),
        end=pl.col("end_utc").str.to_datetime(format="%Y-%m-%dT%H:%M:%SZ"),
    ).with_columns(hours=(pl.col("end") - pl.col("start")).dt.total_seconds() / 3600.0)  # fmt: skip
    gpu = t.filter(pl.col("device") == "cuda")
    out(
        f"phase rows {t.height}; GPU rows {gpu.height}; GPU-process-hours {gpu['hours'].sum():.3f}; CPU hours {t.filter(pl.col('device') == 'cpu')['hours'].sum():.3f}"
    )
    out(
        md_table(
            frame=gpu.group_by("arm", "phase")
            .agg(pl.col("hours").sum(), pl.col("hours").len().alias("runs"))
            .sort("arm", "phase")
        )
    )
    by_arm = gpu.group_by("arm").agg(pl.col("hours").sum()).sort("arm")
    out(md_table(frame=by_arm))
    stage_1 = gpu.filter(pl.col("phase") == "pretrain")
    minutes = stage_1["hours"].to_numpy() * 60.0
    out(
        f"stage 1 (pretrain) runs {stage_1.height}, minutes per run: mean {minutes.mean():.2f}, min {minutes.min():.2f}, max {minutes.max():.2f} (the plan assumed 3.5 minutes for 3 seeds in one arm-month; each run here is one arm-month of 3 seeds)"
    )
    span = float((t["end"].to_numpy().max() - t["start"].to_numpy().min()) / np.timedelta64(1, "h"))
    out(
        f"wall-clock span from the first to the last phase {span:.2f} hours; the difference from the GPU-process-hours is time between phases and is not counted"
    )
    ordered = t.sort("start").with_columns(
        gap_min=(pl.col("start") - pl.col("end").shift(1)).dt.total_seconds() / 60.0
    )
    big = ordered.filter(pl.col("gap_min") > 10).select("arm", "month", "phase", "gap_min")
    out(
        f"gaps of more than 10 minutes between one phase's end and the next phase's start: {big.height}, totalling {big['gap_min'].sum() / 60:.2f} hours"
    )
    out(md_table(frame=big, digits=1))


def row_counts() -> None:
    """Print the dropped half-hours and scored rows."""
    out("\n## Row counts (all 8 refit months, 3 seeds, days 1 to 14)")
    rc = pl.read_csv(SCORES / "row_counts.csv")
    out(
        md_table(
            frame=rc.group_by("arm")
            .agg(pl.col("rows").sum(), pl.col("scored").sum(), pl.col("no_truth").sum())
            .sort("arm")
        )
    )
    out(
        "half-hours dropped for lack of cleaned actuals, per refit month (arm SKE, seed 0; the same in every arm and seed):"
    )
    per_month = (
        rc.filter((pl.col("arm") == "SKE") & (pl.col("seed") == 0))
        .sort("month")
        .select("month", "rows", "scored", "no_truth")
    )
    out(md_table(frame=per_month))
    same = (
        rc.filter(pl.col("arm") != "climatology")
        .group_by("month", "seed")
        .agg(pl.col("no_truth").n_unique().alias("n"))
        .filter(pl.col("n") > 1)
    )
    out(f"months and seeds where the dropped count differs between arms: {same.height}")


def main() -> int:
    """Run the requested parts and write the report text."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("readings", "audit", "tables", "all"), default="all")
    args = parser.parse_args()
    if args.part in {"readings", "all"}:
        part_readings()
    if args.part in {"audit", "all"}:
        part_audit()
    if args.part in {"tables", "all"}:
        part_tables()
    name = "report.txt" if args.part == "all" else f"report_{args.part}.txt"
    (SCORES / name).write_text("\n".join(_LINES) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
