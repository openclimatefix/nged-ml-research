"""Experiment 740: print every number the write-up quotes, as plain-text tables (CPU, read only).

Reads `scores/{rows}/contrasts.json` (whose `summary` holds every metric mean with its scored rows,
distinct held-out readings, and origin days), arm W's reproduction gate, each arm's fit checks,
`checks/inputs.json`, `margins/`, and `logs/phase_times.tsv`, all under the experiment root
(`E00740_ROOT`, or the data folder). Metric units: CRPS, absolute error, and pinball loss in points
of effective capacity; MAE and mean error of the median in MW; coverage and tail shares in percent.
The output is deterministic: every table is sorted and every number has a fixed format.

Usage: python e00740_report.py [--rows {test|validation}] [--seed -1]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as mine
import polars as pl

MODELS: Final[tuple[str, ...]] = ("network", "climatology", "manual_heuristic", "network_camszero")
SERIES: Final[dict[int, str]] = {mine.SERIES_28: "28 (D1)", mine.SERIES_27: "27 (D6)"}
COLUMNS: Final[dict[str, tuple[str, float, str]]] = {
    "crps13": ("CRPS13 pts", 100.0, "{:8.3f}"),
    "nmae_points": ("nMAE pts", 1.0, "{:8.3f}"),
    "abs_err_mw": ("MAE MW", 1.0, "{:8.2f}"),
    "err_mw": ("ME MW", 1.0, "{:8.2f}"),
    "in90": ("in90 %", 100.0, "{:7.2f}"),
    "below_q01": ("<q01 %", 100.0, "{:7.2f}"),
    "below_q05": ("<q05 %", 100.0, "{:7.2f}"),
    "above_q95": (">q95 %", 100.0, "{:7.2f}"),
    "above_q99": (">q99 %", 100.0, "{:7.2f}"),
    "pinball_q01": ("pb01 pts", 100.0, "{:8.3f}"),
    "pinball_q05": ("pb05 pts", 100.0, "{:8.3f}"),
    "pinball_q95": ("pb95 pts", 100.0, "{:8.3f}"),
    "pinball_q99": ("pb99 pts", 100.0, "{:8.3f}"),
    "rows": ("rows", 1.0, "{:8.0f}"),
    "readings": ("readings", 1.0, "{:8.0f}"),
    "origin_days": ("days", 1.0, "{:5.0f}"),
}
LEAD_ORDER: Final[list[str]] = [
    f"days {a} to {b}" for a, b in ((0, 1), (1, 3), (3, 7), (7, 10), (10, 14))
]


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--seed", type=int, default=-1, help="-1 is the two-seed quantile average")
    return parser.parse_args()


def heading(text: str) -> None:
    """Print a section heading."""
    print(f"\n== {text} ==")


def metric_table(*, summary: pl.DataFrame, slice_: str, key: str | None, seed: int) -> None:
    """Print one table per series: arm and model (and slice key) by row, metrics by column."""
    for series, label in SERIES.items():
        rows = summary.filter(
            pl.col("slice") == slice_, pl.col("time_series_id") == series, pl.col("seed") == seed
        )
        if rows.is_empty():
            continue
        order = [
            pl.col("arm"),
            pl.col("model").replace_strict(
                {m: i for i, m in enumerate(MODELS)}, default=len(MODELS)
            ),
        ]
        if key == "lead_band":
            order.insert(
                0, pl.col(key).replace_strict({b: i for i, b in enumerate(LEAD_ORDER)}, default=99)
            )
        elif key:
            order.insert(0, pl.col(key))
        rows = rows.sort(order)
        print(f"-- series {label}, seed {seed} --")
        lead = f"{key or '':16s}" if key else ""
        print(lead + f"{'arm':4s}{'model':18s}" + "".join(f"{v[0]:>10s}" for v in COLUMNS.values()))
        for r in rows.iter_rows(named=True):
            start = f"{r[key]!s:16s}" if key else ""
            cells = "".join(
                f"{fmt.format(r[c] * scale):>10s}" if r.get(c) is not None else f"{'-':>10s}"
                for c, (_, scale, fmt) in COLUMNS.items()
            )
            print(start + f"{r['arm']:4s}{r['model']:18s}" + cells)


def interval_line(*, name: str, body: dict[str, Any]) -> str:
    """Return one contrast as text, in points of capacity."""
    seeds = ", ".join(f"s{s} {v * 100:+.4f}" for s, v in sorted(body["per_seed"].items()))
    return (
        f"{name:32s} {body['difference'] * 100:+.4f} pts  [{body['lower'] * 100:+.4f}, "
        f"{body['upper'] * 100:+.4f}] at {body['level']:.1f}%  ({seeds}; {body['months']} months)"
    )


def contrasts_section(*, contrasts: dict[str, Any]) -> None:
    """Print C1, C2, their margins and verdicts, the baselines, and the CAMS-zero check."""
    heading("Planned contrasts (R minus W; negative favours R)")
    print(
        f"rows: {contrasts['rows']}; "
        f"reproduction gate passed: {contrasts['reproduction_gate_passed']}"
    )
    for label in ("C1", "C2"):
        c = contrasts[label]
        print(f"{label}: series {SERIES[c['series']]}")
        print("  " + interval_line(name="CRPS13", body=c["crps13"]))
        print("  " + interval_line(name="MAE of the median", body=c["mae_of_median"]))
        print(
            "  "
            + interval_line(name="seed-noise reference (R s0-s1)", body=c["seed_noise_reference"])
        )
        print(f"  margin {c['margin'] * 100:.4f} pts; verdict: {c['verdict']}")
        for name in ("climatology", "manual_heuristic"):
            print("  " + interval_line(name=f"R minus {name}", body=c[f"R_minus_{name}"]))
        if "cams_zero_minus_R" in c:
            z = c["cams_zero_minus_R"]
            print("  " + interval_line(name="CAMS-zero minus R", body=z))
            print(
                f"  CAMS-zero: allowed upper {z['allowed_upper'] * 100:.4f} pts "
                f"(arm R mean CRPS13 {z['arm_R_mean_crps13'] * 100:.4f}); passed {z['passed']}"
            )
    print(f"hypothesis: {contrasts['hypothesis']}")
    for key in ("withheld_because", "note"):
        if key in contrasts:
            print(f"{key}: {contrasts[key]}")


def gate_section(*, root: Path, rows: str) -> None:
    """Print arm W's reproduction gate per fold and seed."""
    heading("Reproduction gate (arm W against experiment 669, 11 levels, share of capacity)")
    path = mine.arm_root(arm="W") / "scores" / rows / "reproduction_gate.json"
    if not path.exists():
        print(f"no gate file at {path.relative_to(root)}")
        return
    gate = json.loads(path.read_text())
    for key, g in sorted(gate["per_fold_seed"].items()):
        print(
            f"{key:12s} largest gap {g['largest_gap']:.3g}; rows {g['rows']} "
            f"(669: {g['rows_669']}); unmatched {g['unmatched']}"
        )
    print(
        f"largest {gate['largest_gap']:.3g}; tolerance {gate['tolerance']}; passed {gate['passed']}"
    )


def fit_section(*, contrasts: dict[str, Any]) -> None:
    """Print the fit checks per fold: target means, lag statistics, clipped share, scales."""
    heading("Fit checks per fold")
    stats: dict[str, dict[str, Any]] = {}
    for arm in mine.ARMS:
        for path in sorted((mine.arm_root(arm=arm) / "checks").glob("fit_*.json")):
            for month, body in json.loads(path.read_text()).get("months", {}).items():
                stats.setdefault(month, {})[arm] = body
    for month in sorted(contrasts["fit_checks"]):
        check = contrasts["fit_checks"][month]
        print(f"{month}: {json.dumps(check, sort_keys=True)}")
        for arm in mine.ARMS:
            body = stats.get(month, {}).get(arm)
            if body:
                lag = [[round(v, 5) for v in pair] for pair in body["lag_mean_std"]]
                print(
                    f"  arm {arm}: target mean {[round(v, 5) for v in body['target_mean']]}, "
                    f"std {[round(v, 5) for v in body['target_std']]}, "
                    f"lag (mean, std) day/week {lag}, "
                    f"D1 lags clipped {body['share_d1_lags_clipped']}, "
                    f"train rows {body['train_rows']}"
                )


def flags_section(*, root: Path) -> None:
    """Print the half-hours of experiment 398's flags per fold."""
    heading("Flagged (dropped) half-hours per fold")
    path = root / "checks" / "inputs.json"
    if not path.exists():
        print("no inputs.json")
        return
    flags = json.loads(path.read_text())["flags"]
    print(f"reasons {flags['drop_reasons']}; counts {json.dumps(flags['counts'], sort_keys=True)}")
    for r in sorted(flags["per_fold"], key=lambda r: (r["month"], r["series"])):
        print(
            f"{r['month']} series {r['series']}: "
            f"fine-tune window {r['flagged_in_fine_tune_window']}, "
            f"scored window {r['flagged_in_scored_window']}"
        )


def margins_section(*, root: Path) -> None:
    """Print experiment 669's seed-pair gaps."""
    heading("Experiment 669 seed-pair gaps (points of capacity)")
    path = root / "margins" / "seed_pair_gaps_by_series.json"
    if path.exists():
        for r in sorted(json.loads(path.read_text()), key=lambda r: r["time_series_id"]):
            print(json.dumps(r, sort_keys=True))


def gpu_hours(*, root: Path) -> None:
    """Print the GPU-process-hours and CPU-hours of the time log."""
    heading("Compute from the time log")
    path = root / "logs" / "phase_times.tsv"
    if not path.exists():
        print("no time log")
        return
    totals: dict[str, float] = {}
    for line in sorted(path.read_text().splitlines()):
        phase, device, start, end, code = line.split("\t")
        hours = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600  # ty: ignore[unsupported-operator]
        totals[device] = totals.get(device, 0.0) + hours
        print(f"{phase:28s} {device:4s} {start} {end} exit {code} {hours:7.3f} h")
    for device, hours in sorted(totals.items()):
        print(f"total {device}: {hours:.3f} process-hours")


def run(*, args: argparse.Namespace) -> None:
    """Print every section."""
    root = mine.experiment_root()
    contrasts = json.loads((root / "scores" / args.rows / "contrasts.json").read_text())
    summary = pl.DataFrame(contrasts["summary"], infer_schema_length=None)
    contrasts_section(contrasts=contrasts)
    gate_section(root=root, rows=args.rows)
    heading("All scored rows")
    metric_table(summary=summary, slice_="all", key=None, seed=args.seed)
    heading("By lead band")
    metric_table(summary=summary, slice_="lead_band", key="lead_band", seed=args.seed)
    heading("By month")
    metric_table(summary=summary, slice_="month", key="month", seed=args.seed)
    heading("Cold winter nights (December to February, 18:00 to 06:00 London time)")
    metric_table(summary=summary, slice_="winter_night", key=None, seed=args.seed)
    heading("Median minus mixture mean (points of capacity; networks only)")
    nets = summary.filter(pl.col("slice") == "all", pl.col("model").str.starts_with("network"))
    for r in nets.sort("time_series_id", "arm", "model", "seed").iter_rows(named=True):
        print(
            f"series {SERIES[r['time_series_id']]} arm {r['arm']} {r['model']:18s} "
            f"seed {r['seed']:2d}: {r['median_minus_mean'] * 100:+.3f}"
        )
    fit_section(contrasts=contrasts)
    flags_section(root=root)
    margins_section(root=root)
    gpu_hours(root=root)


def main() -> None:
    """Parse the arguments and print the report."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
