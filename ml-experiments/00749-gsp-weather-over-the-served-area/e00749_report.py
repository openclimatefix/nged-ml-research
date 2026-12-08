"""Experiment 749: print the write-up's numbers from the scorer's and the checks' files (CPU).

Reads `scores/{rows}/contrasts.json` (`e00749_score.py`), `describe/describe.json`
(`e00749_describe.py`), `inputs/build_report.json` (`e00749_area.py`), each arm's checks, and the
time log, and prints, in plain terms: the arms, the metric, the contrasts with their intervals, the
seed rule, the verdict, the placebo check, the slices outside the verdict, the tails, the seed
spread, the references, the fit and row checks, the GPU-process-hours, and the peak memory.

Usage: python e00749_report.py [--rows {test|validation}] [--smoke]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import e00749_common as k

SITE: Final[dict[str, str]] = {"28": "series 28 (Bicker Fen, D1)", "27": "series 27 (Walpole, D6)"}


def interval(*, c: dict[str, Any]) -> str:
    """Return a contrast as 'point [lower, upper] (level%)' in points of capacity."""
    return f"{c['difference']:+.3f} [{c['lower']:+.3f}, {c['upper']:+.3f}] ({c['level']:g}%)"


def gpu_hours(*, root: Path) -> float:
    """Return the GPU-process-hours in the time log."""
    path = root / "logs" / "phase_times.tsv"
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        _phase, device, start, end, _code = line.split("\t")
        if device == "gpu":
            total += (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()  # ty: ignore[unsupported-operator]
    return total / 3600


def main() -> None:
    """Print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = k.experiment_root()
    result = json.loads((root / "scores" / args.rows / "contrasts.json").read_text())
    print(
        "Arms: A reads three extra B1 columns (ENS mean shortwave, temperature, wind speed)"
        " averaged"
    )
    print("over the GSP's NESO region; P (placebo) reads the same three at the home cell.")
    print("Metric: CRPS over NGED's 13 delivery levels, points of effective capacity; A minus P,")
    print(
        "negative favours A. Intervals: paired month-block bootstrap on the mean over seed pairs."
    )
    if result.get("note"):
        print("NOTE:", result["note"])
    print()
    print("C0 (both GSPs, equal weight):", interval(c=result["C0"]))
    print("C1", SITE["28"], interval(c=result["C1"]))
    print("C2", SITE["27"], interval(c=result["C2"]))
    rule = result["seed_rule"]
    print(
        f"Seed rule: A beats P in {rule['wins']} of {len(result['seeds'])} seed pairs"
        f" (needs {rule['needed']})"
    )
    print("Per seed pair C0:", {s: round(v, 3) for s, v in result["C0"]["per_seed"].items()})
    print("VERDICT:", result["verdict"])
    if "placebo_P_minus_R" in result:
        p = result["placebo_P_minus_R"]
        print(
            "Placebo check, P minus experiment 740's arm R (seeds 0 and 1):",
            interval(c=p),
            "half-width",
            round(p["half_width"], 3),
            "passed" if p["passed"] else "FAILED: audit trigger 5",
        )
    print()
    print("Midday (09:00 to 15:00 UTC) A minus P:")
    for key, c in result["midday"].items():
        print("  ", SITE.get(key, "both GSPs"), interval(c=c))
    print("By lead day (both GSPs):")
    for day, c in result["lead_day"].items():
        print(f"   day {day}:", interval(c=c))
    for key, c in result.get("winter_nights", {}).items():
        print("Cold winter nights", SITE[key], interval(c=c))
    print()
    print("Arm means per series (seed-averaged over each arm's seeds):")
    for name, rows in (("all", result["summary_all"]), ("midday", result["summary_midday"])):
        groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault((row["arm"], row["time_series_id"]), []).append(row)
        for (arm, series), seeds in sorted(groups.items()):
            mean = lambda m, seeds=seeds: sum(r[m] for r in seeds) / len(seeds)  # noqa: E731
            print(
                f"  {name:6} arm {arm} series {series}: CRPS {mean('crps13_points'):.3f} pts, "
                f"nMAE {mean('nmae_percent'):.2f}%, MAE {mean('mae_mw'):.2f} MW, "
                f"mean error {mean('mean_error_mw'):+.2f} MW, "
                f"below median {100 * mean('below50'):.1f}%, "
                f"q05-q95 {100 * mean('in90'):.1f}%, below q01 {100 * mean('below_q01'):.2f}%, "
                f"below q05 {100 * mean('below_q05'):.2f}%, "
                f"above q95 {100 * mean('above_q95'):.2f}%, "
                f"above q99 {100 * mean('above_q99'):.2f}%, pinball q01/q05/q95/q99 "
                f"{100 * mean('pinball_q01'):.3f}/{100 * mean('pinball_q05'):.3f}/"
                f"{100 * mean('pinball_q95'):.3f}/{100 * mean('pinball_q99'):.3f} pts"
                f" ({len(seeds)} seeds)"
            )
    print()
    print(
        "Arm P seed spread (mean CRPS, points):",
        json.dumps(result["arm_P_seed_spread"], default=str),
    )
    for row in result.get("references_crps_points", []):
        print(
            f"Reference {row['arm']} series {row['time_series_id']}:"
            f" CRPS {row['crps13_points']:.3f} pts"
        )
    print("Fit checks:", json.dumps(result["fit_checks"]))
    print(f"GPU-process-hours so far: {gpu_hours(root=root):.2f} (stop line 4)")
    print("Scorer peak memory (MB):", round(result["peak_rss_mb"]))
    build = root / "inputs" / "build_report.json"
    if build.exists():
        body = json.loads(build.read_text())
        print(
            "Area build: largest home-cell gap from the summaries",
            body.get("ens", {}).get("largest_home_gap_from_summaries"),
        )
    describe = root / "describe" / "describe.json"
    if describe.exists():
        print("Stop rule:", json.loads(describe.read_text())["stop_rule"])


if __name__ == "__main__":
    main()
