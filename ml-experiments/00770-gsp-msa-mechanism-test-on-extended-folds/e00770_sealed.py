# ruff: noqa: E501
"""Experiment 770: the sealed-block scorer (CPU), run once after the development verdict.

The sealed block is the origins of 2026-07 and 2026-08, scored on valid times before 2026-09-15.
**The scorer refuses (exit 5) unless `reviews/sealed_marker.json` holds** `{"commit": <sha>,
"verdict_sha256": <sha256 of scores/verdict.json>}` and all of these are true:

1. the commit exists and is an ancestor of `HEAD`;
2. `result.md` at that commit holds a development verdict;
3. `scores/verdict.json` as it is now hashes to `verdict_sha256`;
4. `scores/sealed/meta.json` does not exist yet, so the block is scored once;
5. the review marker `fixed_code_review` records this script as it is now.

It then scores the sealed folds with the development scorer's functions (only this script passes
`sealed=True`), and prints the point estimates of N1, N2, and N3 without a decision. The sealed
block can veto a `supported` reading (a point of N1 or N2 above zero) or a port, and cannot
create one. The numbers are reported and never tuned on.

Usage: python e00770_sealed.py

Exit codes: see `e00770_common` (5 when the sealed marker does not hold).
"""

import json
from pathlib import Path
from typing import Any

import e00770_common as mine
import e00770_report as report
import e00770_score as score
import polars as pl


def refusals(*, root: Path) -> list[str]:
    """Return why the sealed block may not be scored now (an empty list when it may)."""
    problems = mine.sealed_marker_problems(
        marker_path=mine.SEALED_MARKER, verdict_path=root / "scores" / "verdict.json", git=mine.git
    )
    if (root / "scores" / "sealed" / "meta.json").exists():
        problems.append("the sealed block was scored already; it is scored once")
    return problems


def sealed_points() -> dict[str, Any]:
    """Return the sealed point estimates of N1 to N3 at series 28 and 27 (no intervals) and the veto."""
    root = mine.DATA_DIR / "scores" / "sealed"
    frame = pl.concat(
        [pl.read_parquet(p) for p in sorted((root / "losses").glob("*.parquet"))], how="diagonal"
    )
    frame = frame.filter(pl.col("valid_time") < mine.SEALED_VALID_END)
    points: dict[str, dict[str, float]] = {}
    for name, (a, b, _paired) in report.COUNTED.items():
        points[name] = {}
        for series in mine.SERIES:
            blocks = report.paired_blocks(frame=frame, a=f"{a}_avg", b=f"{b}_avg", series=series)
            points[name][str(series)] = float(blocks["totals"].sum() / blocks["counts"].sum())
    development = json.loads((mine.DATA_DIR / "scores" / "verdict.json").read_text())
    veto = {name: bool(points[name][str(mine.SERIES_28)] > 0) for name in ("N1", "N2")}
    return {
        "points_at_series_28_and_27": points,
        "development_verdict": development["verdict"],
        "veto_of_a_supported_reading": veto,
        "vetoes": bool(development["verdict_row"] == 3 and any(veto.values())),
    }


def run() -> None:
    """Check the sealed marker, score the sealed folds once, and print the sealed points."""
    mine.require_marker(marker="fixed_code_review", script="e770/e00770_sealed.py")
    problems = refusals(root=mine.DATA_DIR)
    if problems:
        msg = "the sealed block may not be scored: " + "; ".join(problems)
        raise mine.SealedRefusedError(msg)
    meta = score.score(months=list(mine.SEALED_FOLDS), sealed=True)
    body = sealed_points()
    folder = mine.DATA_DIR / "scores" / "sealed"
    mine.write_text_atomic(
        path=folder / "result.json", text=json.dumps(body, indent=1, sort_keys=True, default=str)
    )
    # meta.json is the "scored once" record, so it is written last, after the points succeed
    mine.write_text_atomic(path=folder / "meta.json", text=json.dumps(meta, indent=1))
    print(json.dumps(body, indent=1, sort_keys=True), flush=True)


def main() -> None:
    """Run the sealed scorer under the failure guard (a refusal exits 5)."""
    raise SystemExit(mine.run_guarded(phase="sealed", arm="-", main=run))


if __name__ == "__main__":
    main()
