"""Experiment 760: the sealed-block scorer (CPU), run once after the development verdict.

The sealed block is folds 2026-07 to 2026-11 with valid times before 2026-12-01. **The scorer
refuses (exit 5) unless `reviews/sealed_marker.json` holds** `{"commit": <sha>, "verdict_sha256":
<sha256 of scores/verdict.json>}` and all of these are true:

1. the commit exists (`git cat-file -e`) and is an ancestor of `HEAD` (`git merge-base
   --is-ancestor`);
2. `result.md` at that commit holds a line `development_verdict:` or a heading "Development
   verdict" (`git show`);
3. `scores/verdict.json` as it is now hashes to `verdict_sha256`;
4. `scores/sealed/meta.json` does not exist yet, so the block is scored once;
5. the review marker `fixed_code_review` records this script as it is now.

It then scores the sealed folds with the development scorer's functions and a sealed `RowWindow`
(the development scorer's command line cannot name one), writes `scores/sealed/`, and prints the
four point estimates without intervals, RL's ship-rule check, and the sign checks of RG and RZ.
The numbers are reported and never tuned on.

Usage: python e00760_sealed.py

Exit codes: see `e00760_common` (5 when the sealed marker does not hold).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00760_common as mine
import e00760_report as report
import e00760_score as score
import e00760_stats as stats
import numpy as np
import polars as pl

SEALED: Final[score.RowWindow] = score.RowWindow(
    "sealed", mine.SEALED_FOLDS, mine.SEALED_VALID_END, "sealed"
)


def git(arguments: list[str]) -> tuple[int, str]:
    """Run `git` in the repository and return its exit code and standard output."""
    done = subprocess.run(
        ["git", "-C", str(mine.REPO_DIR), *arguments],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return done.returncode, done.stdout


def refusals(*, root: Path) -> list[str]:
    """Return why the sealed block may not be scored now (an empty list when it may)."""
    problems = mine.sealed_marker_problems(
        marker_path=mine.SEALED_MARKER, verdict_path=root / "scores" / "verdict.json", git=git
    )
    if (root / "scores" / SEALED.folder / "meta.json").exists():
        problems.append("the sealed block was scored already; it is scored once")
    return problems


def point(*, sums: pl.DataFrame, a: str, b: str, series: int, months: list[str]) -> float:
    """Return arm `a`'s CRPS minus arm `b`'s over the sealed rows of a series (no interval)."""
    seeds = list(mine.SEEDS)
    first = report.arm_blocks(sums=sums, series=series, arm=a, months=months, seeds=seeds)
    second = report.arm_blocks(sums=sums, series=series, arm=b, months=months, seeds=seeds)
    return float((first.full - second.full).sum() / first.rows)


def sealed_points(*, months: list[str]) -> dict[str, Any]:
    """Return the sealed point estimates of C1 to C4 and the checks that follow from them."""
    sums = pl.concat(
        [
            pl.read_parquet(score.scores_dir() / SEALED.folder / "blocks" / f"{m}.parquet")
            for m in months
        ]
    )
    points = {
        name: point(sums=sums, a=a, b=b, series=series, months=months)
        for name, (a, b, series, _) in report.CONTRASTS.items()
    }
    points["RL_s27"] = point(sums=sums, a="RL", b="R", series=k740.SERIES_27, months=months)
    verdict = json.loads((score.scores_dir() / "verdict.json").read_text())
    development = {k: v["point"] for k, v in verdict["contrasts"].items()}
    ship = stats.rl_ship(
        c1={"upper": verdict["contrasts"]["C1"]["upper"]},
        rl27_point=verdict["uncounted"]["RL_s27"]["point"], sealed28_point=points["C1"],
    )  # fmt: skip
    reversed_sign = bool(verdict["rules"]["verdict"] == "supported" and points["C1"] >= 0)
    return {
        "points": points,
        "rl_ship": ship,
        "production_status": (
            "withdrawn: the sealed sign of C1 reverses the supported development verdict"
            if reversed_sign
            else "unchanged by the sealed block"
        ),
        "rg_sign_holds_at_both_series": bool(
            np.sign(points["C2"]) == np.sign(development["C2"])
            and np.sign(points["C3"]) == np.sign(development["C3"])
        ),
        "rz_sign_holds": bool(np.sign(points["C4"]) == np.sign(development["C4"])),
        "development_points": development,
    }  # fmt: skip


def run() -> None:
    """Check the sealed marker, score the sealed folds once, and print the sealed checks."""
    root = mine.experiment_root()
    mine.require_marker(marker="fixed_code_review", script="e760/e00760_sealed.py")
    problems = refusals(root=root)
    if problems:
        msg = "the sealed block may not be scored: " + "; ".join(problems)
        raise mine.SealedRefusedError(msg)
    months = list(SEALED.folds)
    score.score(months=months, seeds=mine.SEEDS, window=SEALED)
    body = sealed_points(months=months)
    target = root / "scores" / SEALED.folder / "result.json"
    target.write_text(json.dumps(body, indent=1, sort_keys=True, default=str))
    print(json.dumps(body, indent=1, sort_keys=True), flush=True)


def main() -> None:
    """Run the sealed scorer under the failure guard (a refusal exits 5)."""
    raise SystemExit(mine.run_guarded(phase="sealed", arm="-", main=run))


if __name__ == "__main__":
    sys.exit(main())
