"""Experiment 771: the sealed-block scorer (CPU), run once after the development verdict.

The sealed block is folds 2026-07 to 2026-11 with valid times before 2026-12-01. **The scorer
refuses (exit 4) unless `reviews/sealed_marker.json` holds** `{"commit": <sha>, "verdict_sha256":
<sha256 of scores/verdict.json>}` and all of these are true:

1. the commit exists and is an ancestor of `HEAD`;
2. `result.md` at that commit holds a line `development_verdict: <value>` whose non-empty value
   equals the verdict in `scores/verdict.json`;
3. `scores/verdict.json` as it is now hashes to `verdict_sha256`;
4. `scores/sealed/blocks/` does not exist yet, so the block is scored once;
5. the review marker `fixed_code_review` records this script as it is now.

It scores the sealed folds with the development scorer's functions (the development scorer's command
line cannot name the sealed window), writes `scores/sealed/`, and prints the four point estimates
without intervals and whether a supported or small-gain verdict may be ported: PA minus O2 must have
a negative point estimate at both series. The sealed block can only veto, and its numbers are
reported and never tuned on.

Usage: python e00771_sealed.py
"""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Final

import e00771_control as mine
import e00771_score as score
import e00771_stats as stats
import polars as pl

MARKER: Final[Path] = mine.REVIEWS_DIR / "sealed_marker.json"
RESULT_MD: Final[str] = "docs/ml-experiments/00771-gsp-network-pooled-across-many-gsps/result.md"
ARMS: Final[list[str]] = ["O2", "PN", "PA"]


def git(arguments: list[str]) -> tuple[int, str]:
    """Run `git` in the repository and return its exit code and standard output."""
    done = subprocess.run(
        ["git", "-C", str(mine.REPO_DIR), *arguments], capture_output=True, text=True, check=False
    )  # fmt: skip
    return done.returncode, done.stdout


def written_verdict(*, text: str) -> str:
    """Return the value of the first `development_verdict:` line of a page ("" if none or empty)."""
    for line in text.splitlines():
        stripped = line.strip().lstrip("-* ")
        if stripped.lower().startswith("development_verdict:"):
            return stripped.split(":", 1)[1].strip().strip("`*\"' ")
    return ""


def marker_problems(*, marker_path: Path, verdict_path: Path, run_git: Any) -> list[str]:
    """Return why the sealed block may not be scored (an empty list when it may)."""
    if not marker_path.exists():
        return [f"the sealed marker {marker_path} is missing"]
    try:
        body = json.loads(marker_path.read_text())
        commit, recorded = str(body["commit"]), str(body["verdict_sha256"])
    except ValueError, KeyError, TypeError:
        return ["the sealed marker is not a JSON object with `commit` and `verdict_sha256`"]
    current = ""
    if verdict_path.exists():
        try:
            current = str(json.loads(verdict_path.read_text())["verdict"])
        except ValueError, KeyError, TypeError:
            current = ""
    problems = []
    if run_git(["cat-file", "-e", f"{commit}^{{commit}}"])[0] != 0:
        problems.append(f"commit {commit} does not exist")
    elif run_git(["merge-base", "--is-ancestor", commit, "HEAD"])[0] != 0:
        problems.append(f"commit {commit} is not an ancestor of HEAD")
    else:
        code, text = run_git(["show", f"{commit}:{RESULT_MD}"])
        written = written_verdict(text=text) if code == 0 else ""
        if not written:
            problems.append(f"{RESULT_MD} at {commit} holds no `development_verdict:` value")
        elif written != current:
            problems.append(
                f"{RESULT_MD} at {commit} says {written!r}, but verdict.json says {current!r}"
            )
    if not verdict_path.exists():
        problems.append(f"{verdict_path} is missing")
    elif hashlib.sha256(verdict_path.read_bytes()).hexdigest() != recorded:
        problems.append("verdict.json changed since the sealed marker was written")
    return problems


def sealed_points(*, blocks: pl.DataFrame) -> dict[str, float]:
    """Return the sealed point estimates of C1 to C4 (PA or PN minus O2), with no interval."""
    plan = {
        "C1": ("PA", stats.SERIES_28), "C2": ("PA", stats.SERIES_27),
        "C3": ("PN", stats.SERIES_28), "C4": ("PN", stats.SERIES_27),
    }  # fmt: skip
    out = {}
    for name, (arm, series) in plan.items():
        a = stats.arm_blocks(
            blocks=blocks, arm=arm, series=series, seeds=list(mine.SEEDS), folds=mine.SEALED_FOLDS
        )
        b = stats.arm_blocks(
            blocks=blocks, arm="O2", series=series, seeds=list(mine.SEEDS), folds=mine.SEALED_FOLDS
        )
        if a.rows != b.rows:
            msg = f"{name}: the arms hold {a.rows} and {b.rows} sealed rows"
            raise ValueError(msg)
        out[name] = float((a.full - b.full).sum() / a.rows)
    return out


def run() -> None:
    """Check the sealed marker, score the sealed folds once, and print the sealed checks."""
    mine.require_marker(marker="fixed_code_review", script="e771/e00771_sealed.py")
    root = score.scores_dir()
    problems = marker_problems(marker_path=MARKER, verdict_path=root / "verdict.json", run_git=git)
    if (root / "sealed" / "blocks").exists():
        problems.append("the sealed block was scored already; it is scored once")
    if problems:
        msg = "the sealed block may not be scored: " + "; ".join(problems)
        raise mine.GateFailedError(msg)
    score.score(
        months=list(mine.SEALED_FOLDS), seeds=mine.SEEDS, arms=ARMS, rows="test", window="sealed"
    )
    points = sealed_points(blocks=stats.read_blocks(folder=root / "sealed"))
    development = json.loads((root / "verdict.json").read_text())["verdict"]
    body = {
        "points": points,
        "development_verdict": development,
        "may_port": stats.port_after_sealed(
            development=development,
            sealed_points={stats.SERIES_28: points["C1"], stats.SERIES_27: points["C2"]},
        ),
    }
    (root / "sealed" / "result.json").write_text(json.dumps(body, indent=1, sort_keys=True))
    print(json.dumps(body, indent=1, sort_keys=True), flush=True)


def main() -> None:
    """Run the sealed scorer under the failure guard (a refusal exits 4)."""
    raise SystemExit(mine.run_guarded(phase="sealed", arm="-", main=run))


if __name__ == "__main__":
    main()
