"""Experiment 763 phase B: the sealed-block scorer (CPU), run once after the development verdict.

**This file is a copy in structure.** Its marker gate was copied from the branch
`origin/e11-gsp-extended-folds` at commit

    44a618acc8ef7166c29d829a5277dd6615f0d67f

(`e00763_common.E760_COMMIT`; a test compares the two), from
`ml-experiments/00760-gsp-extended-folds-arm-r-family/e00760_sealed.py` (`git`, `refusals`) and
`e00760_common.py` (`sealed_marker_problems`). Changes: the result page and the review marker are
experiment 763's (`RESULT_MD`, `second_review`), the marker file is experiment 763's, the scorer
is `e00763_score.score` with the sealed window, and the points and the veto are experiment 763's
contrasts (Q1, Q2, G_Ca, G_Cb) instead of experiment 760's C1 to C4.

The sealed block is folds 2026-07 to 2026-11 with valid times before 2026-12-01. Readings end on
2026-11-06 14:00 UTC and PV_Live on 2026-10-14 23:30 UTC, so fold 2026-11 scores about 6 days and
its capacity is a held value. **The scorer refuses (exit 5) unless
`<data>/reviews/sealed_marker.json` holds** `{"commit": <sha>, "verdict_sha256": <sha256 of
phase B's scores/verdict.json>}` and all of these are true:

1. the commit exists (`git cat-file -e`) and is an ancestor of `HEAD` (`git merge-base
   --is-ancestor`);
2. `result.md` at that commit holds a line `development_verdict:` or a heading "Development
   verdict" (`git show`);
3. `scores/verdict.json` as it is now hashes to `verdict_sha256`;
4. `scores/sealed/meta.json` does not exist yet, so the block is scored once;
5. the review marker `second_review` records this script as it is now.

It then scores the sealed folds with the development scorer's functions and the sealed window
(`e00763_score.sealed_window`; the development scorer's command line cannot name it), writes
`scores/sealed/`, and prints the sealed point estimates of Q1, Q2, G_Ca, and G_Cb and the veto.
**The sealed block can veto a port and cannot create one**: a development improvement is vetoed if
its sealed gap to RL or its sealed placebo contrast has a point estimate at or above 0. The
numbers are reported and never tuned on. The sealed scorer does not stop on the climatology
rule: `score` writes the tables and `meta.json` (the once-only mark), and the rule's finding goes
into `result.json`, so a stop cannot spend the sealed block without a result.

**Two limits of the sealed block.** Its strata thresholds (the top decile of forecast shortwave and
of the forecast clear-sky index, and of the observed load factor) come from the sealed rows
themselves, not from the development rows. PV_Live ends on 2026-10-14, so the outcome stratum
(the top decile of PV_Live's observed load factor) is empty or nearly empty for the folds after
that date, and the forecast strata carry the sealed comparison.

Usage: python e00763_sealed.py   (with `E763_PHASE=B`; `run_fits.sh --phase-b --sealed`)

Exit codes: see `e00763_common` (5 when the sealed marker does not hold).
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00763_common as common
import e00763_score as score

SEALED_MARKER_NAME: Final[str] = "sealed_marker.json"
RESULT_MD: Final[str] = f"docs/ml-experiments/{common.NAME}/result.md"
"""The write-up's path in the repository; the sealed marker's commit must hold the verdict in it."""
REPO_DIR: Final[Path] = common.CODE_DIR.parents[1]
POINT_NAMES: Final[tuple[str, ...]] = ("Q1", "Q2", "G_Ca", "G_Cb")


class SealedRefusedError(common.GateError):
    """The sealed marker is missing, or does not match the committed development verdict."""


def sealed_marker_path() -> Path:
    """Return the sealed marker's path (in the experiment's own `reviews/` folder)."""
    return common.reviews_dir() / SEALED_MARKER_NAME


def git(arguments: list[str]) -> tuple[int, str]:
    """Run `git` in the repository and return its exit code and standard output."""
    done = subprocess.run(
        ["git", "-C", str(REPO_DIR), *arguments],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return done.returncode, done.stdout


def sealed_marker_problems(*, marker_path: Path, verdict_path: Path, git: Any) -> list[str]:
    """Return why the sealed block may not be scored (an empty list when it may).

    The marker holds `{"commit": <sha>, "verdict_sha256": <sha256 of scores/verdict.json>}`.

    Args:
        marker_path: The marker file.
        verdict_path: `scores/verdict.json` as it is now.
        git: A function taking git arguments and returning `(exit code, stdout)`.

    Returns:
        One sentence per failed condition.
    """
    if not marker_path.exists():
        return [f"the sealed marker {marker_path} is missing"]
    try:
        body = json.loads(marker_path.read_text())
        commit, recorded = str(body["commit"]), str(body["verdict_sha256"])
    except ValueError, KeyError, TypeError:
        return ["the sealed marker is not a JSON object with `commit` and `verdict_sha256`"]
    problems = []
    if git(["cat-file", "-e", f"{commit}^{{commit}}"])[0] != 0:
        problems.append(f"commit {commit} does not exist")
    elif git(["merge-base", "--is-ancestor", commit, "HEAD"])[0] != 0:
        problems.append(f"commit {commit} is not an ancestor of HEAD")
    else:
        code, text = git(["show", f"{commit}:{RESULT_MD}"])
        if code != 0 or not any(
            line.strip()
            .lstrip("#* ")
            .lower()
            .startswith(("development_verdict:", "development verdict"))
            for line in text.splitlines()
        ):
            problems.append(f"{RESULT_MD} at {commit} holds no development verdict")
    if not verdict_path.exists():
        problems.append(f"{verdict_path} is missing")
    elif hashlib.sha256(verdict_path.read_bytes()).hexdigest() != recorded:
        problems.append("verdict.json changed since the sealed marker was written")
    return problems


def refusals(*, root: Path) -> list[str]:
    """Return why the sealed block may not be scored now (an empty list when it may).

    Args:
        root: The folder of phase B's scores (`common.scores_dir()`).

    Returns:
        One sentence per reason the sealed block may not be scored; empty if it may.
    """
    problems = sealed_marker_problems(
        marker_path=sealed_marker_path(), verdict_path=root / "verdict.json", git=git
    )
    if (root / score.sealed_window().folder / "meta.json").exists():
        problems.append("the sealed block was scored already; it is scored once")
    return problems


def sealed_veto(*, verdict: dict[str, Any], points: dict[str, float]) -> dict[str, Any]:
    """Return the sealed block's veto of a development improvement (it cannot create one).

    Args:
        verdict: Phase B's development `verdict.json` (its `improvement` flags per arm).
        points: The sealed point estimates of `POINT_NAMES`.

    Returns:
        Per improving arm, whether the sealed gap to RL or the sealed placebo contrast has a point
        estimate at or above 0, and the resulting production status.
    """
    placebo = {"Ca": "Q1", "Cb": "Q2"}
    vetoed = {
        arm: bool(points[f"G_{arm}"] >= 0 or points[placebo[arm]] >= 0)
        for arm, flag in verdict["improvement"].items()
        if flag
    }
    if any(vetoed.values()):
        status = "port vetoed: the sealed sign of an improving arm is not below 0"
    elif vetoed:
        status = "development improvement kept: the sealed signs agree"
    else:
        status = "no development improvement; the sealed block creates none"
    return {"vetoed": vetoed, "production_status": status}


def sealed_points(*, folder: Path, verdict: dict[str, Any]) -> dict[str, Any]:
    """Return the sealed point estimates and the veto, from the sealed scorer's contrasts.

    Args:
        folder: The sealed scores folder.
        verdict: The development `verdict.json`.

    Returns:
        The sealed point estimates and the veto.
    """
    contrasts = json.loads((folder / "contrasts.json").read_text())
    meta = json.loads((folder / "meta.json").read_text())
    points = {
        f"{name}|{series}": float(contrasts[f"{name}|{series}|all"]["point"])
        for name in POINT_NAMES
        for series in common.SERIES
        if f"{name}|{series}|all" in contrasts
    }
    missing = [name for name in POINT_NAMES if f"{name}|28" not in points]
    if missing:
        (folder / "result.json").write_text(
            json.dumps(
                {
                    "error": f"no series 28 'all' contrast for {missing}",
                    "contrasts": contrasts, "climatology_rule": meta["climatology_rule"],
                },
                indent=1, sort_keys=True, default=str,
            )
        )  # fmt: skip
        msg = f"the sealed contrasts lack series 28 for {missing}; raw contrasts are in result.json"
        raise SealedRefusedError(msg)
    primary = {name: points[f"{name}|28"] for name in POINT_NAMES}
    return {
        "points": points,
        "veto": sealed_veto(verdict=verdict, points=primary),
        "development_points": {k: v["point"] for k, v in verdict["contrasts"].items()},
        "note": "reported without intervals and never tuned on",
        "climatology_rule": meta["climatology_rule"],
    }


def run() -> None:
    """Check the sealed marker, score the sealed folds once, and print the sealed points.

    Raises:
        GateError: If this is not a phase B process, or the review marker is stale.
        SealedRefusedError: If the sealed marker, the verdict, or the once-only rule refuses.
    """
    if not common.is_phase_b():
        msg = f"the sealed scorer is phase B's: set {common.PHASE_ENV}=B"
        raise common.GateError(msg)
    if common.is_smoke():
        msg = "the sealed scorer refuses smoke mode"
        raise common.GateError(msg)
    common.gate_command(command="sealed", smoke=False, script=Path(__file__).name)
    root = common.scores_dir()
    problems = refusals(root=root)
    if problems:
        msg = "the sealed block may not be scored: " + "; ".join(problems)
        raise SealedRefusedError(msg)
    window = score.sealed_window()
    score.score(months=window.folds, seeds=common.SEEDS, window=window, stop_on_climatology=False)
    verdict = json.loads((root / "verdict.json").read_text())
    body = sealed_points(folder=root / window.folder, verdict=verdict)
    target = root / window.folder / "result.json"
    target.write_text(json.dumps(body, indent=1, sort_keys=True, default=str))
    print(json.dumps(body, indent=1, sort_keys=True), flush=True)


def main() -> None:
    """Run the sealed scorer under the failure guard (a refusal exits 5)."""

    def work() -> None:
        try:
            run()
        except common.GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr, flush=True)
            raise SystemExit(common.MISSING_MARKER_EXIT) from error

    raise SystemExit(k740.run_guarded(phase="sealed 763", arm="Ca0", main=work))


if __name__ == "__main__":
    main()
