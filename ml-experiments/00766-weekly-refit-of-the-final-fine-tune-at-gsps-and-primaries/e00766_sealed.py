# ruff: noqa: E501
"""Experiment 766: score the sealed block once, after the development verdict is committed (CPU).

The sealed block is the grid supply point folds 2026-07 to 2026-11 and the Primary refit 2026-08.
The script refuses to run unless both hold:

- `reviews/dev_verdict_committed.json` names a git commit that is an ancestor of `HEAD` and holds
  the SHA-256 of `scores/dev/verdict.json` as it is now, so the development verdict is committed
  before any sealed number is read;
- experiment 760's own sealed marker exists, so experiment 760 has scored its sealed block first
  and this experiment never reads arm R's sealed scores before it.

The sealed block can veto a port but cannot create one. The script scores arms M, W, and P on the
sealed block, computes W1 and W2 on it, and writes `scores/sealed/sealed.json` with the sign of each
contrast and the port decision of each network (the development reading, the sealed sign, and the
seam flag from the development verdict). The fits and read-outs of the sealed block run through
`e00766_gsp.py` and `e00766_primary.py` with the sealed months, after the same gates, in phase
`PSF` of `run_phases.sh`; this script refuses while any of their forecast files is missing.

Usage: python e00766_sealed.py
"""

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import e00766_common as mine
import e00766_report as report
import e00766_score as score
import e00766_stats as stats

SEALED: score.Window = score.Window(
    "sealed", mine.GSP_SEALED_FOLDS, mine.PRIMARY_SEALED_REFITS, None, "sealed"
)


class SealedRefusedError(RuntimeError):
    """The sealed block may not be scored yet."""


def verdict_path() -> Path:
    """Return the development verdict file."""
    return mine.experiment_root() / "scores" / "dev" / "verdict.json"


def committed_record() -> Path:
    """Return the record that says the development verdict is committed."""
    return mine.reviews_dir() / "dev_verdict_committed.json"


def missing_sealed_forecasts() -> list[Path]:
    """Return the sealed-block forecast files that phase PSF should have written and did not."""
    wanted = [
        score.gsp_folder(arm=arm, rows="test") / f"{month}_s{seed}.parquet"
        for arm in ("W", "M")
        for month in mine.GSP_SEALED_FOLDS
        for seed in mine.GSP_SEEDS
    ]
    for refit in mine.PRIMARY_SEALED_REFITS:
        wanted += [
            score.primary_folder(arm=arm) / f"{refit}_s{seed}.parquet"
            for arm in ("W", "M")
            for seed in mine.PRIMARY_SEEDS
        ]
    return [path for path in wanted if not path.exists()]


def sealed_checks() -> list[str]:
    """Return the check records of the sealed block that PSF writes: scans and origin tests."""
    return [
        "scan_gsp_W_sealed",
        "scan_primary_W_sealed",
        *(f"origin_test_gsp_{month}" for month in mine.GSP_SEALED_FOLDS),
        *(f"origin_test_primary_{refit}" for refit in mine.PRIMARY_SEALED_REFITS),
    ]


def unpassed_sealed_checks() -> list[str]:
    """Return the sealed-block check records that are missing or did not pass."""
    folder = mine.experiment_root() / "checks"
    bad = []
    for name in sealed_checks():
        path = folder / f"{name}.json"
        if not path.exists() or not json.loads(path.read_text()).get("passed"):
            bad.append(name)
    return bad


def check_may_score() -> None:
    """Raise `SealedRefusedError` unless the development verdict is committed and 760 scored first.

    It also refuses once `scores/sealed/sealed.json` exists, because the sealed block is scored once.
    """
    done = mine.experiment_root() / "scores" / "sealed" / "sealed.json"
    if done.exists():
        msg = f"{done} exists: the sealed block is scored once and is never rescored"
        raise SealedRefusedError(msg)
    if not verdict_path().exists():
        msg = f"{verdict_path()} is missing: the development verdict comes first"
        raise SealedRefusedError(msg)
    record = committed_record()
    if not record.exists():
        msg = f"{record} is missing: commit the development verdict, then write the record"
        raise SealedRefusedError(msg)
    body = json.loads(record.read_text())
    digest = hashlib.sha256(verdict_path().read_bytes()).hexdigest()
    if body.get("verdict_sha256") != digest:
        msg = "the development verdict changed after it was committed"
        raise SealedRefusedError(msg)
    ancestor = subprocess.run(
        [
            "git",
            "-C",
            str(mine.REPO_DIR),
            "merge-base",
            "--is-ancestor",
            str(body["commit"]),
            "HEAD",
        ],
        check=False,
        capture_output=True,
    )
    if ancestor.returncode != 0:
        msg = f"commit {body['commit']} is not an ancestor of HEAD"
        raise SealedRefusedError(msg)
    missing = missing_sealed_forecasts()
    if missing:
        msg = f"{len(missing)} sealed forecast files are missing, such as {missing[0]}; run phase PSF first"
        raise SealedRefusedError(msg)
    unpassed = unpassed_sealed_checks()
    if unpassed:
        msg = (
            f"the sealed block's origin tests and scans are missing or failed: {unpassed}; run PSF"
        )
        raise SealedRefusedError(msg)
    if not mine.E760_SEALED_MARKER.exists():
        msg = f"{mine.E760_SEALED_MARKER} is missing: experiment 760 scores its sealed block first"
        raise SealedRefusedError(msg)


def run() -> None:
    """Score the sealed block and write the sealed signs and the port decisions."""
    check_may_score()
    dev = json.loads(verdict_path().read_text())
    gsp_seeds = tuple(dev["W1"].get("seeds", mine.GSP_SEEDS))
    placebo_gsp = mine.GSP_SEEDS
    score.score_gsp(
        months=list(SEALED.gsp_folds),
        seeds=gsp_seeds,
        placebo=placebo_gsp,
        window=SEALED,
        rows="test",
        arms=("M", "W"),
    )
    score.score_primary(
        refits=list(SEALED.primary_refits),
        seeds=mine.PRIMARY_SEEDS,
        placebo=mine.PRIMARY_SEEDS,
        window=SEALED,
        arms=("M", "W"),
    )
    folder = mine.experiment_root() / "scores" / "sealed"
    gsp = report.read_folder(folder=folder / "blocks", network="gsp")
    pri = report.read_folder(folder=folder / "blocks", network="primary")
    w1 = report.contrast_of(blocks=gsp, units=["S28"], a="W", b="M", seeds=gsp_seeds)
    w2 = report.contrast_of(
        blocks=pri, units=list(mine.SIGNED_MW), a="W", b="M", seeds=mine.PRIMARY_SEEDS
    )
    flags = dev["seam_flags"]
    out = {
        "gsp": {
            "sealed_point": w1["point"], "lower": w1["lower"], "upper": w1["upper"],
            **stats.port_decision(
                reading=dev["W1"]["reading"], sealed_point=w1["point"], seam_flagged=flags["gsp"]
            ),
        },
        "primary": {
            "sealed_point": w2["point"], "lower": w2["lower"], "upper": w2["upper"],
            **stats.port_decision(
                reading=dev["W2"]["reading"], sealed_point=w2["point"], seam_flagged=flags["primary"]
            ),
        },
        "scored_at": datetime.now().astimezone().isoformat(),
    }  # fmt: skip
    mine.atomic_json(obj=out, path=folder / "sealed.json")
    print(json.dumps(out, indent=1), flush=True)


def main() -> None:
    """Run under the failure guard."""
    mine.require_marker(marker="fixed_code_review", script="e766/e00766_sealed.py")
    raise SystemExit(mine.run_guarded(phase="sealed", arm="-", main=run))


if __name__ == "__main__":
    main()
