# ruff: noqa: E501
"""Experiment 759's sealed-block scorer: runs once, after the development verdict is committed.

The sealed block is the refits 2026-07, 2026-08, 2026-09, and 2026-10 at seeds 0 to 4 for P0, P1, and
P1P, with valid times kept up to the end of the cleaned readings (2026-11-06). The script refuses
(exit code 12) unless `e00759_common.require_sealed_marker` accepts the commit marker, and refuses
when `scores/sealed/sealed_verdict.json` already exists. It stages its output in `scores/sealed.tmp/`, renames the folder at the end, and prints the
points of L1, L2, and L3
(P1 minus P0 at the six, P1 minus P0 at the eight, P1 minus P1P at all 14), pooled over the sealed
rows, and D14's named case at 2026-08: P0's and P1's served CRPS and the share of D14's rows at or
below q01. No interval decides anything, and nothing here is tuned on.
"""

import json
import shutil
import sys
import traceback

import e00759_common as paths
import e00759_score as score
import numpy as np

NAMED_PRIMARY: str = "D14"
NAMED_REFIT: str = "2026-08"


def sealed_points(*, refits: tuple[str, ...]) -> dict[str, float]:
    """Return the pooled points of L1, L2, and L3 over the sealed refits."""
    groups = score.group_masks()
    parts = {arm: score.load_parts(arm=arm, refits=refits) for arm in paths.COUNTED_ARMS}
    out = {}
    for name, (a, b, group) in {
        "L1": ("P1", "P0", "six"),
        "L2": ("P1", "P0", "eight"),
        "L3": ("P1", "P1P", "all"),
    }.items():
        inp = score.contrast_input(a=parts[a], b=parts[b], mask=groups[group])
        out[name] = float(inp.totals.sum() / inp.counts.sum())
    return out


def named_case() -> dict[str, float]:
    """Return D14's CRPS of P0 and P1 and its share of rows at or below q01, at the named refit."""
    labels = score.primary_labels()
    p = labels.index(NAMED_PRIMARY)
    out = {}
    for arm in ("P0", "P1"):
        (part,) = score.load_parts(arm=arm, refits=(NAMED_REFIT,))
        rows = float(part.counts[p].sum())
        out[f"{arm}_crps"] = float(part.served_cell[p].sum() / rows)
        out[f"{arm}_share_below_q01"] = float(part.metrics["cov_q01"][p] / rows)
    return out


def main() -> None:
    """Refuse without the marker or when run before, else score the sealed block once."""
    problem = paths.sealed_marker_problem()
    if problem is not None:
        print(f"sealed scorer refused: {problem}", file=sys.stderr, flush=True)
        sys.exit(paths.EXIT_SEALED)
    verdict_file = paths.SEALED_DIR / "sealed_verdict.json"
    if verdict_file.exists():
        print(f"sealed scorer refused: {verdict_file} exists", file=sys.stderr, flush=True)
        sys.exit(paths.EXIT_SEALED)
    try:
        paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
        staging = paths.SEALED_DIR.with_name(paths.SEALED_DIR.name + ".tmp")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        for refit in paths.SEALED_REFITS:
            score.process_refit(refit=refit, history=[], rc=False)
        points = sealed_points(refits=paths.SEALED_REFITS)
        case = named_case()
        for name, value in points.items():
            print(f"sealed {name}: {value:+.4f} points of capacity (no interval)", flush=True)
        print(f"sealed named case {NAMED_PRIMARY} at {NAMED_REFIT}: {case}", flush=True)
        record = {"points": points, "named_case": case, "code_sha256": paths.code_sha256()}
        assert all(np.isfinite(v) for v in points.values())
        (staging / "sealed_verdict.json").write_text(json.dumps(record, indent=2))
        shutil.rmtree(
            paths.SEALED_DIR, ignore_errors=True
        )  # a folder left by a failed run holds no verdict
        staging.rename(paths.SEALED_DIR)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="sealed", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
