"""Experiment 776: set the refit time, training cut-off, and release number in the finished bundle (CPU).

`e00740_bundle.py` writes `refit_time_utc` as 00:00 UTC on the first of the refit month and
`training_cutoff_utc` as 3.5 hours earlier, because experiment 740 refitted on the first of the
month. Experiment 776 refits at `--refit-time` (a later day of the month), so this step rewrites the
two fields and the cut-off rule, sets `model_release` to 1 (as `e00776_run.py` already did, checked
here), rewrites the sentence of the bundle's README that explains the field, and refreshes the SHA-256
of every file whose bytes changed. The knot positions are unaffected: knot k is the first of month k
(experiment 774 found the same).

Usage: python e00776_finalise.py BUNDLE_DIR --refit-time 2026-12-08T00:00:00+00:00
"""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

OLD_LINE = "`model_release` (0: this bundle is not a release of the\n  forecasting model)"
NEW_LINE = "`model_release` (1: this bundle is release 1 of the\n  forecasting model)"


def sha256(*, path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Edit the bundle named on the command line in place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--refit-time", required=True)
    args = parser.parse_args()
    bundle = Path(args.bundle).resolve()
    refit = datetime.fromisoformat(args.refit_time)
    assert refit.tzinfo is not None
    assert os.environ.get("E00776_REFIT_TIME") == args.refit_time, (
        "differs from the fit's refit time"
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["refit_month"] == refit.strftime("%Y-%m"), manifest["refit_month"]
    assert manifest["model_release"] == 1, manifest["model_release"]
    manifest["refit_time_utc"] = refit.isoformat()
    manifest["training_cutoff_utc"] = (refit - timedelta(hours=3.5)).isoformat()
    manifest["training_cutoff_rule"] = (
        "the fold's cutoff is the refit time; no power reading after the cutoff minus 3.5 hours is "
        "read in training"
    )
    readme = (bundle / "README.md").read_text()
    assert OLD_LINE in readme, "README.md no longer holds the model_release sentence"
    (bundle / "README.md").write_text(readme.replace(OLD_LINE, NEW_LINE))
    readme = (
        (bundle / "README.md")
        .read_text()
        .replace(
            "refit of research experiment 740's lag network",
            "refit of research experiment 776's lag network (recipe of experiment 740's arm R)",
        )
    )
    (bundle / "README.md").write_text(readme)
    manifest["sha256"]["README.md"] = sha256(path=bundle / "README.md")
    manifest["finalised_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for name, digest in manifest["sha256"].items():
        assert sha256(path=bundle / name) == digest, name
    print("refit", manifest["refit_time_utc"], "cutoff", manifest["training_cutoff_utc"])


if __name__ == "__main__":
    main()
