"""Set `model_release` in the manifest of the finished 2026-12 bundle, and update its README line.

Experiment 727 writes `model_release` 0 for every bundle. The 2026-12 bundle is the first release
of the forecasting model that production adopts, so this step sets the number to 1, rewrites the
README sentence that explains the field, and refreshes the SHA-256 of the README in the manifest.
The 2026-10 bundle keeps 0.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

MODEL_RELEASE: Final = 1
OLD_LINE: Final = (
    "(an integer: 0 for a bundle that is not a\n  release of the forecasting model, and otherwise"
    " the release's number, which production sets)"
)
NEW_LINE: Final = (
    "(an integer: 0 for a bundle that is not a\n  release of the forecasting model, and otherwise"
    " the release's number; this bundle is release 1)"
)


def sha256(*, path: Path) -> str:
    """Return the hex SHA-256 of a file.

    Args:
        path: The file to hash.

    Returns:
        The digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Edit the bundle named on the command line in place."""
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", help="the column-renames bundle of the 2026-12 refit")
    bundle = Path(parser.parse_args().bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["refit_month"] == "2026-12", manifest["refit_month"]
    assert manifest["model_release"] == 0, manifest["model_release"]
    readme = (bundle / "README.md").read_text()
    assert OLD_LINE in readme, "README.md no longer holds the model_release sentence"
    (bundle / "README.md").write_text(readme.replace(OLD_LINE, NEW_LINE))
    manifest["model_release"] = MODEL_RELEASE
    manifest["model_release_set_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest["sha256"]["README.md"] = sha256(path=bundle / "README.md")
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("model_release", manifest["model_release"])


if __name__ == "__main__":
    main()
