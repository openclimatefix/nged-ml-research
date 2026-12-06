"""Experiment 766: write a review marker in the format that the gates read (session lead only).

A marker records the SHA-256 of every script of this folder and of every pinned file of
experiments 759 and 760, as `e00766_common.marker_body` computes them. The session lead writes a
marker after a review has passed, and no phase writes one.

Usage: python e00766_marker.py write NAME --reviewer TEXT

`NAME` is one of the markers in `e00766_common.MARKER_CHAIN`. The command refuses if a pinned file
differs from its pinned commit, and it overwrites an existing marker of the same name.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import e00766_common as mine


def write_marker(*, name: str, reviewer: str, reviews: Path | None = None) -> Path:
    """Write `<reviews>/<name>.json` from the current scripts and pinned files; return its path.

    Args:
        name: The marker name, one of the review chain.
        reviewer: Who reviewed the code, written into the marker.
        reviews: The folder to write to; the experiment's own review folder when None.

    Returns:
        The path of the marker file.

    Raises:
        DependencyError: If a pinned file of experiment 759 or 760 differs from its pinned commit.
    """
    if name not in mine.MARKER_CHAIN:
        msg = f"unknown marker {name}; the markers are {mine.MARKER_CHAIN}"
        raise ValueError(msg)
    mine.require_dependencies()
    body = {
        **mine.marker_body(),
        "marker": name,
        "reviewer": reviewer,
        "written_at": datetime.now(tz=UTC).isoformat(),
    }
    path = (reviews or mine.reviews_dir()) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1) + "\n")
    return path


def main() -> None:
    """Parse the command line and write the marker."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write")
    write.add_argument("name", choices=mine.MARKER_CHAIN)
    write.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    path = write_marker(name=args.name, reviewer=args.reviewer)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
