"""Experiment 781: the experiment folders a 781 script needs on `PYTHONPATH`.

Experiment 781 reads experiment 779's stored forecasts and reuses experiment 779's gate helpers,
settings, and scorer, which import experiment 778's settings and table helpers. The mixture output
layer comes from experiment 397, through experiment 779's `e00779_model`, which also imports the K1
classes of experiments 545, 559, 560, 565, 572, 574, 591, and 677. Every 781 script is run with all
of them on `PYTHONPATH`, with `src` first:

```bash
PYTHONPATH=$(python ml-experiments/00781-*/e00781_paths.py) python ml-experiments/00781-*/<script>
```

The launcher passes the same value to every chain it starts, and the tests insert the folders into
`sys.path` themselves.
"""

import os
import sys
from pathlib import Path
from typing import Final

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
"""This experiment's code folder."""
REPO_ROOT: Final[Path] = CODE_DIR.parents[1]
"""The repository root, which holds `src/` and `ml-experiments/`."""
EXPERIMENT_IDS: Final[tuple[str, ...]] = (
    "00779",
    "00397",
    "00545",
    "00559",
    "00560",
    "00565",
    "00572",
    "00574",
    "00591",
    "00677",
    "00778",
)
"""The experiments whose folders the 781 scripts import, directly or through experiment 779."""


def experiment_folders() -> list[Path]:
    """Return this folder, then each folder of `EXPERIMENT_IDS`.

    Returns:
        The folders, in import order.

    Raises:
        FileNotFoundError: If an id matches no folder or more than one.
    """
    folders = [CODE_DIR]
    for experiment_id in EXPERIMENT_IDS:
        matches = sorted((REPO_ROOT / "ml-experiments").glob(f"{experiment_id}-*"))
        if len(matches) != 1:
            msg = f"experiment {experiment_id} matches {len(matches)} folders, not one"
            raise FileNotFoundError(msg)
        folders.append(matches[0])
    return folders


def pythonpath() -> str:
    """Return the `PYTHONPATH` value of every 781 script: `src`, then the experiment folders."""
    return os.pathsep.join(str(path) for path in [REPO_ROOT / "src", *experiment_folders()])


def add_to_sys_path() -> None:
    """Put every folder of `pythonpath` on `sys.path`, for a test that imports the scripts."""
    for folder in reversed(pythonpath().split(os.pathsep)):
        if folder not in sys.path:
            sys.path.insert(0, folder)


if __name__ == "__main__":
    print(pythonpath())
