"""Write `environment.json` into a run folder: the versions of the software that made its fits.

`python record_environment.py RUN_FOLDER UV_LOCK_PATH`
"""

import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

PACKAGES = (
    "torch",
    "numpy",
    "polars",
    "pvlib",
    "scipy",
    "pandas",
    "pyarrow",
    "deltalake",
    "holidays",
    "python-dateutil",
)


def main() -> None:
    """Write the versions of the interpreter and the packages, and the lock file's hash."""
    folder, lock = Path(sys.argv[1]), Path(sys.argv[2])
    record = {
        "python": platform.python_version(),
        **{name: version(name) for name in PACKAGES},
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "environment.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
