"""Paths, arms, seeds, and run guards shared by experiment 745's fit and score scripts.

Every output of experiment 745 goes to its own data folder (`DATA_DIR`), which `E00745_DATA_DIR`
redirects for a smoke test. Nothing here writes to an earlier experiment's folder.

Three guards apply to every script that writes a stored file:

- **Code-hash stamp.** `code_stamp` hashes the scripts that produce a file together with the run's
  options. `claim` returns False (skip) only when the file and its stamp exist and the stamp
  matches; it raises `RefuseOverwriteError` when the file exists with another stamp or none, so a
  rerun never replaces a stored result that another page may cite. The owner deletes a file by
  hand to rebuild it.
- **Failure record.** `guarded_main` runs a script's `main`; on any exception it writes the
  message, the traceback, the command line, and the time to `failures/` and exits with
  `FAILURE_EXIT_CODE` (3), which differs from the budget stop (8) and from the GPU launcher's
  refusal to start a job while the GPU is busy.
- **Imported attributes.** `require_attributes` raises at import if an attribute a script takes
  from another experiment's module does not exist.
"""

import hashlib
import json
import os
import sys
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Final, Literal

from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final[str] = "00745-ens-interpolation-fast-path-for-shipping-models"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00745_DATA_DIR"])
    if "E00745_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
CODE_DIR: Final[Path] = Path(__file__).resolve().parent
FAILURE_EXIT_CODE: Final[int] = 3
"""Exit code of a script that failed; the budget stop is 8."""
BUDGET_EXIT_CODE: Final[int] = 8
GPU_MEMORY_CAP_GB: Final[float] = 12.0
"""The ML manager's cap on one GPU process's memory."""

type SolarInputType = Literal["C", "PM", "PMS", "IX"]
type SolarArmType = Literal["C30", "PM30", "PMw10", "IX30"]
type WindArmType = Literal["WC20", "WS20"]
type WindInputType = Literal["WC", "WS"]

SOLAR_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 130))
"""Seeds of arms C30 and PM30; their halves 100-114 and 115-129 form the placebo."""
PMW_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 110))
WIND_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))


@dataclass(frozen=True)
class SolarArm:
    """One solar arm: its inputs, its seeds, and the column that marks its training rows."""

    inputs: SolarInputType
    seeds: tuple[int, ...]
    daylight: str


SOLAR_ARMS: Final[dict[SolarArmType, SolarArm]] = {
    "C30": SolarArm(inputs="C", seeds=SOLAR_SEEDS, daylight="daylight"),
    "PM30": SolarArm(inputs="PM", seeds=SOLAR_SEEDS, daylight="daylight"),
    "PMw10": SolarArm(inputs="PM", seeds=PMW_SEEDS, daylight="daylight_window"),
    "IX30": SolarArm(inputs="IX", seeds=SOLAR_SEEDS, daylight="daylight"),
}
"""Arms C30's and IX30's `daylight` is experiment 666's window rule; arm PM's file holds both rules.

Arm IX30 refits experiment 742's arm IX recipe with arm PM30's thirty seeds, so that the paired step
gate compares two thirty-seed forecasts."""
E742_IX_INPUTS_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00742-solar-backtest-with-interpolated-cloudiness"
    / "solar_inputs"
    / "IX"
)
"""Experiment 742's stored arm IX inputs, which arm IX30 reads and never writes."""

WIND_ARMS: Final[dict[WindArmType, WindInputType]] = {"WC20": "WC", "WS20": "WS"}


def solar_inputs_dir(*, inputs: SolarInputType) -> Path:
    """Return the folder of one parquet per solar farm holding one input recipe's 18 inputs.

    Recipe IX is experiment 742's stored folder, read only; the others are experiment 745's own.
    """
    if inputs == "IX":
        return E742_IX_INPUTS_DIR
    return DATA_DIR / "solar_inputs" / inputs


def wind_features_dir(*, inputs: WindInputType) -> Path:
    """Return the folder of one parquet per wind farm holding one recipe's case summaries."""
    return DATA_DIR / "wind_features" / inputs


def fit_dir(*, arm: str) -> Path:
    """Return the folder of an arm's per-refit, per-seed quantile tables and loss histories."""
    return DATA_DIR / "fits" / arm


def model_dir(*, arm: str) -> Path:
    """Return the folder of an arm's network state files, named by network, arm, refit, seed."""
    return DATA_DIR / "models" / arm


def export_path(*, arm: str) -> Path:
    """Return the arm's served forecast, laid out as experiment 666's file of its technology."""
    name = "wind.parquet" if arm.startswith("W") else "solar.parquet"
    return DATA_DIR / "export" / arm / name


class RefuseOverwriteError(RuntimeError):
    """A stored output exists with a different code-hash stamp, or with none."""


def code_stamp(*, scripts: Iterable[Path], options: str) -> str:
    """Return the SHA-256 of the scripts' bytes and of the run's options.

    Args:
        scripts: The scripts whose code produces the output.
        options: The command-line options and any other setting that changes the output.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256(options.encode())
    for script in sorted(Path(s).resolve() for s in scripts):
        digest.update(script.name.encode())
        digest.update(script.read_bytes())
    return digest.hexdigest()


def stamp_path(path: Path) -> Path:
    """Return the sidecar file that holds an output's stamp."""
    return path.with_name(path.name + ".stamp.json")


def claim(*, path: Path, stamp: str) -> bool:
    """Return True when `path` must be written, False when it exists with the same stamp.

    Args:
        path: The output to be written.
        stamp: The code-hash stamp of the run that would write it.

    Returns:
        True when `path` does not exist, False when it exists with the same stamp.

    Raises:
        RefuseOverwriteError: When `path` exists with another stamp or with no stamp.
    """
    sidecar = stamp_path(path)
    if not path.exists():
        return True
    if sidecar.exists() and json.loads(sidecar.read_text()).get("stamp") == stamp:
        return False
    msg = (
        f"{path} exists from other code or options; it is never overwritten. Delete it and "
        f"{sidecar.name} by hand to rebuild it."
    )
    raise RefuseOverwriteError(msg)


def write_stamp(*, path: Path, stamp: str, extra: dict[str, object] | None = None) -> None:
    """Write `path`'s stamp sidecar atomically, after `path` itself is in place."""
    sidecar = stamp_path(path)
    tmp = sidecar.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"stamp": stamp, "written": f"{datetime.now(tz=UTC)}"} | (extra or {}))
    )
    tmp.rename(sidecar)


def require_attributes(*, required: dict[ModuleType, Iterable[str]]) -> None:
    """Raise if a module lacks an attribute that a script takes from it.

    Args:
        required: The attribute names that the script takes from each module.

    Returns:
        None.

    Raises:
        AttributeError: Naming every missing attribute.
    """
    missing = [
        f"{module.__name__}.{name}"
        for module, names in required.items()
        for name in names
        if not hasattr(module, name)
    ]
    if missing:
        msg = f"imported modules lack: {', '.join(missing)}"
        raise AttributeError(msg)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        folder = DATA_DIR / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(tz=UTC)
        record = {
            "script": Path(sys.argv[0]).name,
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "traceback": traceback.format_exc(),
        }
        path = folder / f"{Path(sys.argv[0]).stem}_{now:%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)
