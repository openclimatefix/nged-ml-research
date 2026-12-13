"""Experiment 780: the review gate, the output folders, the exit codes, and the sealed months.

Three review markers gate every real (non-smoke) phase, and each is written only when its review
passes. The order is: `code_review` (the first review of the code), `fixed_code_review` (the review
of the fixed code), then the smoke test on the real device and files, then `smoke_review`. A real
chain, the launcher, the look-ahead test, the scorer, and the report all need all three markers.

Each marker is `review/<marker>.json` in the experiment's data folder and holds, under `scripts`,
the sha256 of every Python file directly in this folder: the body that `python e00780_gate.py
hashes` prints, and the body that `ml-experiments/gate_record.py record` writes (its `fingerprint`
command prints the sha256 that a reviewer's verdict file names). A phase refuses, with exit code
`EXIT_GATE`, if a marker is missing or any hash differs from the file on disk now, including a file
that is new or gone. The files of experiments 713, 778, and 779 that 780 imports are not hashed
here; each is covered by its own experiment's gate. A `--smoke` run skips the gate and writes only
under `--smoke-dir`, a folder under `.claude/scratch/`.

A script given test months refuses every month from `sealed_from_month` onwards unless it is given
`--sealed`, also with `EXIT_GATE`.

The exit codes differ, so a supervisor can tell the cases apart:

- `EXIT_GATE` (5): a review gate or the sealed-month check refused the phase;
- `EXIT_CHAIN_FAILED` (6): a chain raised; its folder holds `failure.json` with the traceback;
- `EXIT_GPU_BUSY` (7): the launcher found another process on the GPU and started nothing;
- `EXIT_STOP_LINE` (8): the launcher reached the stop line of GPU-process-hours;
- `EXIT_PHASE_REFUSED` (9): the launcher's phase needs an earlier result or a choice that is
  missing.

Usage: `python e00780_gate.py hashes` prints a marker body.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Final, Literal

from e00779_gate import check_months as check_months_779
from e00779_settings import FRANCE_779
from e00780_settings import SETTINGS_BY_NAME, MsaSettings
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MarkerType = Literal["code_review", "fixed_code_review", "smoke_review"]
MARKERS: Final[tuple[MarkerType, ...]] = ("code_review", "fixed_code_review", "smoke_review")

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
"""The experiment's code folder, whose Python files every marker hashes."""
SCRATCH_DIR: Final[Path] = CODE_DIR.parents[1] / ".claude" / "scratch"
"""The only folder a `--smoke` run may write under."""
SMOKE_DIR: Final[Path] = SCRATCH_DIR / "e00780_smoke"
"""Where a `--smoke` run writes by default."""
EXIT_GATE: Final[int] = 5
EXIT_CHAIN_FAILED: Final[int] = 6
EXIT_GPU_BUSY: Final[int] = 7
EXIT_STOP_LINE: Final[int] = 8
EXIT_PHASE_REFUSED: Final[int] = 9


class GateError(RuntimeError):
    """A review marker is missing, or a script changed after the review it records."""


def script_hashes(*, code_dir: Path = CODE_DIR) -> dict[str, str]:
    """Return the sha256 of every Python file directly in a code folder, by file name.

    The same files and the same digest as `gate_record.script_hashes`, so a marker that
    `gate_record.py` writes passes this gate.

    Args:
        code_dir: The code folder; the experiment's own by default.

    Returns:
        The hashes, sorted by file name.
    """
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(code_dir.glob("*.py"))
    }


def fingerprint(*, hashes: dict[str, str]) -> str:
    """Return the sha256 of the canonical JSON of the hashes, as `gate_record.fingerprint` does.

    Args:
        hashes: The hash of each file, by name.

    Returns:
        The fingerprint a reviewer's verdict file names.
    """
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def experiment_dir(*, settings: MsaSettings) -> Path:
    """Return the experiment's data folder."""
    return ML_EXPERIMENTS_DATA_DIR / settings.experiment_slug


def input_tables(*, settings: MsaSettings) -> Path:
    """Return the folder of experiment 778's built tables, which 780 only reads."""
    return ML_EXPERIMENTS_DATA_DIR / settings.base.input_slug / "tables"


def require_markers(*, settings: MsaSettings, code_dir: Path = CODE_DIR) -> None:
    """Refuse to continue unless every marker exists and records every script as it is now.

    Args:
        settings: The run settings, which name the experiment's data folder.
        code_dir: The code folder whose scripts the markers must record.

    Raises:
        GateError: If a marker is missing or unreadable, or a file's hash differs, or a file is
            new or gone.
    """
    now = script_hashes(code_dir=code_dir)
    for marker in MARKERS:
        path = experiment_dir(settings=settings) / "review" / f"{marker}.json"
        if not path.is_file():
            msg = f"review marker {path} is missing; this phase waits for its review"
            raise GateError(msg)
        try:
            recorded: dict[str, str] = json.loads(path.read_text())["scripts"]
        except (ValueError, KeyError, TypeError) as error:
            msg = f"review marker {path} is not readable: {error}"
            raise GateError(msg) from error
        changed = sorted(
            name for name in set(recorded) | set(now) if recorded.get(name) != now.get(name)
        )
        if changed:
            msg = f"scripts changed since the review recorded in {path}: {changed}"
            raise GateError(msg)
    print(f"Review markers {list(MARKERS)} found; {len(now)} script hashes match.", flush=True)


def output_root(*, settings: MsaSettings, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Return the folder a phase writes under: the experiment's data folder, or the smoke folder.

    Args:
        settings: The run settings.
        smoke: Whether this is a smoke run.
        smoke_dir: The smoke run's folder, which must lie under `SCRATCH_DIR`.

    Returns:
        The folder, created if missing.

    Raises:
        ValueError: If the smoke folder is not under `SCRATCH_DIR`.
    """
    if smoke and not smoke_dir.resolve().is_relative_to(SCRATCH_DIR.resolve()):
        msg = f"the smoke folder {smoke_dir} is not under {SCRATCH_DIR}"
        raise ValueError(msg)
    root = smoke_dir if smoke else experiment_dir(settings=settings)
    root.mkdir(parents=True, exist_ok=True)
    return root


def gate_or_smoke(*, settings: MsaSettings, smoke: bool, smoke_dir: Path = SMOKE_DIR) -> Path:
    """Check the gate of a real run, and return the folder the phase writes under.

    A refused real run exits with `EXIT_GATE`.

    Args:
        settings: The run settings.
        smoke: Whether this is a smoke run, which skips the gate.
        smoke_dir: The smoke run's folder.

    Returns:
        The output folder.
    """
    if not smoke:
        try:
            require_markers(settings=settings)
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr, flush=True)
            sys.exit(EXIT_GATE)
    return output_root(settings=settings, smoke=smoke, smoke_dir=smoke_dir)


def check_months(*, settings: MsaSettings, months: list[str], sealed: bool) -> None:
    """Exit with `EXIT_GATE` if a month is sealed and the run was not given `--sealed`.

    Args:
        settings: The run settings, whose country names the first sealed month.
        months: The test months, `YYYY-MM`.
        sealed: Whether `--sealed` was given.
    """
    check_months_779(settings=settings.base, months=months, sealed=sealed)


ABLATION_CHOICE: Final[dict[str, str]] = {
    "T-mm": "m-t-mean",
    "T-mean": "m-t-mean",
    "T-max": "m-t-max",
    "T-min": "m-t-min",
}
"""Experiment 779's best-ranked daily temperature summary, mapped to the ablation arm 780 runs."""


def ablation_ranking() -> dict[str, float]:
    """Return each daily temperature summary's MAE in experiment 779's ablation, over its scopes.

    `T-mm`, `T-max`, and `T-min` take their `treatment_mean`, and `T-mean` its `reference_mean`,
    each averaged over 779's four scopes (ordinary winter weekdays and the coldest tenth of days,
    each at all hours and at midday).

    Returns:
        The label mapped to its mean MAE in MW, best first.

    Raises:
        FileNotFoundError: If experiment 779 has not scored its ablation.
    """
    scores = ML_EXPERIMENTS_DATA_DIR / FRANCE_779.experiment_slug / "scores" / "ablation.json"
    if not scores.is_file():
        msg = f"{scores} is missing; experiment 779's ablation must be scored first"
        raise FileNotFoundError(msg)
    contrasts: dict[str, dict] = json.loads(scores.read_text())["contrasts"]
    values: dict[str, list[float]] = {}
    reference: dict[str, float] = {}
    for result in contrasts.values():
        values.setdefault(str(result["label"]), []).append(float(result["treatment_mean"]))
        reference[str(result["scope"])] = float(result["reference_mean"])
    values["T-mean"] = list(reference.values())
    means = {label: sum(maes) / len(maes) for label, maes in values.items()}
    return dict(sorted(means.items(), key=lambda item: item[1]))


def ranked_ablation_arm() -> str:
    """Return the ablation arm that experiment 779's ranking chooses (`ABLATION_CHOICE`)."""
    return ABLATION_CHOICE[next(iter(ablation_ranking()))]


def add_common_arguments(*, parser: argparse.ArgumentParser) -> None:
    """Add `--country`, `--smoke`, `--smoke-dir`, and `--sealed`.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument("--country", choices=sorted(SETTINGS_BY_NAME), default="france")
    parser.add_argument("--smoke", action="store_true", help="write only to the smoke folder")
    parser.add_argument(
        "--smoke-dir", type=Path, default=SMOKE_DIR, help="the smoke folder, under .claude/scratch/"
    )
    parser.add_argument(
        "--sealed", action="store_true", help="allow the sealed months (needs approval)"
    )


def main() -> None:
    """Print the marker body (the hash of every script) and the fingerprint a verdict names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["hashes", "fingerprint"])
    args = parser.parse_args()
    hashes = script_hashes()
    if args.command == "fingerprint":
        print(fingerprint(hashes=hashes))
        return
    print(json.dumps({"scripts": hashes}, indent=2))


if __name__ == "__main__":
    main()
