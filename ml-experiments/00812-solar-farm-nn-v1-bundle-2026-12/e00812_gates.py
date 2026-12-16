"""Assemble `gates.json` from the gate records that the earlier phases wrote.

The December check refuses to score unless every gate is true. This script reads the records of the
refit gate, the read-out gates, the calibrator gate, and the overlap gate, which each hold a
`passed` flag, and the `phase_ok/` marker files that `e00812_phases.sh` writes after the
climatology, reference-check, and release-fit phases succeed. A missing record counts as false.
"""

import json
from pathlib import Path
from typing import Final

import e00812_common as common

GATES_PATH: Final[Path] = common.DATA_DIR / "gates.json"
PHASE_OK_DIR: Final[Path] = common.DATA_DIR / "phase_ok"


def record_passed(*, path: Path) -> bool:
    """Return True if the JSON record at `path` exists and its `passed` flag is true.

    Args:
        path: A gate record.

    Returns:
        Whether the record exists and passed.
    """
    return path.exists() and bool(json.loads(path.read_text()).get("passed", False))


def phase_ok(*, name: str) -> bool:
    """Return True if the phase `name` wrote its success marker."""
    return (PHASE_OK_DIR / name).exists()


def gates() -> dict[str, bool]:
    """Return every gate that the December check requires, as true or false.

    Returns:
        The gate name to its state.
    """
    return {
        "refit_gate": record_passed(path=common.A2_DIR / "gates" / "refit_gate_2026-11-01.json"),
        "readout_gate": record_passed(path=common.A2_DIR / "gates" / "read_out_gates.json"),
        "calibrator_gate": record_passed(
            path=common.CALIBRATOR_DIR / "gate" / "calibrator_gate.json"
        ),
        "overlap_gate": record_passed(path=common.DECEMBER_DIR / "overlap_gate.json"),
        "climatology_gate": phase_ok(name="climatology"),
        "fixture_gate": phase_ok(name="reference_check"),
        "leakage_gate": phase_ok(name="a2_release")
        and (common.CALIBRATOR_DIR / "release_summary.json").exists(),
    }


def main() -> None:
    """Write `gates.json` and print it."""
    state = gates()
    common.safe_output(path=GATES_PATH).write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
