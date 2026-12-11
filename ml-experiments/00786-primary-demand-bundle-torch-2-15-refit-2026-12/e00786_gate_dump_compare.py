"""Experiment 786: compare the gate's capture dump and the new weights with experiment 774's (CPU).

Gate P0's export stops at its stored-forecast assertion, so the gate compares the capture dumps
(`dump.npz`, 54 arrays: input matrices, lag statistics, standardisers, keys, and network outputs) of
experiment 774 and of the gate run. The script also prints the largest element-wise difference
between each seed's weights in the bundles of experiments 786 and 774.

Usage: python e00786_gate_dump_compare.py     (needs DATA_PATH_INTERNAL)
"""

from pathlib import Path
from typing import Final

import numpy as np
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OWN: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00786-*"))
E774: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00774-*"))
E741: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00741-*"))
OUTPUT_PREFIXES: Final = ("q_", "raw_out")
BUNDLE_WEIGHTS: Final = "components/primary_substation_nn_v1/weights"


def dump_differences(*, other: Path) -> tuple[int, float, float]:
    """Return the array count, the largest input difference, and the largest output difference."""
    old = np.load(E774 / "scratch" / "drop_2026-12" / "dump.npz")
    new = np.load(other)
    assert sorted(old.files) == sorted(new.files)
    inputs, outputs = 0.0, 0.0
    for name in old.files:
        if old[name].shape != new[name].shape:
            msg = f"{name}: shape differs"
            raise AssertionError(msg)
        if old[name].size == 0:
            continue
        difference = float(
            np.abs(old[name].astype(np.float64) - new[name].astype(np.float64)).max()
        )
        if name.startswith(OUTPUT_PREFIXES):
            outputs = max(outputs, difference)
        else:
            inputs = max(inputs, difference)
    return len(old.files), inputs, outputs


def weight_difference(*, bundle: Path, seed: int) -> float:
    """Return the largest element-wise weight difference from experiment 774's bundle."""
    old = np.load(
        E741 / "bundles_column_renames" / "drop" / "2026-12" / BUNDLE_WEIGHTS / f"seed{seed}.npz"
    )
    new = np.load(bundle / BUNDLE_WEIGHTS / f"seed{seed}.npz")
    return max(float(np.abs(old[key] - new[key]).max()) for key in old.files)


def main() -> None:
    """Print the comparisons."""
    for label, dump in (
        ("holidays 0.107 (the bundle)", OWN / "gate" / "scratch" / "dump.npz"),
        ("holidays 0.110", OWN / "h0110" / "gate" / "scratch" / "dump.npz"),
    ):
        count, inputs, outputs = dump_differences(other=dump)
        print(
            f"gate dump, {label}: {count} arrays, largest input difference {inputs:.1e}, "
            f"largest output difference {outputs:.2e}"
        )
    for label, bundle in (
        ("holidays 0.107 (the bundle)", OWN / "bundle" / "2026-12"),
        ("holidays 0.110", OWN / "h0110" / "bundle" / "2026-12"),
    ):
        worst = [weight_difference(bundle=bundle, seed=seed) for seed in range(3)]
        print(
            f"weights, {label}, seeds 0 to 2: largest element difference "
            + ", ".join(f"{w:.1e}" for w in worst)
        )


if __name__ == "__main__":
    main()
