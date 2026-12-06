"""Guard test: `chain` writes the same stage A, step 2, fine-tuned, and read-out files as `step2`,
`fit`, and `readout` run as three processes.

The test compares two smoke roots and skips unless both are named. On the workstation, with
`source .claude/scratch/e771_env.sh`, run the arm O2 on fold 2025-03, seed 0, once per root
(`E771_ROOT` set to the root, `--smoke`):

    gpu.sh code_review gpu a e00771_fit.py step2 --arm O2 --smoke   # root A, then `fit`, `readout`
    gpu.sh code_review gpu b e00771_fit.py chain --arm O2 --smoke   # root B, then `readout`

Then `E771_CHAIN_A=<root A> E771_CHAIN_B=<root B> pytest tests/test_e00771_chain.py`. The files
must be equal within `TOLERANCE`; a smoke fit is one epoch, so the weights are cheap to compare.
"""

import os
from pathlib import Path

import pytest

TOLERANCE = 1e-6
PATTERNS = (
    "stageA/*.pt",
    "step2/*/*.pt",
    "models/*/*.pt",
    "stats/*/*.npz",
    "seed_preds13/*/*.parquet",
)


def _roots() -> tuple[Path, Path]:
    a, b = os.environ.get("E771_CHAIN_A"), os.environ.get("E771_CHAIN_B")
    if not a or not b:
        pytest.skip("E771_CHAIN_A and E771_CHAIN_B are not set")
    return Path(a), Path(b)


def _largest_difference(*, file_a: Path, file_b: Path) -> float:
    """Return the largest absolute difference between two stored files (NaNs must coincide)."""
    import numpy as np
    import polars as pl
    import torch

    if file_a.suffix == ".pt":
        state_a = torch.load(file_a, map_location="cpu")
        state_b = torch.load(file_b, map_location="cpu")
        assert state_a.keys() == state_b.keys()
        arrays = [(state_a[n].double().numpy(), state_b[n].double().numpy()) for n in state_a]
    elif file_a.suffix == ".npz":
        data_a, data_b = np.load(file_a), np.load(file_b)
        assert sorted(data_a.files) == sorted(data_b.files)
        arrays = [
            (data_a[n].astype(np.float64), data_b[n].astype(np.float64)) for n in data_a.files
        ]
    else:
        frame_a, frame_b = pl.read_parquet(file_a), pl.read_parquet(file_b)
        assert frame_a.schema == frame_b.schema
        assert frame_a.shape == frame_b.shape
        arrays = []
        for column, dtype in frame_a.schema.items():
            if dtype.is_float():
                arrays.append((frame_a[column].to_numpy(), frame_b[column].to_numpy()))
            else:
                assert frame_a[column].equals(frame_b[column]), f"{file_a.name}: {column} differs"
    worst = 0.0
    for a, b in arrays:
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{file_a.name}: NaN positions differ"
        if a.size and not np.isnan(a).all():
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return worst


def test_chain_equals_three_processes() -> None:
    root_a, root_b = _roots()
    pytest.importorskip("torch")
    arm = next(p for p in root_a.glob("arm_*"))
    compared = 0
    for pattern in PATTERNS:
        files = sorted((arm / "work").glob(f"*/{pattern}"))
        assert files, f"no files for {pattern} under {arm}"
        for file_a in files:
            file_b = root_b / file_a.relative_to(root_a)
            assert file_b.exists(), f"{file_b} is missing"
            worst = _largest_difference(file_a=file_a, file_b=file_b)
            assert worst <= TOLERANCE, f"{file_a.name}: largest difference {worst}"
            compared += 1
    assert compared >= len(PATTERNS)
