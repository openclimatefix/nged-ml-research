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
PATTERNS = ("stageA/*.pt", "step2/*.pt", "models/*/*.pt", "seed_preds13/*/*.parquet")


def _roots() -> tuple[Path, Path]:
    a, b = os.environ.get("E771_CHAIN_A"), os.environ.get("E771_CHAIN_B")
    if not a or not b:
        pytest.skip("E771_CHAIN_A and E771_CHAIN_B are not set")
    return Path(a), Path(b)


def test_chain_equals_three_processes() -> None:
    import polars as pl
    import torch

    root_a, root_b = _roots()
    arm = next(p for p in root_a.glob("arm_*"))
    compared = 0
    for pattern in PATTERNS:
        files = sorted((arm / "work").glob(f"*/{pattern}"))
        assert files, f"no files for {pattern} under {arm}"
        for file_a in files:
            file_b = root_b / file_a.relative_to(root_a)
            assert file_b.exists(), f"{file_b} is missing"
            if file_a.suffix == ".pt":
                state_a = torch.load(file_a, map_location="cpu")
                state_b = torch.load(file_b, map_location="cpu")
                assert state_a.keys() == state_b.keys()
                worst = max(
                    float((state_a[n].double() - state_b[n].double()).abs().max()) for n in state_a
                )
            else:
                frame_a, frame_b = pl.read_parquet(file_a), pl.read_parquet(file_b)
                assert frame_a.shape == frame_b.shape
                numeric = [c for c, t in frame_a.schema.items() if t.is_float()]
                worst = max(
                    float((frame_a[c].cast(pl.Float64) - frame_b[c].cast(pl.Float64)).abs().max())  # ty: ignore[invalid-argument-type]
                    for c in numeric
                )
            assert worst <= TOLERANCE, f"{file_a.name}: largest difference {worst}"
            compared += 1
    assert compared >= len(PATTERNS)
