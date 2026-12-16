"""Synthetic CPU check of experiment 818's rules, with no data read.

It checks the rule that picks k (every branch), the arm A design (fill and indicator), the
cut-off scenario's mask at a mid-day lead, and the per-row widening constant.

```bash
PYTHONPATH=<the 00666, 00742, 00745, 00785, 00811, 00814, and 00818 folders> OMP_NUM_THREADS=1
    .venv/bin/python ml-experiments/00818-*/e00818_selfcheck.py
```
"""

import os
from datetime import UTC, datetime

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00814_masking as masking  # ty: ignore[import-not-found]
import e00818_choose_k as choose
import e00818_common as paths
import e00818_export_bundle as export
import numpy as np
import polars as pl


def shares(*, inside: float, below: float = 0.001, above: float = 0.005) -> dict[str, float]:
    """Return one scenario's shares."""
    return {"count": 100, "inside": inside, "below_q01": below, "above_q99": above}


def row(*, s1: float, bands: float, cutoffs: float, above: float = 0.005) -> dict:
    """Return one k's table row."""
    out = {
        "S1": shares(inside=s1, above=above),
        "S1_bands": [shares(inside=bands) for _ in range(4)],
    }
    for name in choose.SCENARIOS[1:]:
        out[name] = shares(inside=cutoffs)
    return out


def check_pick_k() -> None:
    """Check every branch of the rule."""
    table = {
        0.9: row(s1=0.86, bands=0.9, cutoffs=0.9),
        1.0: row(s1=0.89, bands=0.9, cutoffs=0.9),
        1.1: row(s1=0.905, bands=0.9, cutoffs=0.9),
        1.2: row(s1=0.93, bands=0.9, cutoffs=0.9),
    }
    assert choose.pick_k(table=table, shift=0.0)["k"] == 1.1
    # a shift of 1 point moves the target to 89%
    assert choose.pick_k(table=table, shift=0.01)["k"] == 1.0
    table[1.1] = row(s1=0.905, bands=0.87, cutoffs=0.9)  # a lead band under the floor
    assert choose.pick_k(table=table, shift=0.0)["k"] == 1.0
    table[1.0] = row(s1=0.89, bands=0.9, cutoffs=0.85)  # a cut-off scenario under the floor
    assert choose.pick_k(table=table, shift=0.0)["k"] is None
    table[1.0] = row(s1=0.89, bands=0.9, cutoffs=0.9, above=0.02)  # q99 tail over 1.0%
    assert choose.pick_k(table=table, shift=0.0)["k"] is None


def check_pick_k_amended() -> None:
    """Check the amended rule: smallest qualifying k, no k, and the grid-edge flag."""
    table = {
        0.9: row(s1=0.86, bands=0.9, cutoffs=0.9, above=0.005),
        1.0: row(s1=0.89, bands=0.9, cutoffs=0.9, above=0.02),
        1.1: row(s1=0.93, bands=0.9, cutoffs=0.9, above=0.009),
        1.2: row(s1=0.94, bands=0.9, cutoffs=0.9, above=0.005),
    }
    decision = choose.pick_k_amended(table=table, shift=0.0)
    assert decision["k"] == 1.1  # 0.9 is under the floor, 1.0 over the tail limit
    assert not decision["at_grid_edge"]
    table[1.1] = row(s1=0.93, bands=0.9, cutoffs=0.9, above=0.02)
    assert choose.pick_k_amended(table=table, shift=0.0)["k"] == 1.2
    table[1.2] = row(s1=0.94, bands=0.85, cutoffs=0.9, above=0.005)  # a lead band under the floor
    assert choose.pick_k_amended(table=table, shift=0.0)["k"] is None
    edge = {max(paths.K_GRID): row(s1=0.94, bands=0.9, cutoffs=0.9, above=0.005)}
    assert choose.pick_k_amended(table=edge, shift=0.0)["at_grid_edge"]


def check_fill_design() -> None:
    """Check that arm A's masked rows carry the fill and the indicator, and nothing else changes."""
    frame = pl.DataFrame(
        {
            "site": ["a", "b", "a"],
            "valid_time": [datetime(2026, 1, 1, tzinfo=UTC)] * 3,
            "lead_hours": [3.0, 20.0, 60.0],
            **{name: [1.0, 2.0, 3.0] for name in masking.old.WEATHER},
        }
    )
    fill = np.arange(masking.COLUMNS, dtype=np.float64) + 100.0
    masked = np.array([False, True, True])
    x = masking.design(frame=frame, sites=["a", "b"], arm="A", masked=masked, fill=fill, clim=None)
    assert x.shape == (3, masking.COLUMNS + 3 + 2 + 1)
    assert np.array_equal(x[0, : masking.COLUMNS], np.full(masking.COLUMNS, 1.0))
    assert np.array_equal(x[1, : masking.COLUMNS], fill)
    assert np.array_equal(x[2, : masking.COLUMNS], fill)
    assert list(x[:, -1]) == [0.0, 1.0, 1.0]
    plain = masking.old.design(frame=frame, sites=["a", "b"])
    assert np.array_equal(x[:, masking.COLUMNS : -1], plain[:, masking.COLUMNS :])


def check_cutoff_and_k() -> None:
    """Check the cut-off mask at a mid-day lead and the per-row widening constant."""
    frame = pl.DataFrame({"lead_hours": [62.5, 63.0, 64.0]})  # run leads 71.5, 72.0, 73.0
    mask = export.scenario_mask(frame=frame, scenario="cutoff_72h")
    assert list(mask) == [False, False, True]
    ks = export.row_k(masked=mask, k_masked=0.9)
    assert list(ks) == [paths.K_FULL_WEATHER, paths.K_FULL_WEATHER, 0.9]


def main() -> None:
    """Run every check."""
    check_pick_k()
    check_pick_k_amended()
    check_fill_design()
    check_cutoff_and_k()
    print("self-check passed")


if __name__ == "__main__":
    main()
