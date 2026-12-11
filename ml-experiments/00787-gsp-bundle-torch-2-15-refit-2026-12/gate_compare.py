"""Experiment 787 gate P0: compare the rerun bundle's golden fixtures with experiment 740's.

Usage: python gate_compare.py OLD_BUNDLE NEW_BUNDLE
Prints, per fixture file and column, the largest absolute difference and whether frames are equal.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

old, new = Path(sys.argv[1]), Path(sys.argv[2])
worst: dict[str, float] = {}
for f in sorted(old.rglob("*.parquet")):
    g = new / f.relative_to(old)
    a, b = pl.read_parquet(f), pl.read_parquet(g)
    assert a.columns == b.columns, (f, a.columns, b.columns)
    assert a.height == b.height, (f, a.shape, b.shape)
    kind = "inputs" if "input_matrix" in f.name else f.stem
    for c in a.columns:
        if a[c].dtype.is_float():
            x, y = a[c].to_numpy(), b[c].to_numpy()
            d = (
                float("inf")
                if (np.isnan(x) != np.isnan(y)).any()
                else float(np.nanmax(np.abs(x - y), initial=0.0))
            )
        else:
            d = 0.0 if a[c].equals(b[c]) else float("inf")
        worst[f"{kind}:{c}"] = max(worst.get(f"{kind}:{c}", 0.0), d)
for k, v in sorted(worst.items(), key=lambda kv: -kv[1])[:12]:
    print(f"{v:.3e}  {k}")
print("max over all:", max(worst.values()))
for f in sorted(old.rglob("*.npz")) + sorted(old.rglob("*.json")):
    g = new / f.relative_to(old)
    if f.suffix == ".npz":
        a, b = np.load(f), np.load(g)
        print(
            f.name,
            max(
                float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max())
                for k in a.files
            ),
        )
    else:
        print(f.name, "identical" if f.read_bytes() == g.read_bytes() else "DIFFERS")
