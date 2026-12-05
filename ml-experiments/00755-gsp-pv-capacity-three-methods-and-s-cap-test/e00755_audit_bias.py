"""Daytime bias of the median per arm at series 28 and its link to the CRPS gain per origin.

Reads `00755-*/audit/rows.parquet` and `00755-*/audit/avgq.npz` under
`$DATA_PATH_INTERNAL/ml-experiments/`, which `e00755_audit_audit.py` writes. Prints the results to
standard output and writes nothing.
"""

import numpy as np
import polars as pl
from e00755_audit_audit import CAP, QUANTILES_PATH, ROWS_PATH

MEDIAN_COLUMN = 6


def main() -> None:
    """Print each arm's mean median error by day part, and the per-origin gain correlation."""
    df = pl.read_parquet(ROWS_PATH)
    qs = np.load(QUANTILES_PATH)
    for series, cap in CAP.items():
        m = (df["time_series_id"] == series).to_numpy()
        s = df.filter(pl.Series(m))
        y = s["y"].to_numpy()
        hr = (s["valid_time"].dt.hour() + s["valid_time"].dt.minute() / 60).to_numpy()
        sol = (hr >= 9) & (hr <= 15.5)
        for arm in ("C", "SP", "SL", "SQ"):
            e = (qs[arm][m][:, MEDIAN_COLUMN] - y) * cap
            print(
                series,
                arm,
                f"ME median MW solar {e[sol].mean():+.2f} night {e[~sol].mean():+.2f}",
            )
        if series != 28:
            continue
        for arm in ("SP", "SL", "SQ"):
            d = s[f"{arm}_avg"] - s["C_avg"]
            dq = (qs[arm][m][:, MEDIAN_COLUMN] - qs["C"][m][:, MEDIAN_COLUMN]) * cap
            o = (
                pl.DataFrame({"o": s["origin"], "d": d, "dq": dq, "sol": sol})
                .filter(pl.col("sol"))
                .group_by("o")
                .agg(pl.col("d").mean(), pl.col("dq").mean())
            )
            print(
                arm,
                "per-origin corr(gain, median shift) solar hours",
                round(np.corrcoef(o["d"], o["dq"])[0, 1], 3),
                "mean median shift solar MW",
                round(float(np.mean(o["dq"].to_numpy())), 2),
            )


if __name__ == "__main__":
    main()
