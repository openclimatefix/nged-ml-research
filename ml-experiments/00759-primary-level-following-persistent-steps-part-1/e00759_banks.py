# ruff: noqa: E501
"""Experiment 759: read both banks and print the copied shares and the lag-pattern overlap (CPU).

Two prediction-only banks hold the shifts that the saved models of P0, P1, and P1P were asked to
forecast through, at the four reused refits and seeds 0 to 2:

- the **temporary bank** (experiment 677's held-out bank of lag-only shifts, written by
  `e00677_cand.py bank`): moves that end, which the forecast should not copy (ideal share 0). Its
  files hold the day lag's shift and the median from the observed and the shifted lags;
- the **persistent-step bank** (`e00759_bankp.py`): a step that starts on day 7 of the refit month at
  13:30 UTC and never ends, which the forecast should copy (ideal share 1). Its files also hold
  whether the day lag and the week lag are at or after the onset.

The copied share is the least-squares slope of the median's change on the shift, over the rows whose
day lag lies inside the shift (`e00759_level.copied_share`), pooled over refits, passes, and seeds,
with the standard deviation over seeds. On the persistent bank it is read separately for rows with
only the day lag shifted and rows with both lags shifted. The script also prints the lag-pattern
overlap. The temporary shifts' lag patterns come from the record that P1's stage-3 fit at 2025-11
writes to its history file (`e00759_train.pattern_record`), from experiment 591's synthetic events.
"""

import argparse
import json
import sys
import traceback

import e00759_common as paths
import e00759_level as level
import numpy as np
import polars as pl


def read_temporary(*, arm: str) -> pl.DataFrame:
    """Return the temporary bank's rows with a nonzero shift, with refit and seed columns."""
    frames = []
    for refit in paths.BANK_REFITS:
        for seed in paths.BANK_SEEDS:
            folder = paths.temporary_bank_dir(arm=arm, refit=refit)
            found = sorted(folder.glob(f"{refit}_d*_s{seed}.parquet"))
            assert found, f"no temporary bank file for {arm} {refit} seed {seed} in {folder}"
            frames.extend(
                pl.read_parquet(path, columns=["median_base", "median_bank", "lag_shift"])
                .filter(pl.col("lag_shift") != 0)
                .rename({"lag_shift": "shift"})
                .with_columns(seed=pl.lit(seed), refit=pl.lit(refit))
                for path in sorted(folder.glob(f"{refit}_d*_s{seed}.parquet"))
            )
    return pl.concat(frames) if frames else pl.DataFrame()


def read_persistent(*, arm: str) -> pl.DataFrame:
    """Return the persistent bank's rows, with refit, pass, and seed columns."""
    frames = []
    for refit in paths.BANK_REFITS:
        for seed in paths.BANK_SEEDS:
            for r in range(paths.BANK_PASSES):
                path = paths.persistent_bank_path(arm=arm, refit=refit, pass_index=r, seed=seed)
                assert path.exists(), f"missing persistent bank file {path}"
                if path.exists():
                    frames.append(
                        pl.read_parquet(path).with_columns(
                            refit=pl.lit(refit), seed=pl.lit(seed), pass_index=pl.lit(r)
                        )
                    )
    return pl.concat(frames) if frames else pl.DataFrame()


def shares_by_seed(*, frame: pl.DataFrame, change: str, mask: np.ndarray) -> list[float]:
    """Return the copied share of the rows in `mask` for each seed."""
    out = []
    for seed in sorted(frame["seed"].unique().to_list()):
        use = (frame["seed"].to_numpy() == seed) & mask
        out.append(
            level.copied_share(
                change=frame[change].to_numpy()[use] if change in frame.columns else np.array([]),
                shift=frame["shift"].to_numpy()[use],
            )
        )
    return out


def summarise(*, shares: list[float]) -> str:
    """Return `mean (sd over seeds, n seeds)` of a list of per-seed shares."""
    finite = [s for s in shares if np.isfinite(s)]
    if not finite:
        return "no rows"
    sd = float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan")
    return f"{float(np.mean(finite)):.3f} (sd {sd:.3f}, {len(finite)} seeds)"


def main() -> None:
    """Print the copied shares and the lag-pattern overlap of the two banks."""
    argparse.ArgumentParser(
        description="copied shares and lag-pattern overlap of the two banks (reads the data folder)"
    ).parse_args()
    print(
        "note: both banks pool all 16 Primaries, including the report-only D15 and D18, "
        "which the counted contrasts leave out",
        flush=True,
    )
    record: dict[str, object] = {}
    patterns: dict[str, dict[str, dict[str, float]]] = {}
    for arm in paths.BANK_ARMS:
        temporary = read_temporary(arm=arm)
        if temporary.height:
            temporary = temporary.with_columns(change=pl.col("median_bank") - pl.col("median_base"))
            shares = shares_by_seed(
                frame=temporary, change="change", mask=np.ones(temporary.height, dtype=bool)
            )
            print(
                f"{arm} temporary bank (ideal 0), rows with a shifted day lag: {summarise(shares=shares)}",
                flush=True,
            )
            record[f"{arm} temporary"] = shares
        persistent = read_persistent(arm=arm)
        if persistent.height:
            persistent = persistent.with_columns(
                change=pl.col("median_step") - pl.col("median_base")
            )
            day = persistent["day_shifted"].to_numpy()
            week = persistent["week_shifted"].to_numpy()
            for name, mask in (("day only", day & ~week), ("both", day & week)):
                shares = shares_by_seed(frame=persistent, change="change", mask=mask)
                print(
                    f"{arm} persistent bank (ideal 1), rows with {name} shifted: {summarise(shares=shares)}",
                    flush=True,
                )
                record[f"{arm} persistent {name}"] = shares
            patterns.setdefault(arm, {})["persistent"] = level.lag_patterns(
                day_shifted=day, week_shifted=week
            )
    pattern_record = paths.read_pattern_record()
    if pattern_record is None or pattern_record["lag_patterns_temporary"] is None:
        print(
            "no lag-pattern record in P1's stage-3 history at 2025-11; overlap not computed",
            flush=True,
        )
    else:
        temporary_patterns = pattern_record["lag_patterns_temporary"]
        record["training pattern overlap"] = pattern_record["pattern_overlap"]
        print(
            f"training lag patterns: persistent {pattern_record['lag_patterns_persistent']}, "
            f"temporary {temporary_patterns}; overlap {pattern_record['pattern_overlap']:.3f}",
            flush=True,
        )
        for arm, both in patterns.items():
            overlap = level.pattern_overlap(
                persistent=both["persistent"], temporary=temporary_patterns
            )
            print(
                f"{arm} persistent-bank lag patterns {both['persistent']}; overlap with the "
                f"temporary shifts' patterns {overlap:.3f}",
                flush=True,
            )
            record[f"{arm} overlap"] = overlap
    record["pools_all_16_primaries"] = True
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / "banks.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="banks", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
