"""Experiment 804: score the sweep against the stored K1-Ns chains of experiment 802.

The reference is K1-Ns (K1 plus NESO's embedded solar forecast). It is read from experiment 802's
data folder, or, after experiment 802's stage B stopped early and `scores/reference_source.json`
names `804`, from this experiment's own stage `R`. The stored K1 of experiment 799 is a second,
descriptive reference with no verdict. A reference chain is refused if it is unfinished, from a
smoke run, capped, or not of the arm `k1-ns`; the screen and the confirmation record the sha256 of
the chains they read. A chain of this experiment is refused if it finished under other code.

Commands:

- `screen`: score stage S1 (and S2 if its chains exist) on the 4 screen months, apply the advance
  rule, and write `scores/screen.json`, `scores/combined_arm.json`, and `scores/arm_table.json`;
- `confirm`: recompute the choice from the screen scores, then score each confirmed arm against
  K1-Ns on the 37 other months and write `scores/confirm.json`;
- `provenance`: compare the code fingerprints in the reference chains with experiment 802's
  folder at its defining commit;
- `repro`: compare the refitted K1-Ns chain (stage `repro`) with the stored one;
- `checks`: the median minus the mean of the 11 stored quantiles, per series, for every arm.

The metric is the mean absolute error (MAE) in MW of the median forecast against INDO, over the
hours experiment 793 scores, and every arm mean is the mean over those hours and the 3 seeds.

Usage:

```bash
python e00804_report.py screen [--smoke --smoke-dir DIR]
python e00804_report.py confirm
python e00804_report.py provenance | repro | checks
```
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Any, Final

import polars as pl
from e00799_score import (
    N_RESAMPLES,
    QUANTILE_COLUMNS,
    quantile_losses,
    scored_national_rows,
    t_interval,
)
from e00799_settings import NATIONAL_SERIES_ID
from e00804_gate import (
    EXIT_PHASE_REFUSED,
    SMOKE_DIR,
    GateError,
    chain_dir,
    code_fingerprint,
    failure_path,
    output_root,
    reference_root,
    reference_source,
    require_markers,
    rows_root,
    stored_reference_root,
)
from e00804_paths import REPO_ROOT
from e00804_settings import (
    ADVANCE_MARGIN_MW,
    ADVANCE_MIN_MONTHS,
    COMBINED_ARM,
    CONFIRM_LEVEL,
    CONFIRM_MONTHS,
    K1_ARM,
    ONE_CHANGE_ARMS,
    REFERENCE_ARM,
    REFERENCE_CODE_FOLDER,
    REFERENCE_COMMIT,
    REFERENCE_SWEEP_ARM,
    REPRO_EPOCH_TOLERANCE,
    REPRO_MAE_TOLERANCE_MW,
    REPRO_MONTH,
    REPRO_SEED,
    SCREEN_MONTHS,
    SEEDS,
    SLOW_CHAIN_FACTOR,
    SLOW_CHAIN_THRESHOLD_SHARE,
    SweepArm,
    arm_by_name,
    arm_fingerprint,
    choose,
)
from studies.bootstrap import bootstrap_difference_at_level
from studies.sources import ML_EXPERIMENTS_DATA_DIR

MEDIAN_COLUMN: Final[str] = "q50"
INPUT_SLUG: Final[str] = "00793-national-demand-gb-part-1-data-benchmarks-and-gam"
LOSS_COLUMNS: Final[tuple[str, ...]] = (
    "ae",
    "qs_11q",
    "pinball_q01",
    "pinball_q05",
    "pinball_q95",
    "pinball_q99",
    "cover_q01",
    "cover_q05",
    "cover_q95",
    "cover_q99",
)


def scored_hours(*, months: list[str]) -> pl.DataFrame:
    """Return the scored national hours (`time`, `month`, `actual_mw`) of the 09:00 UTC origin."""
    rows = scored_national_rows(
        source=ML_EXPERIMENTS_DATA_DIR / INPUT_SLUG, origin="09utc", months=months
    )
    return rows.select("time", "month", "actual_mw")


def sha256_of(*, path: Path) -> str:
    """Return the sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_own_chain_current(*, folder: Path, arm_sha: str | None = None) -> None:
    """Refuse a chain of this experiment that finished under other code or another arm definition.

    Args:
        folder: The chain's folder.
        arm_sha: The hash of the arm the chain must have run (`arm_fingerprint`), or None.

    Raises:
        RuntimeError: If the chain is unfinished, records another code fingerprint, or (given
            `arm_sha`) another arm hash.
    """
    done = folder / "done.json"
    record = json.loads(done.read_text()) if done.exists() else {}
    if record.get("fingerprint") != code_fingerprint() or (
        arm_sha is not None and record.get("arm_sha") != arm_sha
    ):
        msg = f"chain {folder} is unfinished or finished under other code or another arm"
        raise RuntimeError(msg)


def chain_losses(
    *,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    hours: pl.DataFrame,
    own: bool,
    arm_sha: str | None = None,
) -> pl.DataFrame:
    """Return one chain's national losses at each scored hour of its month.

    Args:
        root: The output folder holding `chains/`.
        arm: The arm's folder name.
        month: The test month.
        seed: The seed.
        hours: The output of `scored_hours`.
        own: Whether the chain is this experiment's (its code fingerprint must be current).
        arm_sha: For an own chain, the hash of the arm it must have run, or None.

    Returns:
        Columns `time`, `month`, `seed`, and `LOSS_COLUMNS` (and `actual_mw`).

    Raises:
        FileNotFoundError: If the chain has not finished.
        RuntimeError: If the chain lacks a scored hour.
    """
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    if not (folder / "done.json").exists():
        msg = f"chain {folder} has not finished"
        raise FileNotFoundError(msg)
    if own:
        require_own_chain_current(folder=folder, arm_sha=arm_sha)
    forecast = (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter((pl.col("row_kind") == "test") & (pl.col("series_id") == NATIONAL_SERIES_ID))
        .select("time", *QUANTILE_COLUMNS)
        .collect()
    )
    joined = hours.filter(pl.col("month") == month).join(forecast, on="time", how="left")
    if joined[MEDIAN_COLUMN].null_count():
        msg = f"chain {arm} {month} s{seed} lacks scored hours"
        raise RuntimeError(msg)
    return quantile_losses(frame=joined).select(
        "time", "month", "actual_mw", *LOSS_COLUMNS, seed=pl.lit(seed)
    )


def arm_losses(
    *,
    root: Path,
    arm: str,
    months: tuple[str, ...],
    hours: pl.DataFrame,
    own: bool,
    arm_sha: str | None = None,
) -> pl.DataFrame:
    """Return every chain's losses of an arm over the months and the three seeds."""
    return pl.concat(
        [
            chain_losses(
                root=root, arm=arm, month=month, seed=seed, hours=hours, own=own, arm_sha=arm_sha
            )
            for month in months
            for seed in SEEDS
        ]
    )


def mean_of(*, losses: pl.DataFrame, column: str = "ae") -> float:
    """Return the mean of a loss column over every hour, month, and seed (one weighting)."""
    return float(losses[column].mean())  # ty: ignore[invalid-argument-type]


def month_means(*, losses: pl.DataFrame) -> dict[str, float]:
    """Return the MAE per month, averaged over the hours and the seeds."""
    table = losses.group_by("month").agg(mae=pl.col("ae").mean()).sort("month")
    return dict(table.iter_rows())


def seed_means(*, losses: pl.DataFrame) -> dict[int, float]:
    """Return the MAE per seed over the hours of every month."""
    table = losses.group_by("seed").agg(mae=pl.col("ae").mean()).sort("seed")
    return {int(seed): float(mae) for seed, mae in table.iter_rows()}


def check_reference_chains(
    *, ref_root: Path, months: tuple[str, ...], own: bool = False
) -> dict[str, str]:
    """Check every reference chain of the months, and return the sha256 of each one's files.

    A chain is refused if it is missing, unfinished, has a `failure.json` beside it, is from a
    smoke run, is capped in epochs or rows, or is not of the arm `k1-ns`. When the reference is
    this experiment's own stage `R`, the chain must also carry the current code fingerprint.

    Args:
        ref_root: The folder whose `chains/k1-ns` holds the reference.
        months: The months whose chains (all seeds) are read.
        own: Whether the reference is this experiment's own stage `R` (then the code fingerprint
            and the arm hash must be current).

    Returns:
        `<month>/s<seed>/<file>` mapped to the sha256 of `summary.json` and `predictions.parquet`.

    Raises:
        RuntimeError: If any chain is refused; the message lists every refused chain.
    """
    hashes: dict[str, str] = {}
    problems: list[str] = []
    for month in months:
        for seed in SEEDS:
            folder = chain_dir(root=ref_root, arm=REFERENCE_ARM, month=month, seed=seed)
            if not (folder / "done.json").exists():
                problems.append(f"{month} s{seed}: not finished")
                continue
            if failure_path(root=ref_root, arm=REFERENCE_ARM, month=month, seed=seed).exists():
                problems.append(f"{month} s{seed}: a failure record sits beside the chain")
            if own:
                try:
                    require_own_chain_current(
                        folder=folder, arm_sha=arm_fingerprint(arm=REFERENCE_SWEEP_ARM)
                    )
                except RuntimeError as error:
                    problems.append(f"{month} s{seed}: {error}")
            summary = json.loads((folder / "summary.json").read_text())
            if summary["smoke"] or summary["max_epochs"] is not None or summary["limit_days"]:
                problems.append(f"{month} s{seed}: a smoke or capped run")
            if summary["arm"] != REFERENCE_ARM or summary["seed"] != seed:
                problems.append(f"{month} s{seed}: holds {summary['arm']} seed {summary['seed']}")
            for name in ("summary.json", "predictions.parquet", "done.json"):
                hashes[f"{month}/s{seed}/{name}"] = sha256_of(path=folder / name)
    if problems:
        msg = f"reference chains refused: {problems}"
        raise RuntimeError(msg)
    return hashes


def record_reference_hashes(*, root: Path, name: str, hashes: dict[str, str], source: str) -> None:
    """Write the reference hashes of a scoring step, after comparing them with earlier records.

    Only records of the same reference source (`802` or `804`) are compared, so a recorded switch
    to stage `R` does not clash with the hashes of experiment 802's chains.

    Args:
        root: The 804 output folder.
        name: `screen` or `confirm`.
        hashes: The hashes of the chains the step read.
        source: The reference source, from `reference_source`.

    Raises:
        RuntimeError: If a chain that an earlier record also holds has changed.
    """
    scores = root / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    for earlier in scores.glob(f"reference_hashes_*_{source}.json"):
        before = json.loads(earlier.read_text())
        changed = sorted(key for key in before.keys() & hashes.keys() if before[key] != hashes[key])
        if changed:
            msg = f"reference chains changed since {earlier.name}: {changed}"
            raise RuntimeError(msg)
    (scores / f"reference_hashes_{name}_{source}.json").write_text(json.dumps(hashes, indent=1))


def commit_fingerprint() -> str:
    """Return the code fingerprint of experiment 802's folder at `REFERENCE_COMMIT`.

    The fingerprint is experiment 802's own: the sha256 of the sorted JSON of every top-level
    Python file's name and sha256.
    """
    listing = subprocess.run(
        ["git", "ls-tree", "--name-only", REFERENCE_COMMIT, f"{REFERENCE_CODE_FOLDER}/"],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    ).stdout.split()
    if not listing:
        msg = f"git lists no files of {REFERENCE_CODE_FOLDER} at {REFERENCE_COMMIT}"
        raise RuntimeError(msg)
    hashes = {}
    for path in sorted(listing):
        if path.endswith(".py"):
            blob = subprocess.run(
                ["git", "show", f"{REFERENCE_COMMIT}:{path}"],
                capture_output=True,
                check=True,
                cwd=REPO_ROOT,
            ).stdout
            hashes[Path(path).name] = hashlib.sha256(blob).hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def reference_fingerprints(*, ref_root: Path) -> dict[str, int]:
    """Return how many finished reference chains carry each code fingerprint."""
    counts: dict[str, int] = {}
    for done in sorted((ref_root / "chains" / REFERENCE_ARM).glob("*/s*/done.json")):
        fingerprint = json.loads(done.read_text())["fingerprint"]
        counts[fingerprint] = counts.get(fingerprint, 0) + 1
    return counts


def provenance(*, root: Path) -> None:
    """Record which code fingerprint each reference chain ran under, against the defining commit.

    Args:
        root: The 804 output folder.
    """
    ref_root = reference_root(root=root)
    counts = reference_fingerprints(ref_root=ref_root)
    expected = commit_fingerprint()
    record = {
        "commit": REFERENCE_COMMIT,
        "commit_fingerprint": expected,
        "chain_fingerprints": counts,
        "all_match": set(counts) == {expected},
    }
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "scores" / "reference_provenance.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


def repro(*, root: Path) -> None:
    """Compare the refitted K1-Ns chain of stage `repro` with the stored chain of the reference.

    The stored chain is always experiment 802's, whatever the reference source. The layout, the
    standardiser, the target scale, the number of knots, and the row counts must be
    equal. Each step's epochs may differ by at most `REPRO_EPOCH_TOLERANCE`, and the test MAE by at
    most `REPRO_MAE_TOLERANCE_MW`. The result is written to `scores/repro.json`.

    Args:
        root: The 804 output folder.
    """
    ref = stored_reference_root()
    stored = chain_dir(root=ref, arm=REFERENCE_ARM, month=REPRO_MONTH, seed=REPRO_SEED)
    mine = chain_dir(root=root, arm=REFERENCE_ARM, month=REPRO_MONTH, seed=REPRO_SEED)
    a = json.loads((stored / "summary.json").read_text())
    b = json.loads((mine / "summary.json").read_text())
    exact = {
        key: a[key] == b[key]
        for key in ("layout", "standardiser", "target_scale", "n_knots", "counts")
    }
    epochs = [(x["epochs"], y["epochs"]) for x, y in zip(a["steps"], b["steps"], strict=True)]
    hours = scored_hours(months=[REPRO_MONTH])
    maes = [
        mean_of(
            losses=chain_losses(
                root=r,
                arm=REFERENCE_ARM,
                month=REPRO_MONTH,
                seed=REPRO_SEED,
                hours=hours,
                own=own,
                arm_sha=arm_fingerprint(arm=REFERENCE_SWEEP_ARM) if own else None,
            )
        )
        for r, own in ((ref, False), (root, True))
    ]
    record = {
        "exact": exact,
        "epochs_stored_vs_refit": epochs,
        "mae_stored_mw": maes[0],
        "mae_refit_mw": maes[1],
        "passed": all(exact.values())
        and all(abs(x - y) <= REPRO_EPOCH_TOLERANCE for x, y in epochs)
        and abs(maes[0] - maes[1]) <= REPRO_MAE_TOLERANCE_MW,
    }
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "scores" / "repro.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


def chain_summaries(*, root: Path, arm: str, months: tuple[str, ...]) -> list[dict[str, Any]]:
    """Return the `summary.json` of every chain of an arm over the months and seeds."""
    return [
        json.loads(
            (chain_dir(root=root, arm=arm, month=month, seed=seed) / "summary.json").read_text()
        )
        for month in months
        for seed in SEEDS
    ]


def mean_chain_seconds(*, root: Path, arm: str) -> float | None:
    """Return an arm's mean chain time in seconds from the folder's time log, or None."""
    log = root / "logs" / "time_log.jsonl"
    if not log.exists():
        return None
    seconds = [
        entry["seconds"]
        for entry in (json.loads(line) for line in log.read_text().splitlines() if line.strip())
        if entry["arm"] == arm and entry["exit_code"] == 0
    ]
    return sum(seconds) / len(seconds) if seconds else None


def training_facts(*, root: Path, arm: str, months: tuple[str, ...]) -> dict[str, Any]:
    """Return an arm's chains at their epoch cap, median kept epoch, and mean chain time.

    Args:
        root: The folder holding the arm's chains.
        arm: The arm's folder name.
        months: The months scored.

    Returns:
        Per step: the number of chains at the cap and the median kept epoch; and the mean seconds.
    """
    summaries = chain_summaries(root=root, arm=arm, months=months)
    steps: dict[str, dict[str, float]] = {}
    for name in ("ens", "finetune"):
        entries = [s for summary in summaries for s in summary["steps"] if s["step"] == name]
        steps[name] = {
            "chains": len(entries),
            "at_cap": sum(bool(s["at_cap"]) if "at_cap" in s else False for s in entries),
            "median_kept_epoch": float(median(s["best_epoch"] for s in entries)),
        }
    return {"steps": steps, "mean_chain_seconds": mean_chain_seconds(root=root, arm=arm)}


def metric_row(*, losses: pl.DataFrame) -> dict[str, float]:
    """Return the MAE, the 11-quantile score, and the tail coverage and pinball losses."""
    return {column: mean_of(losses=losses, column=column) for column in LOSS_COLUMNS}


def screen_row(
    *, arm: SweepArm, root: Path, hours: pl.DataFrame, reference: pl.DataFrame
) -> dict[str, Any]:
    """Score one arm on the screen months against K1-Ns.

    Args:
        arm: The sweep arm.
        root: The 804 output folder.
        hours: The scored hours.
        reference: K1-Ns's losses on the screen months.

    Returns:
        The arm's screen MAE and metrics, its difference from K1-Ns (hour-weighted for both), its
        per-seed differences, the months below K1-Ns, its training facts, and whether it advances.
    """
    losses = arm_losses(
        root=root,
        arm=arm.name,
        months=SCREEN_MONTHS,
        hours=hours,
        own=True,
        arm_sha=arm_fingerprint(arm=arm),
    )
    ref_month, arm_month = month_means(losses=reference), month_means(losses=losses)
    ref_seed, arm_seed = seed_means(losses=reference), seed_means(losses=losses)
    mean, ref_mean = mean_of(losses=losses), mean_of(losses=reference)
    below = sum(arm_month[m] < ref_month[m] for m in SCREEN_MONTHS)
    return {
        "arm": arm.name,
        "axis": arm.axis,
        "label": arm.label,
        "screen_mae_mw": mean,
        "k1_ns_screen_mae_mw": ref_mean,
        "difference_mw": mean - ref_mean,
        "months_below_k1_ns": below,
        "per_month_mw": arm_month,
        "per_seed_difference_mw": {s: arm_seed[s] - ref_seed[s] for s in arm_seed},
        "metrics": metric_row(losses=losses),
        "training": training_facts(root=root, arm=arm.name, months=SCREEN_MONTHS),
        "advances": mean - ref_mean <= -ADVANCE_MARGIN_MW and below >= ADVANCE_MIN_MONTHS,
    }


def screen_scores(*, root: Path) -> dict[str, Any]:
    """Score every screen arm and apply the advance rule; return the record (nothing is written).

    Args:
        root: The 804 output folder.

    Returns:
        The record of `choose` plus `rows`, the reference's screen row, and `combined_row`.
    """
    ref_root = reference_root(root=root)
    source = reference_source(root=root)
    hashes = check_reference_chains(ref_root=ref_root, months=SCREEN_MONTHS, own=source == "804")
    record_reference_hashes(root=root, name="screen", hashes=hashes, source=source)
    hours = scored_hours(months=list(SCREEN_MONTHS))
    reference = arm_losses(
        root=ref_root, arm=REFERENCE_ARM, months=SCREEN_MONTHS, hours=hours, own=False
    )
    rows = [screen_row(arm=a, root=root, hours=hours, reference=reference) for a in ONE_CHANGE_ARMS]
    record: dict[str, Any] = choose(rows=rows) | {
        "rows": rows,
        "reference_source": source,
        "reference_fingerprints": reference_fingerprints(ref_root=ref_root),
        "k1_ns": {
            "per_month_mw": month_means(losses=reference),
            "metrics": metric_row(losses=reference),
            "mae_mw": mean_of(losses=reference),
        },
    }
    k1_chains = chain_dir(root=rows_root(), arm=K1_ARM, month=SCREEN_MONTHS[0], seed=0)
    if k1_chains.exists():
        record["k1_799_screen_mae_mw"] = mean_of(
            losses=arm_losses(
                root=rows_root(), arm=K1_ARM, months=SCREEN_MONTHS, hours=hours, own=False
            )
        )
    if (
        record["combined"]
        and chain_dir(root=root, arm=COMBINED_ARM, month=SCREEN_MONTHS[0], seed=0).exists()
    ):
        combined = SweepArm(**record["combined"])
        try:
            row = screen_row(arm=combined, root=root, hours=hours, reference=reference)
        except RuntimeError as error:
            print(f"The combined arm's chains are stale and are not scored: {error}")
            record["combined_stale"] = str(error)
        else:
            record["combined_row"] = row
            if row["advances"]:
                record["confirm"] = [*record["confirm"], COMBINED_ARM]
    return record


def screen(*, root: Path) -> None:
    """Score the screen, and write `screen.json`, `combined_arm.json`, and `arm_table.json`.

    Args:
        root: The output folder.
    """
    record = screen_scores(root=root)
    scores = root / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    if record["combined"]:
        (scores / "combined_arm.json").write_text(json.dumps(record["combined"], indent=1))
    (scores / "screen.json").write_text(json.dumps(record, indent=1, default=str))
    table = {row["arm"]: row for row in record["rows"]}
    if "combined_row" in record:
        table[COMBINED_ARM] = record["combined_row"]
    (scores / "arm_table.json").write_text(json.dumps(table, indent=1, default=str))
    for row in record["rows"]:
        print(
            f"{row['arm']:9s} {row['screen_mae_mw']:7.1f} MW ({row['difference_mw']:+6.1f} vs "
            f"K1-Ns {row['k1_ns_screen_mae_mw']:.1f}); months below K1-Ns "
            f"{row['months_below_k1_ns']}/4; advances {row['advances']}"
        )
    print(f"Kept {record['kept']}; confirm {record['confirm']}; combined {record['combined']}")


def paired_frame(*, treatment: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """Return the two arms' losses in the layout of `studies.bootstrap`."""
    frames = [
        frame.select(
            arm=pl.lit(name),
            site=pl.lit("national"),
            time="time",
            seed=pl.col("seed").cast(pl.Int64),
            month="month",
            loss="ae",
        )
        for name, frame in (("treatment", treatment), ("reference", reference))
    ]
    return pl.concat(frames)


def arm_verdict(
    *, upper: float, t_upper: float, lower: float, t_lower: float, threshold: float
) -> str:
    """Return `better`, `worse`, or `unresolved` for one confirmed arm.

    Args:
        upper: The bootstrap interval's upper bound.
        t_upper: The t interval's upper bound.
        lower: The bootstrap interval's lower bound.
        t_lower: The t interval's lower bound.
        threshold: The arm's threshold in MW (0, or a share of K1-Ns's MAE).

    Returns:
        `better` if both upper bounds are below the threshold, `worse` if both lower bounds are
        above 0, else `unresolved`.
    """
    if upper < threshold and t_upper < threshold:
        return "better"
    if lower > 0 and t_lower > 0:
        return "worse"
    return "unresolved"


def overall_verdict(*, arm_verdicts: list[str]) -> str:
    """Return the experiment's verdict from its confirmed arms' readings.

    Args:
        arm_verdicts: Each confirmed arm's `arm_verdict` (empty if no arm advanced).

    Returns:
        `supported` if any arm is better; `inconclusive` if none is better and one is unresolved;
        else `not supported` (every confirmed arm is worse, or nothing was confirmed).
    """
    if "better" in arm_verdicts:
        return "supported"
    if "unresolved" in arm_verdicts:
        return "inconclusive"
    return "not supported"


def confirm(*, root: Path) -> None:
    """Score each confirmed arm minus K1-Ns on the 37 other months, and write `confirm.json`.

    The choice of arms is recomputed from the screen scores, and a file that disagrees stops the
    run.

    Args:
        root: The output folder.

    Raises:
        RuntimeError: If `screen.json` differs from the recomputed choice.
    """
    record = screen_scores(root=root)
    written = json.loads((root / "scores" / "screen.json").read_text())
    if (record["confirm"], record["combined"]) != (written["confirm"], written["combined"]):
        msg = "scores/screen.json differs from the choice recomputed from the screen scores"
        raise RuntimeError(msg)
    ref_root = reference_root(root=root)
    source = reference_source(root=root)
    hashes = check_reference_chains(
        ref_root=ref_root, months=(*SCREEN_MONTHS, *CONFIRM_MONTHS), own=source == "804"
    )
    record_reference_hashes(root=root, name="confirm", hashes=hashes, source=source)
    combined = SweepArm(**record["combined"]) if record["combined"] else None
    hours = scored_hours(months=list(CONFIRM_MONTHS))
    reference = arm_losses(
        root=ref_root, arm=REFERENCE_ARM, months=CONFIRM_MONTHS, hours=hours, own=False
    )
    k1 = arm_losses(root=rows_root(), arm=K1_ARM, months=CONFIRM_MONTHS, hours=hours, own=False)
    k1_seconds = mean_chain_seconds(root=ref_root, arm=REFERENCE_ARM)
    results: list[dict[str, Any]] = []
    for name in record["confirm"]:
        arm = arm_by_name(name=name, combined=combined)
        treatment = arm_losses(
            root=root,
            arm=arm.name,
            months=CONFIRM_MONTHS,
            hours=hours,
            own=True,
            arm_sha=arm_fingerprint(arm=arm),
        )
        paired = paired_frame(treatment=treatment, reference=reference)
        lower, upper = bootstrap_difference_at_level(
            losses=paired,
            treatment="treatment",
            reference="reference",
            metric="loss",
            level=CONFIRM_LEVEL,
            n_resamples=N_RESAMPLES,
        )
        t_lower, t_upper = t_interval(paired=paired, level=CONFIRM_LEVEL)
        t_mae, r_mae = mean_of(losses=treatment), mean_of(losses=reference)
        seconds = mean_chain_seconds(root=root, arm=name)
        slow = bool(seconds and k1_seconds and seconds > SLOW_CHAIN_FACTOR * k1_seconds)
        threshold = -SLOW_CHAIN_THRESHOLD_SHARE * r_mae if slow else 0.0
        results.append(
            {
                "arm": name,
                "treatment_mae_mw": t_mae,
                "k1_ns_mae_mw": r_mae,
                "estimate_mw": t_mae - r_mae,
                "level_pct": CONFIRM_LEVEL,
                "bootstrap_lower": lower,
                "bootstrap_upper": upper,
                "t_lower": t_lower,
                "t_upper": t_upper,
                "half_width_mw": (upper - lower) / 2,
                "slow_chain": slow,
                "threshold_mw": threshold,
                "reading": arm_verdict(
                    upper=upper, t_upper=t_upper, lower=lower, t_lower=t_lower, threshold=threshold
                ),
                "descriptive_minus_k1_799_mw": t_mae - mean_of(losses=k1),
                "k1_ns_minus_k1_799_mw": r_mae - mean_of(losses=k1),
                "per_seed_difference_mw": {
                    s: v - seed_means(losses=reference)[s]
                    for s, v in seed_means(losses=treatment).items()
                },
                "metrics": metric_row(losses=treatment),
                "training": training_facts(root=root, arm=name, months=CONFIRM_MONTHS),
            }
        )
        print(json.dumps(results[-1], default=str))
    overall = overall_verdict(arm_verdicts=[r["reading"] for r in results])
    (root / "scores" / "confirm.json").write_text(
        json.dumps(
            {
                "results": results,
                "verdict": overall,
                "reference_source": source,
                "reference_fingerprints": reference_fingerprints(ref_root=ref_root),
            },
            indent=1,
            default=str,
        )
    )
    print(f"Verdict: {overall}")


def _own_chain_is_current(*, folder: Path, name: str, root: Path) -> bool:
    """Return whether an own chain has the current code fingerprint and its arm's current hash."""
    path = root / "scores" / "combined_arm.json"
    combined = SweepArm(**json.loads(path.read_text())) if path.exists() else None
    try:
        require_own_chain_current(
            folder=folder, arm_sha=arm_fingerprint(arm=arm_by_name(name=name, combined=combined))
        )
    except RuntimeError, KeyError:
        return False
    return True


def checks(*, root: Path) -> None:
    """Write the median minus the mean of the 11 stored quantiles, per series, for every arm.

    The forecast's mean is not stored, so the plain average of the 11 quantiles stands in for it.
    The 11 levels are symmetric about 0.5, so the gap is zero for a symmetric forecast and its sign
    follows the skew. The average gives the centre a heavy weight (3 of the 11 levels lie between
    q40 and q60) and the tails a light one, so the true mean lies further from the median than the
    gap shows: read the gap as a skew indicator, not as an estimate of the mean. The command reads
    the chains of this experiment whose code fingerprint is current, and K1-Ns's reference chains.

    Args:
        root: The output folder.
    """
    out: dict[str, dict[str, float]] = {}
    folders = [
        *(root / "chains").glob("*"),
        *(
            [reference_root(root=root) / "chains" / REFERENCE_ARM]
            if reference_source(root=root) == "802"
            else []
        ),
    ]
    for folder in sorted(folders):
        frames = []
        for path in sorted(folder.glob("*/s*/predictions.parquet")):
            done = path.parent / "done.json"
            if not done.exists():
                continue
            if folder.parent.parent == root and not _own_chain_is_current(
                folder=path.parent, name=folder.name, root=root
            ):
                continue
            frames.append(
                pl.scan_parquet(path)
                .filter(pl.col("row_kind") == "test")
                .select("series_id", *QUANTILE_COLUMNS)
                .collect()
            )
        if not frames:
            continue
        gap = (
            pl.concat(frames)
            .with_columns(gap=pl.col(MEDIAN_COLUMN) - pl.mean_horizontal(*QUANTILE_COLUMNS))
            .group_by("series_id")
            .agg(mean_gap_mw=pl.col("gap").mean())
            .sort("series_id")
        )
        key = f"{folder.name} (reference)" if folder.parent.parent != root else folder.name
        out[key] = dict(gap.iter_rows())
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "scores" / "median_minus_mean.json").write_text(json.dumps(out, indent=1))
    worst = max((abs(v) for arm in out.values() for v in arm.values()), default=float("nan"))
    print(f"{len(out)} arms; the largest |median - mean of quantiles| is {worst:.1f} MW")


def main() -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["screen", "confirm", "provenance", "repro", "checks"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-dir", type=Path, default=SMOKE_DIR)
    args = parser.parse_args()
    if not args.smoke:
        try:
            require_markers()
        except GateError as error:
            print(f"Refused: {error}", file=sys.stderr)
            sys.exit(EXIT_PHASE_REFUSED)
    root = output_root(smoke=args.smoke, smoke_dir=args.smoke_dir)
    {
        "screen": screen,
        "confirm": confirm,
        "provenance": provenance,
        "repro": repro,
        "checks": checks,
    }[args.command](root=root)


if __name__ == "__main__":
    main()
