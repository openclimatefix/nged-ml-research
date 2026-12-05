# ruff: noqa: E501
"""Experiment 759's gallery of injected persistent steps on real rows (CPU, no fit).

Phase `gallery` of `run_e00759.sh` runs `python e00759_gallery.py --refit R --out-dir DIR`; the smoke
run calls it with `--check`. The script draws one epoch of steps for the forecast runs of a refit's
scored rows, with the same code that training uses (`e00759_level.draw_epoch` and `row_shifts`), and
shows what P1 and P1P would train on: for a few injected runs, the observed target, P1's target
(shifted by the same step as the lag), and P1P's target (shifted by an independent step). It also
prints the lag-pattern overlap between the rows that persistent steps shift and the rows that the
temporary bank shifts.

The lags are approximated from the scored rows: a row's day lag is the latest half-hour 48 slots
apart from the valid time that lies before the origin, and its week lag the latest one 336 slots
apart. The training code reads the lag times the model really uses. Steps are drawn in capacity
shares, so `lag_std` and `target_std` are 1 here.

`--check` runs on a small synthetic grid, needs no data, and asserts that the lag-pattern overlap is
finite and between 0 and 1 and that the drawn shares and depths are not all zero.
"""

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any, Final

import e00759_common as paths
import e00759_level as level
import numpy as np

DAY_SLOTS: Final[int] = 48
WEEK_SLOTS: Final[int] = 336
SHOWN_RUNS: Final[int] = 4
GALLERY_SEED: Final[int] = 7590


def lag_times(*, vidx: np.ndarray, oidx: np.ndarray, period: int) -> np.ndarray:
    """Return, per row, the latest `valid - k * period` half-hour that lies before the origin."""
    behind = np.maximum(vidx - (oidx - paths.CAP_STEPS), 0)
    steps = -(-behind // period)
    return vidx - steps * period


def gallery_rows(
    *, grid: np.ndarray, series: np.ndarray, oidx: np.ndarray, vidx: np.ndarray, rng_seed: int
) -> dict[str, Any]:
    """Draw one epoch of steps on the rows and return the arrays the plots and the check read.

    Args:
        grid: (series, half-hours) cleaned power in capacity shares, NaN where unread.
        series: Each row's series index into `grid`.
        oidx: Each row's origin half-hour.
        vidx: Each row's valid half-hour.
        rng_seed: The seed of the draws.

    Returns:
        `run_of_row`, the shifts `add_day`, `add_week`, and `add_z` of P1 and `add_z_placebo` of P1P,
        the run table's `inject` flags, and the lag-pattern shares of the shifted rows.
    """
    day = lag_times(vidx=vidx, oidx=oidx, period=DAY_SLOTS)
    week = lag_times(vidx=vidx, oidx=oidx, period=WEEK_SLOTS)
    day_visible = np.isfinite(grid[series, np.clip(day, 0, grid.shape[1] - 1)]) & (day >= 0)
    week_visible = np.isfinite(grid[series, np.clip(week, 0, grid.shape[1] - 1)]) & (week >= 0)
    # keep only lags at least 48 half-hours before the origin, as the training rows' look-ahead guard
    day_visible &= day <= oidx - paths.CAP_STEPS
    week_visible &= week <= oidx - paths.CAP_STEPS
    table = level.build_run_table(
        primary=series, origin_idx=oidx, day_idx=day, week_idx=week,
        day_visible=day_visible, week_visible=week_visible, is_val=np.zeros(len(series), dtype=bool),
    )  # fmt: skip
    rng = np.random.default_rng([rng_seed, paths.STEP_SEED_TAG])
    placebo_rng = np.random.default_rng([rng_seed, paths.PLACEBO_SEED_TAG])
    draw = level.draw_epoch(table=table, rng=rng, placebo_rng=placebo_rng, kind="linked")
    placebo = level.draw_epoch(
        table=table,
        rng=np.random.default_rng([rng_seed, paths.STEP_SEED_TAG]),
        placebo_rng=np.random.default_rng([rng_seed, paths.PLACEBO_SEED_TAG]),
        kind="placebo",
    )
    ones = np.ones(2)
    kwargs = {
        "table": table, "day_idx": day, "week_idx": week, "day_visible": day_visible,
        "week_visible": week_visible, "is_val": np.zeros(len(series), dtype=bool),
        "lag_std": ones, "target_std": np.ones(len(series)),
    }  # fmt: skip
    linked = level.row_shifts(draw=draw, **kwargs)
    independent = level.row_shifts(draw=placebo, **kwargs)
    patterns = level.lag_patterns(
        day_shifted=linked.add_day != 0, week_shifted=linked.add_week != 0
    )
    return {
        "run_of_row": table.run_of_row,
        "inject": draw.inject,
        "add_day": linked.add_day,
        "add_week": linked.add_week,
        "add_z": linked.add_z,
        "add_z_placebo": independent.add_z,
        "depth": draw.share,
        "patterns": patterns,
    }


def report(*, out: dict[str, Any], temporary: dict[str, float] | None) -> float:
    """Print the shares, depths, and lag-pattern overlap of a gallery draw.

    Args:
        out: The gallery draw's arrays, keyed by name.
        temporary: The temporary shifts' lag patterns, or None.

    Returns:
        The lag-pattern overlap.
    """
    inject = out["inject"]
    depth = out["depth"]
    assert isinstance(inject, np.ndarray)
    assert isinstance(depth, np.ndarray)
    patterns = out["patterns"]
    assert isinstance(patterns, dict)
    if temporary is None:
        print(
            f"gallery: lag patterns {patterns}; the temporary patterns are not yet on file",
            flush=True,
        )
        return float("nan")
    overlap = level.pattern_overlap(persistent=patterns, temporary=temporary)
    print(
        f"gallery: {int(inject.sum()):,} of {len(inject):,} runs injected "
        f"({inject.mean():.3f}); mean absolute depth {np.abs(depth[inject]).mean():.3f}; "
        f"lag patterns {patterns}; overlap with the temporary shifts' patterns {overlap:.3f}",
        flush=True,
    )
    return overlap


def check() -> None:
    """Run the gallery's draws on a synthetic grid and assert the plan's sanity conditions."""
    rng = np.random.default_rng(GALLERY_SEED)
    grid = rng.uniform(0.1, 0.9, size=(3, 60 * DAY_SLOTS))
    series, oidx, vidx = [], [], []
    for s in range(3):
        for origin_day in range(25, 45):
            origin = origin_day * DAY_SLOTS
            for lead in range(DAY_SLOTS, 4 * DAY_SLOTS, 6):
                series.append(s)
                oidx.append(origin)
                vidx.append(origin + lead)
    out = gallery_rows(
        grid=grid, series=np.array(series), oidx=np.array(oidx), vidx=np.array(vidx),
        rng_seed=GALLERY_SEED,
    )  # fmt: skip
    overlap = report(
        out=out, temporary={"day only": 0.6, "week only": 0.2, "both": 0.2}
    )  # a stand-in: the check needs no history file
    assert np.isfinite(overlap), "the lag-pattern overlap is not finite"
    assert 0.0 <= overlap <= 1.0, f"the lag-pattern overlap {overlap} is outside 0 to 1"
    assert out["inject"].any(), "no run was injected"  # ty: ignore[unresolved-attribute]
    assert (np.asarray(out["add_day"]) != 0).any(), "no day lag was shifted"
    assert (np.asarray(out["add_z"]) != 0).any(), "no target was shifted"
    assert (np.asarray(out["depth"]) != 0).any(), "every depth is zero"
    print("gallery check passed", flush=True)


def draw_plots(*, refit: str, out_dir: Path) -> None:
    """Draw the gallery of a refit's rows to `out_dir` as SVG files and print the overlap."""
    import altair as alt
    import e00759_score as score
    import plotting.ocf_theme as ocf
    import polars as pl

    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
    info = score.build_layout(refit=refit)
    cap_mw = 100.0 / info.scale  # per row; per series below
    cap_of_series = np.zeros(info.grid.shape[0])
    cap_of_series[info.grid_row] = cap_mw
    grid = info.grid / np.maximum(cap_of_series, 1e-9)[:, None]
    eight = score.group_masks()["eight"]  # substations only: no metered generator is shown
    use = eight[info.primary]
    out = gallery_rows(
        grid=grid, series=info.grid_row[use], oidx=info.oidx[use], vidx=info.vidx[use],
        rng_seed=GALLERY_SEED,
    )  # fmt: skip
    record = paths.read_pattern_record()
    report(out=out, temporary=None if record is None else record["lag_patterns_temporary"])
    run_of_row = np.asarray(out["run_of_row"])
    injected = np.flatnonzero(np.asarray(out["inject"]))
    pick = injected[:: max(len(injected) // SHOWN_RUNS, 1)][:SHOWN_RUNS]
    y = info.y[use] / 100.0
    hours = (info.vidx[use] - info.oidx[use]) / 2.0
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in pick:
        rows = np.flatnonzero(run_of_row == run)
        frame = pl.concat(
            [
                pl.DataFrame(
                    {
                        "hours": hours[rows],
                        "share": (y[rows] + shift[rows]).astype(np.float64),
                        "series": name,
                    }
                )
                for name, shift in (
                    ("observed", np.zeros(len(y))),
                    ("P1 target", np.asarray(out["add_z"])),
                    ("P1P target", np.asarray(out["add_z_placebo"])),
                )
            ]
        )
        chart = (
            alt.Chart(frame)
            .mark_line(aria=False)
            .encode(  # ty: ignore[unresolved-attribute]
                x=alt.X("hours:Q", title="Hours after the origin"),
                y=alt.Y("share:Q", title="Share of capacity"),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(
                        domain=["observed", "P1 target", "P1P target"],
                        range=[ocf.BLACK_1, ocf.DATA_BLUE, ocf.BRAND_ORANGE],
                    ),
                ),
            )
            .properties(width=420, height=140)
        )
        chart.save(out_dir / f"gallery_run{int(run)}.svg")
    print(f"gallery: wrote {len(pick)} plots to {out_dir}", flush=True)


def main() -> None:
    """Run the check or draw the gallery."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", default="2025-11")
    parser.add_argument("--out-dir", type=Path, default=paths.CHART_DIR / "gallery")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        if args.check:
            check()
        else:
            draw_plots(refit=args.refit, out_dir=args.out_dir)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="gallery", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
