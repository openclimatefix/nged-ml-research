# ruff: noqa: E501
"""Experiment 756: the synthetic-world gallery of M1's injected steps (CPU, before the first fit).

Usage: python e00756_gallery.py [--fold 2026-03] [--passes 12] [--out DIR]

The gallery draws M1's steps on the real stage 2 stream of fold 2026-03, seed 0, and shows each
component separately: the clean history and target, the same window with the step injected, and
their difference, which must be exactly zero before the onset. It writes SVG files (optimised with
`npx svgo@4 --multipass --precision=1 --final-newline`) into the experiment's docs folder, or `--out`:

- `gallery_steps_1.svg` and `gallery_steps_2.svg`: 8 windows of 15 days (the 14 history rows and the
  target row of lead day 1), both series, both signs, onsets at mid-day and in the newest history
  row, small (at most 10% of capacity) and large (at least 20%) depths;
- `gallery_draws.svg`: the drawn depths, the onset ages, and the injected share per pass;
- `gallery_night_levels.svg`: each series' real night level from 2024 to June 2026 with the detected
  onsets marked.

The gallery reads the real data through experiment 756's adapter and writes nothing but figures.
The windows are chosen by the stated rules of `PANELS` (the first stream sample that matches), never
by eye.
"""

import argparse
import dataclasses
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00756_common as mine
import e00756_level as level
import e00756_plots as plots
import numpy as np
import polars as pl

SMALL_DEPTH: Final[float] = 0.10
LARGE_DEPTH: Final[float] = 0.20
MIDDAY_CLOCK_MINUTES: Final[tuple[int, int]] = (9 * 60, 15 * 60)
"""A mid-day onset has a UTC stamp from 09:00 to 15:00 (columns count half-hours from 12:00 UTC)."""
MIN_VISIBLE_SHARE: Final[float] = 0.7
MIN_TARGET_TOKENS: Final[int] = 40
MIN_ROWS_AFTER: Final[int] = 3
"""A mid-day onset leaves at least this many full history rows after it."""
NEWEST_ROW_START: Final[int] = (level.N_ROWS - 1) * level.N_COLS
"""The time-ordered position at which the newest history row (age 2) begins."""
PANEL_HEIGHT_PX: Final[int] = 110
DIFFERENCE_HEIGHT_PX: Final[int] = 50
NIGHT_LEVEL_START: Final[str] = "2024-01-01"
END_DATE: Final[date] = date.fromisoformat(mine.SELECTION_END)
"""The night-level chart stops here, the end of the selection months."""


@dataclasses.dataclass(frozen=True)
class PanelSpec:
    """The rule that picks one window of the gallery.

    Attributes:
        row: The series row (0 is series 28, 1 is series 27).
        sign: +1 or -1.
        onset: `midday` (a mid-day onset with at least `MIN_ROWS_AFTER` rows after it) or `newest`
            (the onset lies in the newest history row).
        size: `small` or `large`.
    """

    row: int
    sign: int
    onset: str
    size: str


PANELS: Final[tuple[PanelSpec, ...]] = (
    PanelSpec(0, 1, "midday", "small"),
    PanelSpec(0, -1, "midday", "large"),
    PanelSpec(1, 1, "midday", "large"),
    PanelSpec(1, -1, "midday", "small"),
    PanelSpec(0, 1, "newest", "small"),
    PanelSpec(0, -1, "newest", "large"),
    PanelSpec(1, 1, "newest", "large"),
    PanelSpec(1, -1, "newest", "small"),
)
"""Eight windows: the first four have mid-day onsets, the last four have onsets in the newest row."""


def matches(*, spec: PanelSpec, row: int, onset: int, share: float) -> bool:
    """Return whether an injected sample (series row, onset position, signed share) fits a spec."""
    if row != spec.row or int(np.sign(share)) != spec.sign:
        return False
    depth = abs(share)
    if (spec.size == "small" and depth > SMALL_DEPTH) or (
        spec.size == "large" and depth < LARGE_DEPTH
    ):
        return False
    if spec.onset == "newest":
        return onset >= NEWEST_ROW_START
    clock = (12 * 60 + 30 * (onset % level.N_COLS)) % (24 * 60)
    rows_after = level.N_ROWS - 1 - onset // level.N_COLS
    return (
        MIDDAY_CLOCK_MINUTES[0] <= clock <= MIDDAY_CLOCK_MINUTES[1] and rows_after >= MIN_ROWS_AFTER
    )


def has_data(*, visible: np.ndarray, target: np.ndarray, onset: int) -> bool:
    """Return whether a sample shows something on both sides of its onset and on its target row.

    A window needs `MIN_VISIBLE_SHARE` of its history tokens visible before and after the onset and
    `MIN_TARGET_TOKENS` finite target tokens, so that the three components of the gallery are drawn.

    Args:
        visible: (14, 48) bool.
        target: (48,) standardised target, NaN where absent.
        onset: The time-ordered onset position.

    Returns:
        Whether the sample passes both tests.
    """
    in_time = visible.reshape(-1)[np.argsort(level.time_position().reshape(-1))]
    before, after = in_time[:onset], in_time[onset:]
    return (
        len(before) > 0
        and before.mean() >= MIN_VISIBLE_SHARE
        and after.mean() >= MIN_VISIBLE_SHARE
        and int(np.isfinite(target).sum()) >= MIN_TARGET_TOKENS
    )


def onset_age_days(*, onset: np.ndarray) -> np.ndarray:
    """Return how many days before the origin day's 12:00 UTC each time-ordered onset position lies."""
    onset = np.asarray(onset)
    return (level.N_ROWS + 1 - onset // level.N_COLS) - (onset % level.N_COLS) / level.N_COLS


@dataclasses.dataclass
class Window:
    """One gallery window: the history and the target row, clean and injected, in % of capacity.

    Attributes:
        spec: The rule that picked the window.
        days: The time of each history token in days before the origin day's 12:00 UTC (negative).
        target_days: The same for the 48 target tokens (0 to 1).
        clean: The clean history, NaN where a token is not visible.
        injected: The history with the step.
        clean_target: The clean target, NaN where a token is not a target.
        injected_target: The target with the step.
        onset_day: The onset in the same unit as `days`.
        share: The signed step in % of capacity.
    """

    spec: PanelSpec
    days: np.ndarray
    target_days: np.ndarray
    clean: np.ndarray
    injected: np.ndarray
    clean_target: np.ndarray
    injected_target: np.ndarray
    onset_day: float
    share: float


def build_window(
    *, spec: PanelSpec, hist: np.ndarray, hist_stepped: np.ndarray, visible: np.ndarray,
    target: np.ndarray, target_stepped: np.ndarray, mean: float, std: float, onset: int, share: float,
) -> Window:  # fmt: skip
    """Convert one sample's standardised arrays to a window in % of capacity, in time order.

    Args:
        spec: The window's rule.
        hist: (14, 48) clean standardised history, row 0 the newest.
        hist_stepped: The same with the step.
        visible: (14, 48) bool.
        target: (48,) clean standardised target, NaN where absent.
        target_stepped: The target with the step.
        mean: The series' mean power over capacity (the standardiser's).
        std: The series' standard deviation over capacity.
        onset: The time-ordered onset position.
        share: The signed step in share of capacity.

    Returns:
        The window.
    """
    order = np.argsort(level.time_position().reshape(-1))
    flat = lambda a: a.reshape(-1)[order]  # noqa: E731
    pct = lambda z: (z * std + mean) * 100  # noqa: E731
    clean = np.where(flat(visible), pct(flat(hist)), np.nan)
    stepped = np.where(flat(visible), pct(flat(hist_stepped)), np.nan)
    position = np.arange(level.N_TOKENS)
    return Window(
        spec=spec,
        days=(position - level.N_TOKENS - 48) / level.N_COLS,
        target_days=np.arange(level.N_COLS) / level.N_COLS,
        clean=clean, injected=stepped,
        clean_target=pct(target), injected_target=pct(target_stepped),
        onset_day=float((onset - level.N_TOKENS - 48) / level.N_COLS),
        share=share * 100,
    )  # fmt: skip


def step_difference_report(*, window: Window) -> dict[str, float]:
    """Return the largest absolute difference before the onset, after it, and on the target row."""
    before = window.days < window.onset_day
    diff = window.injected - window.clean
    target_diff = window.injected_target - window.clean_target

    def largest(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        return float(np.abs(finite).max()) if finite.size else float("nan")

    return {
        "before_onset": largest(diff[before]),
        "after_onset": largest(diff[~before]),
        "target": largest(target_diff),
        "step_pct": abs(window.share),
        "onset_day": window.onset_day,
        "finite_clean": float(np.isfinite(window.clean).sum()),
        "finite_injected": float(np.isfinite(window.injected).sum()),
        "finite_target": float(np.isfinite(window.clean_target).sum()),
        "finite_target_injected": float(np.isfinite(window.injected_target).sum()),
    }


def step_difference_is_exact(*, window: Window) -> bool:
    """Return whether the injected series equals the clean series before the onset and differs after it."""
    before = window.days < window.onset_day
    diff = window.injected - window.clean
    ok_before = bool(np.all(np.abs(diff[before & np.isfinite(diff)]) < 1e-9))
    after = diff[(~before) & np.isfinite(diff)]
    target_diff = window.injected_target - window.clean_target
    target_diff = target_diff[np.isfinite(target_diff)]
    return (
        ok_before
        and bool(after.size == 0 or np.abs(after).max() > 0)
        and bool(target_diff.size and np.abs(target_diff).max() > 0)
    )


# --- charts ------------------------------------------------------------------------------------


def window_chart(*, window: Window) -> alt.TopLevelMixin:
    """Return one window: clean and injected series on top, their difference below."""
    spec = window.spec
    series = mine.SERIES[spec.row]
    parts = []
    for name, days, values in (
        ("clean", window.days, window.clean),
        ("injected", window.days, window.injected),
        ("clean", window.target_days, window.clean_target),
        ("injected", window.target_days, window.injected_target),
    ):
        parts.append(pl.DataFrame({"day": days, "value": values, "kind": name}))
    top_frame = pl.concat(parts).drop_nans("value")
    diff_hist = pl.DataFrame({"day": window.days, "value": window.injected - window.clean})
    diff_target = pl.DataFrame(
        {"day": window.target_days, "value": window.injected_target - window.clean_target}
    )
    diff_frame = pl.concat([diff_hist, diff_target]).drop_nans("value")
    x = alt.X(
        "day:Q",
        title="Days from the origin day's 12:00 UTC (history to the left; target day 0 to 1)",
        scale=alt.Scale(domain=[-15, 1]),
        axis=alt.Axis(values=[-14, -12, -10, -8, -6, -4, -2, 0, 1], format="d"),
    )
    onset = (
        alt.Chart(pl.DataFrame({"day": [window.onset_day]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.GREY, strokeDash=[4, 3], aria=False)
        .encode(x="day:Q")
    )
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=["clean", "injected"], range=[plots.GREY, plots.ocf_theme.BRAND_ORANGE]
        ),
        title=None,
        legend=alt.Legend(orient="top", labelLimit=0),
    )
    top = alt.layer(
        alt.Chart(top_frame)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.2, aria=False)
        .encode(
            x=x,
            y=alt.Y("value:Q", title="% of capacity", scale=alt.Scale(zero=False)),
            color=colour,
            detail="kind:N",
        ),
        onset,
    ).properties(width=plots.PLOT_WIDTH, height=PANEL_HEIGHT_PX)
    bottom = alt.layer(
        alt.Chart(diff_frame)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.2, color=plots.ocf_theme.DATA_BLUE, aria=False)
        .encode(x=x, y=alt.Y("value:Q", title="Difference")),
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color=plots.ZERO_RULE, aria=False)
        .encode(y="y:Q"),  # ty: ignore[unresolved-attribute]
        onset,
    ).properties(width=plots.PLOT_WIDTH, height=DIFFERENCE_HEIGHT_PX)
    where = "mid-day onset" if spec.onset == "midday" else "onset in the newest history row"
    label = f"{plots.SERIES_LABEL[series]}: step of {window.share:+.0f}% of capacity, {where}"
    return alt.vconcat(top, bottom, spacing=4).properties(title=label)


def gallery_charts(*, windows: list[Window]) -> list[alt.TopLevelMixin]:
    """Return two figures of four windows each."""
    out = []
    for part, chunk in enumerate((windows[:4], windows[4:]), start=1):
        heading = "mid-day onsets" if part == 1 else "onsets in the newest history row"
        out.append(
            alt.vconcat(*[window_chart(window=w) for w in chunk], spacing=18).properties(  # ty: ignore[invalid-argument-type]
                title=plots.title(
                    main=f"M1's injected level steps on real windows of the grid supply points: {heading}",
                    sub=(
                        "Grey: real cleaned readings. Orange: the same window with one injected step. "
                        "Blue: orange minus grey, which is exactly zero before the dashed onset. "
                        "Windows are the first samples of the training stream (fold 2026-03, seed 0) that fit each rule."
                    ),
                )
            )
        )
    return out


def draws_chart(
    *, share: np.ndarray, onset: np.ndarray, per_pass: list[float]
) -> alt.TopLevelMixin:
    """Return histograms of the drawn depths and onset ages, and the injected share per pass."""
    depth = pl.DataFrame({"share": share * 100})
    hist_depth = (
        alt.Chart(depth)  # ty: ignore[unresolved-attribute]
        .mark_bar(color=plots.ocf_theme.BRAND_ORANGE, aria=False)
        .encode(
            x=alt.X(
                "share:Q",
                bin=alt.Bin(step=2.5),
                title="Drawn step (% of capacity; sign is the direction)",
            ),
            y=alt.Y("count():Q", title="Injected samples"),
        )
        .properties(
            width=plots.PLOT_WIDTH,
            height=120,
            title="Depths: uniform from 3 to 30% of capacity, random sign",
        )
    )
    ages = pl.DataFrame({"age": onset_age_days(onset=onset)})
    hist_age = (
        alt.Chart(ages)  # ty: ignore[unresolved-attribute]
        .mark_bar(color=plots.ocf_theme.DATA_BLUE, aria=False)
        .encode(
            x=alt.X(
                "age:Q",
                bin=alt.Bin(step=1),
                title="Onset age (days before the origin day's 12:00 UTC)",
                axis=alt.Axis(format="d", tickMinStep=1),
            ),
            y=alt.Y("count():Q", title="Injected samples"),
        )
        .properties(
            width=plots.PLOT_WIDTH,
            height=120,
            title="Onsets: uniform over the visible history tokens",
        )
    )
    passes = pl.DataFrame(
        {"pass": list(range(1, len(per_pass) + 1)), "share": [p * 100 for p in per_pass]}
    )
    rule = (
        alt.Chart(pl.DataFrame({"y": [mine.STEP_PROB * 100]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=plots.ZERO_RULE, strokeDash=[4, 3], aria=False)
        .encode(y="y:Q")
    )  # ty: ignore[unresolved-attribute]
    line = (
        alt.Chart(passes)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, color=plots.ocf_theme.DATA_PURPLE, aria=False)
        .encode(
            x=alt.X("pass:Q", title="Training pass", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("share:Q", title="Samples injected (%)", scale=alt.Scale(domain=[0, 60])),
        )
    )
    per = alt.layer(line, rule).properties(
        width=plots.PLOT_WIDTH,
        height=120,
        title="Injected share per pass (dashed: the planned 30%)",
    )
    return alt.vconcat(hist_depth, hist_age, per, spacing=22).properties(
        title=plots.title(
            main="What M1 injects: the drawn steps over the real stream of fold 2026-03, seed 0, stage 2",
            sub="Each count is a training sample that received a step in the passes shown.",
        )
    )


def night_levels_chart(
    *, levels: dict[int, pl.DataFrame], onsets: pl.DataFrame
) -> alt.TopLevelMixin:
    """Return each series' night level with the detected onsets marked.

    Args:
        levels: Per series a frame with `date` (a Python date) and `level` (% of capacity).
        onsets: The detector's onsets, with `time_series_id`, `onset_date`, and `sign`.

    Returns:
        The chart.
    """
    panels = []
    for series in mine.SERIES:
        frame = levels[series].drop_nulls("level").filter(pl.col("date") < END_DATE)
        line = (
            alt.Chart(frame)  # ty: ignore[unresolved-attribute]
            .mark_line(strokeWidth=0.9, color=plots.READINGS_COLOUR, aria=False)
            .encode(
                x=alt.X(
                    "date:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=7)
                ),
                y=alt.Y(
                    "level:Q", title="Night level (% of capacity)", scale=alt.Scale(zero=False)
                ),
            )
        )
        marks = onsets.filter(
            pl.col("time_series_id") == series, pl.col("onset_date") < END_DATE
        ).with_columns(
            sign_text=pl.when(pl.col("sign") > 0).then(pl.lit("Rise")).otherwise(pl.lit("Fall"))
        )
        layers = [line]
        if marks.height:
            layers.append(
                alt.Chart(marks)  # ty: ignore[unresolved-attribute]
                .mark_rule(strokeWidth=1.4, aria=False)
                .encode(
                    x="onset_date:T",
                    color=alt.Color(
                        "sign_text:N",
                        scale=alt.Scale(
                            domain=["Rise", "Fall"],
                            range=[plots.ocf_theme.BRAND_ORANGE, plots.ocf_theme.DATA_SKY],
                        ),
                        title="Detected onset",
                        legend=alt.Legend(orient="top"),
                    ),
                )
            )
        panels.append(
            alt.layer(*layers).properties(
                width=plots.PLOT_WIDTH, height=130, title=plots.SERIES_LABEL[series]
            )
        )
    return alt.vconcat(*panels, spacing=24).properties(
        title=plots.title(
            main="The detector's level shifts on the real night level of each grid supply point",
            sub=(
                "Night level: the mean cleaned reading over the 10 half-hours ending 22:30 to 03:00 UTC, as a "
                "% of effective capacity. A rule (a change of at least 8% of capacity between the 7 days "
                f"before and the 7 days after a day) marks onsets. Dates before {END_DATE.day} {END_DATE:%B %Y} only."
            ),
        )
    )


# --- data --------------------------------------------------------------------------------------


def stream_samples(*, fold: str, passes: int, device: str) -> dict[str, Any]:
    """Draw M1's steps on the real stage 2 stream of one fold and collect what the charts need.

    Args:
        fold: The held-out month, such as `2026-03`.
        passes: The number of passes over the stream.
        device: The torch device.

    Returns:
        `windows` (a `Window` per rule of `PANELS`), `share` and `onset` of every injected sample,
        `per_pass` (the injected share of each pass), and `data` (the fold data).
    """
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import e00756_inputs as inputs

    pipe = inputs.load_closure(month=fold, phase="train")
    data = inputs.build_fold_data(pipe=pipe, device=device, with_pv=False)
    world = tr.World(
        source=data.source, cutoff_idx=data.cutoff_idx, clean=data.clean,
        target_mean=data.target_mean, target_std=data.target_std, month=fold,
    )  # fmt: skip
    samples = tr.make_samples(world=world, stage=2, placebo=False)
    cut = tr.target_end(world=world, stage=2)
    found: dict[PanelSpec, Window] = {}
    shares: list[np.ndarray] = []
    onsets: list[np.ndarray] = []
    per_pass: list[float] = []
    for pass_index in range(passes):
        rng = np.random.default_rng([0, 2, pass_index])
        step_rng = np.random.default_rng([0, 2, pass_index, 756])
        order = rng.permutation(np.nonzero(~samples.is_val)[0])
        injected = 0
        for start in range(0, len(order), tr.BATCH):
            sel = order[start : start + tr.BATCH]
            b = tr.batch_for(
                source=data.source, samples=samples, index=sel,
                lead=np.zeros(len(sel), dtype=np.int64), ensemble=True, cut=cut, dropout=None,
            )  # fmt: skip
            primary = b.inputs.primary.cpu().numpy()
            draw = level.draw_steps(
                rng=step_rng, hist_visible=b.inputs.hist_visible.cpu().numpy(),
                target_std=data.target_std[primary],
            )  # fmt: skip
            power, target = level.apply_steps(
                hist_power=b.inputs.hist_power, hist_visible=b.inputs.hist_visible,
                target=b.target, draw=draw,
            )  # fmt: skip
            injected += int(draw.inject.sum())
            shares.append(draw.share[draw.inject])
            onsets.append(draw.onset[draw.inject])
            for i in np.nonzero(draw.inject)[0]:
                for spec in PANELS:
                    if (
                        spec in found
                        or not matches(
                            spec=spec,
                            row=int(primary[i]),
                            onset=int(draw.onset[i]),
                            share=float(draw.share[i]),
                        )
                        or not has_data(
                            visible=b.inputs.hist_visible[i].cpu().numpy(),
                            target=b.target[i].cpu().numpy(),
                            onset=int(draw.onset[i]),
                        )
                    ):
                        continue
                    found[spec] = build_window(
                        spec=spec, hist=b.inputs.hist_power[i].cpu().numpy(),
                        hist_stepped=power[i].cpu().numpy(),
                        visible=b.inputs.hist_visible[i].cpu().numpy(),
                        target=b.target[i].cpu().numpy(), target_stepped=target[i].cpu().numpy(),
                        mean=float(data.target_mean[primary[i]]), std=float(data.target_std[primary[i]]),
                        onset=int(draw.onset[i]), share=float(draw.share[i]),
                    )  # fmt: skip
        per_pass.append(injected / int((~samples.is_val).sum()))
        print(f"pass {pass_index + 1}: injected share {per_pass[-1]:.3f}", flush=True)
    missing = [spec for spec in PANELS if spec not in found]
    if missing:
        msg = f"no stream sample fits the rules {missing}; raise --passes"
        raise mine.CheckFailedError(msg)
    return {
        "windows": [found[spec] for spec in PANELS],
        "share": np.concatenate(shares), "onset": np.concatenate(onsets), "per_pass": per_pass,
    }  # fmt: skip


def night_level_frames() -> dict[int, pl.DataFrame]:
    """Return each series' night level (% of capacity) from `NIGHT_LEVEL_START`, from the cleaned readings."""
    import e00422_prep as prep422  # ty: ignore[unresolved-import]
    import e00740_common as k740  # ty: ignore[unresolved-import]

    clean, capacity, sites = k740.cleaned_truth()
    first = int(
        (
            datetime.fromisoformat(NIGHT_LEVEL_START).replace(tzinfo=UTC).timestamp() * 1e6
            - prep422.GRID_START_US
        )
        // prep422.STEP_US
    )
    out: dict[int, pl.DataFrame] = {}
    for series, site in sites.items():
        values = clean[site][first:] * capacity[series]
        first_end = prep422.GRID_START_US + first * prep422.STEP_US
        day0, night = level.night_levels(
            readings=values, first_end_us=first_end, capacity=capacity[series]
        )
        dates = np.datetime64(day0, "D") + np.arange(len(night))
        out[series] = pl.DataFrame({"date": dates, "level": night * 100}).with_columns(
            level=pl.when(pl.col("level").is_nan()).then(None).otherwise(pl.col("level"))
        )
    return out


def onsets_frame() -> pl.DataFrame:
    """Return the detector's onsets from `checks/onsets.parquet`, or an empty frame."""
    path = mine.DATA_DIR / "checks" / "onsets.parquet"
    empty = pl.DataFrame(
        schema={"time_series_id": pl.Int32, "onset_date": pl.Date, "sign": pl.Int64}
    )
    if not path.exists():
        return empty
    frame = pl.read_parquet(path)
    return frame.select("time_series_id", "onset_date", "sign").unique() if frame.height else empty


def run(*, fold: str, passes: int, out: Path, device: str) -> None:
    """Draw the stream, check every window, and write the figures."""
    drawn = stream_samples(fold=fold, passes=passes, device=device)
    for window in drawn["windows"]:
        if not step_difference_is_exact(window=window):
            msg = f"a gallery window has a step before its onset or none after it: {window.spec} {step_difference_report(window=window)}"
            raise mine.CheckFailedError(msg)
    for i, chart in enumerate(gallery_charts(windows=drawn["windows"]), start=1):
        plots.save(chart=chart, out=out, name=f"gallery_steps_{i}")
    plots.save(
        chart=draws_chart(share=drawn["share"], onset=drawn["onset"], per_pass=drawn["per_pass"]),
        out=out, name="gallery_draws",
    )  # fmt: skip
    plots.save(
        chart=night_levels_chart(levels=night_level_frames(), onsets=onsets_frame()),
        out=out, name="gallery_night_levels",
    )  # fmt: skip


def main() -> None:
    """Parse the arguments and draw the gallery under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", default=mine.TIMING_FOLD)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = args.out or (mine.DATA_DIR / "figures" if mine.is_smoke() else plots.docs_dir())
    raise SystemExit(
        mine.run_guarded(
            phase="gallery",
            arm="-",
            main=lambda: run(fold=args.fold, passes=args.passes, out=out, device=args.device),
        )
    )


if __name__ == "__main__":
    main()
