"""Experiment 780: print every number the write-up quotes, and draw its figures.

The report reads only what `e00780_score.py` and the chains wrote: `scores/*.json`, the slice and
decile tables, `scores/rows.parquet`, and the chains' `losses.json` and `attention.npz`. It prints
the screen, the planned contrasts and the verdict, the ablation, each slice's metrics with the tails
(the CRPS labelled as approximated from the 11 quantiles), the error by temperature decile, and the
mean read-out weight and across-day attention by history age, whichever of those exist. It draws,
under `figures/`:

- `losses.svg`: each arm's training and held-out loss against the epoch, one panel per step, for
  the first screen month and seed 0 (the ablation arm: the first ablation month), with the kept
  epoch marked;
- `forecast_weeks.svg`: a winter week and a summer week of national demand against M's median and
  10% to 90% band, K1's median, and RTE's forecast, at the 08:00 UTC origin, seed 0;
- `attention_days.svg`: the target row's across-day attention in arm M's last block, averaged over
  the heads, over the 14 history rows and 25 hours, on a public holiday, a bridge day, and the
  coldest target day, seed 0;
- `readout_weights.svg`: arm M's mean read-out weight of each history age, by the target day's
  type, over every test month, seed 0;
- `error_by_hour_and_month.svg`: each system's MAE by local hour and by month.

With `--smoke` the report reads the smoke folder, so the figures show the held-out validation rows
of the smoke chains, and the forecast weeks fall back to the first held-out week, without K1 or
RTE. Run every SVG through `npx svgo@4 --multipass --precision=1 --final-newline` before committing
a copy.
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import numpy as np
import polars as pl
from e00779_gate import chain_dir
from e00779_score import national_rows
from e00780_gate import add_common_arguments, gate_or_smoke
from e00780_settings import N_COLUMNS, N_HISTORY, SETTINGS_BY_NAME, MsaSettings
from e00780_world import DAY_TYPE_BRIDGE, DAY_TYPE_HOLIDAY
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    BRAND_ORANGE_LIGHT,
    DATA_AMBER,
    DATA_BLUE,
    DATA_GREEN,
    DATA_PURPLE,
    DATA_SKY,
)
from studies.charts import CONTENT_WIDTH_PX

ARM_COLOURS: Final[dict[str, str]] = {
    "m": BRAND_ORANGE,
    "q": DATA_PURPLE,
    "p": DATA_SKY,
    "k": DATA_GREEN,
    "m-t-max": DATA_BLUE,
    "m-t-min": DATA_BLUE,
    "m-t-mean": DATA_BLUE,
    "m-no-doy": DATA_AMBER,
}
SYSTEM_COLOURS: Final[dict[str, str]] = {
    "m": BRAND_ORANGE,
    "k1": DATA_BLUE,
    "rte": DATA_SKY,
    "gk": DATA_GREEN,
}
SYSTEM_NAMES: Final[dict[str, str]] = {
    "m": "M (attention over 14 days)",
    "k1": "K1 (experiment 779)",
    "rte": "RTE day-ahead",
    "gk": "GAM with Kalman filter",
}
WEEK_SYSTEMS: Final[tuple[str, ...]] = ("m", "k1", "rte")
ACTUAL_NAME: Final[str] = "Measured demand"
BAND_NAME: Final[str] = "M 10% to 90%"
BAND_OPACITY: Final[float] = 0.35
CRPS_LABEL: Final[str] = (
    "crps_11q_mw: the CRPS approximated from 11 quantiles (twice the mean pinball loss), in MW."
)
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18, 24]
WEEK_DAYS: Final[int] = 7
PANEL_HEIGHT_PX: Final[int] = 180
WEEKDAY_NAMES: Final[tuple[str, ...]] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DAY_TYPE_NAMES: Final[dict[int, str]] = {
    **dict(enumerate(WEEKDAY_NAMES)),
    DAY_TYPE_HOLIDAY: "holiday",
    DAY_TYPE_BRIDGE: "bridge",
}
DAY_GROUPS: Final[dict[str, tuple[int, ...]]] = {
    "Tuesday to Friday": (1, 2, 3, 4),
    "Monday": (0,),
    "Saturday": (5,),
    "Sunday": (6,),
    "Public holiday or bridge day": (DAY_TYPE_HOLIDAY, DAY_TYPE_BRIDGE),
}
DAY_GROUP_COLOURS: Final[tuple[str, ...]] = (
    BRAND_ORANGE,
    DATA_BLUE,
    DATA_SKY,
    DATA_GREEN,
    DATA_PURPLE,
)
DAY_GROUP_SHAPES: Final[tuple[str, ...]] = ("circle", "square", "triangle-up", "diamond", "cross")
ATTENTION_ARM: Final[str] = "m"


def top_legend(**symbol: Any) -> alt.Legend:
    """Return an untitled legend above the plot, with the glyph settings given."""
    return alt.Legend(orient="top", labelLimit=0, title=None, **symbol)


def print_json(*, path: Path, title: str) -> dict | None:
    """Print a scores file under a title, and return it, or None if it is missing."""
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    print(f"\n== {title} ({path.name}) ==")
    print(json.dumps(payload, indent=1, default=str))
    return payload


def print_tables(*, scores: Path) -> None:
    """Print the slice metrics and the temperature deciles."""
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        for name in ("slices", "temperature_deciles"):
            path = scores / f"{name}.parquet"
            if path.exists():
                print(f"\n== {name} ==")
                if name == "slices":
                    print(CRPS_LABEL)
                print(pl.read_parquet(path))


def epoch_caps(*, root: Path) -> dict[str, int]:
    """Count the chains, and the training steps of each name, that stopped at the epoch cap.

    Args:
        root: The output folder holding `chains/`.

    Returns:
        `chains`, `chains_hitting_a_cap`, and one count of capped steps per step name.
    """
    counts: dict[str, int] = {"chains": 0, "chains_hitting_a_cap": 0}
    for path in sorted((root / "chains").glob("*/*/s*/summary.json")):
        capped = json.loads(path.read_text()).get("hit_epoch_cap", {})
        counts["chains"] += 1
        counts["chains_hitting_a_cap"] += int(any(capped.values()))
        for step, hit in capped.items():
            counts[f"capped_{step}"] = counts.get(f"capped_{step}", 0) + int(hit)
    return counts


def print_maes(*, final: dict | None) -> None:
    """Print K1's and M's MAE as the mean of the per-seed MAEs and as the seed-averaged median's."""
    if final is None:
        return
    print("\n== MAE two ways ==")
    for system, pair in final["maes"].items():
        print(
            f"{system}: mean of {pair['seeds']} per-seed MAEs "
            f"{pair['mean_of_seed_maes_mw']:.0f} MW;"
            f" seed-averaged median {pair['seed_averaged_median_mae_mw']:.0f} MW"
        )


def chain_months(*, settings: MsaSettings, smoke: bool) -> list[str]:
    """Return the months whose attention the figures read: the first screen month when smoking."""
    return [settings.country.screen_months[0]] if smoke else list(settings.country.dev_months)


def read_attention(*, root: Path, months: list[str], seed: int) -> dict[str, np.ndarray] | None:
    """Concatenate arm M's `attention.npz` over the months that have one, or return None.

    Args:
        root: The output folder.
        months: The test months.
        seed: The seed whose chains stored attention.

    Returns:
        Each array concatenated along the samples, or None when no chain stored attention.
    """
    parts: dict[str, list[np.ndarray]] = {}
    for month in months:
        path = chain_dir(root=root, arm=ATTENTION_ARM, month=month, seed=seed) / "attention.npz"
        if not path.exists():
            continue
        with np.load(path) as stored:
            for name in stored.files:
                if name != "row_kind":
                    parts.setdefault(name, []).append(stored[name])
    if not parts:
        return None
    return {name: np.concatenate(values) for name, values in parts.items()}


def last_block(*, attention: dict[str, np.ndarray]) -> np.ndarray:
    """Return the target row's across-day attention in the last block, mean of heads (N, 25, 15)."""
    names = sorted(name for name in attention if name.startswith("across_"))
    return attention[names[-1]].mean(axis=2)


def print_attention(*, attention: dict[str, np.ndarray]) -> None:
    """Print the mean read-out weight and the mean across-day attention of each history age."""
    exists = attention["token_exists"][:, None, :]
    alpha = attention["alpha"]
    weight = (alpha * exists).sum(axis=(0, 2)) / exists.sum(axis=(0, 2))
    print(f"\n== Arm M's read-out weights and attention, {len(alpha)} national samples ==")
    print("Mean read-out weight by row (age in recent draw):", np.round(weight, 3).tolist())
    across = [name for name in attention if name.startswith("across_")]
    if across:
        block = last_block(attention=attention)
        mean = (block * attention["token_exists"][:, :, None]).sum(axis=(0, 1))
        mean /= attention["token_exists"].sum()
        print("Mean across-day attention of the last block, target row first:")
        print(np.round(mean, 3).tolist())


def losses_chart(*, settings: MsaSettings, root: Path) -> alt.VConcatChart | None:
    """Return each arm's loss curves for seed 0 on one month, or None."""
    month = settings.country.screen_months[0]
    ablation_month = settings.base.ablation_months[0]
    records = []
    for arm in ARM_COLOURS:
        path = chain_dir(root=root, arm=arm, month=month, seed=0) / "losses.json"
        if not path.exists():
            path = chain_dir(root=root, arm=arm, month=ablation_month, seed=0) / "losses.json"
        if not path.exists():
            continue
        for step, entry in json.loads(path.read_text()).items():
            for epoch in entry["log"]:
                for kind, key in (("training", "train_loss"), ("held-out", "val_nll")):
                    records.append(
                        {
                            "arm": arm,
                            "step": step,
                            "epoch": int(epoch["epoch"]),
                            "kind": kind,
                            "loss": float(epoch[key]),
                            "kept": int(epoch["epoch"]) == entry["best_epoch"],
                        }
                    )
    if not records:
        return None
    frame = pl.DataFrame(records)
    arms = [arm for arm in ARM_COLOURS if arm in frame["arm"].unique().to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arms, range=[ARM_COLOURS[arm] for arm in arms]),
        legend=top_legend(symbolType="stroke"),
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=["training", "held-out"], range=[[1, 0], [5, 3]]),
        legend=top_legend(symbolType="stroke", symbolStrokeColor=BLACK_1, symbolStrokeWidth=2),
    )
    panels = []
    for step in ("ens", "finetune"):
        rows = frame.filter(pl.col("step") == step)
        if rows.is_empty():
            continue
        lines = alt.Chart(rows, mark=alt.MarkDef(type="line", strokeWidth=1.5, point=True)).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=colour,
            strokeDash=dash,
            detail="kind:N",
        )
        kept = alt.Chart(
            rows.filter(pl.col("kept") & (pl.col("kind") == "held-out")).with_columns(
                marker=pl.lit("kept epoch")
            ),
            mark=alt.MarkDef(type="point", filled=True, size=80),
        ).encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color("arm:N", scale=alt.Scale(domain=arms), legend=None),
            shape=alt.Shape(
                "marker:N",
                scale=alt.Scale(domain=["kept epoch"], range=["diamond"]),
                legend=top_legend(symbolFillColor=BLACK_1),
            ),
        )
        panels.append(
            alt.layer(lines, kept).properties(
                title=f"Step: {step}", width=CONTENT_WIDTH_PX - 90, height=PANEL_HEIGHT_PX
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="Training and held-out loss of each arm (smaller is better)",
            subtitle=[
                (
                    f"Test month {month} (an ablation arm without a {month} chain: "
                    f"{ablation_month}), seed 0. Training loss is the weighted loss;"
                ),
                (
                    "held-out loss is the unweighted negative log-likelihood of the held-out "
                    "weeks. The diamond marks the stored epoch."
                ),
            ],
            anchor="start",
        )
    )


def week_panel(*, rows: pl.DataFrame, start: date, label: str) -> alt.LayerChart | alt.FacetChart:
    """Return one week of measured demand against M's band and median, K1, and RTE."""
    week = rows.filter(
        pl.col("local_date").is_between(start, start + timedelta(days=WEEK_DAYS - 1))
    ).with_columns(gw=pl.col("q50") / 1000)
    present = [s for s in WEEK_SYSTEMS if s in week["system"].unique().to_list()]
    lines = week.filter(pl.col("system").is_in(present)).select(
        "time", "gw", name=pl.col("system").replace_strict(SYSTEM_NAMES)
    )
    actual = (
        week.filter(pl.col("system") == "m")
        .select("time", gw=pl.col("actual_mw") / 1000)
        .with_columns(name=pl.lit(ACTUAL_NAME))
    )
    names = [ACTUAL_NAME, *[SYSTEM_NAMES[s] for s in present]]
    colours = [BLACK_1, *[SYSTEM_COLOURS[s] for s in present]]
    band = alt.Chart(
        week.filter(pl.col("system") == "m").with_columns(
            low=pl.col("q10") / 1000, high=pl.col("q90") / 1000, band=pl.lit(BAND_NAME)
        ),
        mark=alt.MarkDef(type="area", opacity=BAND_OPACITY),
    ).encode(
        x="time:T",
        y="low:Q",
        y2="high:Q",
        fill=alt.Fill(
            "band:N",
            scale=alt.Scale(domain=[BAND_NAME], range=[BRAND_ORANGE_LIGHT]),
            legend=top_legend(symbolType="square", symbolOpacity=BAND_OPACITY),
        ),
    )
    line = alt.Chart(
        pl.concat([actual, lines], how="diagonal_relaxed"),
        mark=alt.MarkDef(type="line", strokeWidth=1.5),
    ).encode(
        x=alt.X("time:T", title="Time (UTC)"),
        y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=colours),
            legend=top_legend(symbolType="stroke"),
        ),
    )
    return alt.layer(band, line).properties(
        width=CONTENT_WIDTH_PX - 90,
        height=PANEL_HEIGHT_PX + 40,
        title=f"{label.capitalize()} week from {start}",
    )


def forecast_weeks_chart(*, settings: MsaSettings, rows: pl.DataFrame) -> alt.VConcatChart | None:
    """Return the winter and summer weeks of the forecast figure, or None.

    Args:
        settings: The run settings, whose country names the weeks.
        rows: The scored rows (`scores/rows.parquet`).

    Returns:
        One panel per week that the rows cover, or the first week of the rows when they cover none.
    """
    origin = settings.arm(name="m").origin
    rows = rows.filter(
        (pl.col("origin") == origin)
        & pl.col("seed").is_in([0, -1])
        & pl.col("system").is_in(list(WEEK_SYSTEMS))
    )
    if rows.is_empty():
        return None
    days = set(rows["local_date"].unique().to_list())
    weeks = [(label, day) for label, day in settings.country.figure_weeks if day in days]
    if not weeks:
        weeks = [("first held-out", min(days))]
    panels = [week_panel(rows=rows, start=day, label=label) for label, day in weeks]
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="French national demand and its day-ahead forecasts",
            subtitle=[
                (
                    "Forecasts made at 08:00 UTC the day before the target day; M and K1 seed 0. "
                    "The band is M's 10% to 90% quantiles."
                )
            ],
            anchor="start",
        )
    )


def chosen_days(
    *, attention: dict[str, np.ndarray], national: pl.DataFrame
) -> list[tuple[str, int]]:
    """Return the attention figure's days: a public holiday, a bridge day, and the coldest day.

    Args:
        attention: The output of `read_attention`.
        national: The output of `national_rows`, for the daily temperature.

    Returns:
        A label and a sample index for each day found.
    """
    dates = attention["target_date"].tolist()
    found: list[tuple[str, int]] = []
    for label, day_type in (("public holiday", DAY_TYPE_HOLIDAY), ("bridge day", DAY_TYPE_BRIDGE)):
        hits = np.nonzero(attention["day_type_top"] == day_type)[0]
        if hits.size:
            found.append((label, int(hits[0])))
    temperature = dict(
        national.group_by("local_date")
        .agg(pl.col("daily_temperature_c").first())
        .select(pl.col("local_date").cast(pl.String), "daily_temperature_c")
        .iter_rows()
    )
    known = [(temperature.get(day), k) for k, day in enumerate(dates)]
    known = [(value, k) for value, k in known if value is not None]
    if known:
        found.append(("coldest day", min(known)[1]))
    return found


def attention_chart(
    *, attention: dict[str, np.ndarray], national: pl.DataFrame
) -> alt.VConcatChart | None:
    """Return the target row's across-day attention on the chosen days, or None for arm K."""
    if not any(name.startswith("across_") for name in attention):
        return None
    block = last_block(attention=attention)
    panels = []
    for label, k in chosen_days(attention=attention, national=national):
        ages = attention["ages"][k]
        hist_types = attention["day_type_hist"][k]
        rows = ["target day"] + [
            f"age {age} ({DAY_TYPE_NAMES[int(kind)]})" if age >= 1 else f"row {r + 1}: absent"
            for r, (age, kind) in enumerate(zip(ages, hist_types, strict=True))
        ]
        exists = attention["token_exists"][k]
        records = [
            {"row": rows[r], "order": r, "hour": c, "weight": float(block[k, c, r])}
            for c in range(N_COLUMNS)
            if exists[c]
            for r in range(N_HISTORY + 1)
        ]
        target = attention["target_date"][k]
        kind = DAY_TYPE_NAMES[int(attention["day_type_top"][k])]
        panels.append(
            alt.Chart(pl.DataFrame(records), mark=alt.MarkDef(type="rect"))
            .encode(
                x=alt.X("hour:O", title="Local hour of the target day (column)"),
                y=alt.Y("row:N", title=None, sort=rows),
                color=alt.Color(
                    "weight:Q",
                    title="Attention weight",
                    scale=alt.Scale(range=["#FFFFFF", BRAND_ORANGE], domainMin=0),
                    legend=alt.Legend(orient="top", gradientLength=200),
                ),
            )
            .properties(
                title=f"{label.capitalize()}: {target} ({kind})",
                width=CONTENT_WIDTH_PX - 180,
                height=15 * (N_HISTORY + 1),
            )
        )
    if not panels:
        return None
    return alt.vconcat(
        *panels, resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent"))
    ).properties(
        title=alt.TitleParams(
            text="Where the target day's tokens look across the 14 history days",
            subtitle=[
                (
                    "Arm M, seed 0, last attention block, mean of the heads. Each column sums "
                    "to 1 over the target row and the history rows."
                )
            ],
            anchor="start",
        )
    )


def readout_chart(*, attention: dict[str, np.ndarray]) -> alt.Chart:
    """Return arm M's mean read-out weight of each history age, by the target day's type."""
    exists = attention["token_exists"][:, None, :]
    alpha = attention["alpha"]
    records = []
    for group, kinds in DAY_GROUPS.items():
        keep = np.isin(attention["day_type_top"], kinds)
        if not keep.any():
            continue
        weight = (alpha[keep] * exists[keep]).sum(axis=(0, 2)) / exists[keep].sum(axis=(0, 2))
        records += [
            {"group": group, "age": age, "weight": float(weight[age - 1]), "days": int(keep.sum())}
            for age in range(1, N_HISTORY + 1)
        ]
    frame = pl.DataFrame(records)
    groups = [g for g in DAY_GROUPS if g in frame["group"].unique().to_list()]
    colours = [DAY_GROUP_COLOURS[list(DAY_GROUPS).index(g)] for g in groups]
    shapes = [DAY_GROUP_SHAPES[list(DAY_GROUPS).index(g)] for g in groups]
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="line", point=True, strokeWidth=1.5))
        .encode(
            x=alt.X("age:O", title="History row: days before the target day"),
            y=alt.Y("weight:Q", title="Mean read-out weight"),
            color=alt.Color(
                "group:N", scale=alt.Scale(domain=groups, range=colours), legend=top_legend()
            ),
            shape=alt.Shape(
                "group:N", scale=alt.Scale(domain=groups, range=shapes), legend=top_legend()
            ),
        )
        .properties(
            width=CONTENT_WIDTH_PX - 90,
            height=PANEL_HEIGHT_PX + 40,
            title=alt.TitleParams(
                text="How much of each history day arm M's read-out copies, by target day type",
                subtitle=[
                    (
                        "Mean over the target day's hours of the weight the read-out puts on each "
                        "history row; the weights of one hour sum to 1. Seed 0."
                    )
                ],
                anchor="start",
            ),
        )
    )


def error_chart(*, rows: pl.DataFrame) -> alt.VConcatChart:
    """Return each system's MAE by local hour and by month."""
    systems = [s for s in SYSTEM_COLOURS if s in rows["system"].unique().to_list()]
    colour = alt.Color(
        "name:N",
        scale=alt.Scale(
            domain=[SYSTEM_NAMES[s] for s in systems], range=[SYSTEM_COLOURS[s] for s in systems]
        ),
        legend=top_legend(symbolType="stroke"),
    )
    kept = rows.filter(pl.col("system").is_in(systems))
    by_hour, by_month = (
        kept.group_by("system", key)
        .agg(mae_gw=pl.col("ae").mean() / 1000)
        .with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
        for key in ("local_hour", "month")
    )
    mark = alt.MarkDef(type="line", point=True)
    hour = alt.Chart(by_hour, mark=mark).encode(
        x=alt.X("local_hour:Q", title="Local hour", axis=alt.Axis(values=HOUR_TICKS)),
        y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
        color=colour,
    )
    month = alt.Chart(by_month, mark=mark).encode(
        x=alt.X("month:O", title="Target month"),
        y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
        color=colour,
    )
    size = {"width": CONTENT_WIDTH_PX - 90, "height": PANEL_HEIGHT_PX}
    return alt.vconcat(hour.properties(**size), month.properties(**size)).properties(
        title=alt.TitleParams(
            text="Mean absolute error of the median forecast by hour and by month",
            subtitle=["French national demand; M and K1 averaged over their seeds."],
            anchor="start",
        )
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    scores = root / "scores"
    for name, title in (
        ("screen", "Screen, interim"),
        ("controls", "Calendar control, interim"),
        ("final", "Planned contrasts"),
        ("verdict", "Verdict"),
        ("ablation", "Daily temperature ablation"),
        ("validation", "Validation rows (smoke)"),
    ):
        payload = print_json(path=scores / f"{name}.json", title=title)
        if name == "final":
            print_maes(final=payload)
    caps = epoch_caps(root=root)
    print(
        f"\n{caps['chains_hitting_a_cap']} of {caps['chains']} chains stopped at an epoch cap "
        f"in at least one step: {caps}"
    )
    print_tables(scores=scores)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    written = []
    losses = losses_chart(settings=settings, root=root)
    if losses is not None:
        losses.save(str(figures / "losses.svg"))
        written.append("losses.svg")
    rows_path = scores / "rows.parquet"
    if rows_path.exists():
        rows = pl.read_parquet(rows_path)
        weeks = forecast_weeks_chart(settings=settings, rows=rows)
        if weeks is not None:
            weeks.save(str(figures / "forecast_weeks.svg"))
            written.append("forecast_weeks.svg")
        error_chart(rows=rows).save(str(figures / "error_by_hour_and_month.svg"))
        written.append("error_by_hour_and_month.svg")
    attention = read_attention(
        root=root,
        months=chain_months(settings=settings, smoke=args.smoke),
        seed=settings.attention_seed,
    )
    if attention is not None:
        print_attention(attention=attention)
        national = national_rows(settings=settings.base, sealed=args.sealed)
        chart = attention_chart(attention=attention, national=national)
        if chart is not None:
            chart.save(str(figures / "attention_days.svg"))
            written.append("attention_days.svg")
        readout_chart(attention=attention).save(str(figures / "readout_weights.svg"))
        written.append("readout_weights.svg")
    print(f"\nWrote {written} to {figures}.")


if __name__ == "__main__":
    main()
