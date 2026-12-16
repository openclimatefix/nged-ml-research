"""Per-row statistics, block contrasts, the trailing rescaling, and descriptive tables of 807.

- **Per-row statistics** (`arm_statistics`) are in points of the farm's stored effective capacity
  and
  read the levels a table holds (7 shared, 11 stored, or 13 delivery levels). The primary clip is
  1.025 times `new_mw`; `_nm` columns use 1.0 times `new_mw` (experiment 806's clip) and `_cap` the
  stored effective capacity.
- **Contrasts** subclass experiment 795's `Contrasts` with this experiment's statistics and RNG
  seed.
- **V-trail** applies experiment 796's rule for A2S (the factor of each lead-day band and side,
  found
  on a trailing window of whole 12:00 UTC days that ends 24 hours before the origin) to a table at
  any
  level set, and `trail_tables` reproduces A2S on A2's 11-level tables.
"""

import re
from datetime import datetime
from typing import Any, Final

import e00788_decompose as e788
import e00795_score as e795
import e00796_arms as arms796
import e00796_common as paths796
import e00807_common as paths
import numpy as np
import polars as pl

KEYS: Final[list[str]] = paths.KEYS
STATS: Final[tuple[str, ...]] = (
    "err",
    "abs",
    "crps",
    "crps7",
    "crps7_nm",
    "q01",
    "q05",
    "q95",
    "q99",
    "above99",
    "gap",
    "inside90",
    "inside90_nm",
    "inside90_cap",
    "below05",
    "width",
)
ARM_STATS: Final[tuple[tuple[str, str], ...]] = (
    ("B", "bias"),
    ("MAE", "abs"),
    ("CRPS", "crps"),
    ("CRPS7", "crps7"),
    ("CRPS7_nm_clip", "crps7_nm"),
    ("E", "err"),
    ("q01", "q01"),
    ("q05", "q05"),
    ("q95", "q95"),
    ("q99", "q99"),
    ("share_above_q99", "above99"),
    ("inside90", "inside90"),
    ("inside90_nm_clip", "inside90_nm"),
    ("inside90_cap_clip", "inside90_cap"),
    ("below05", "below05"),
    ("width", "width"),
)
QUANTILE_COLUMN: Final[re.Pattern[str]] = re.compile(r"q\d\d")
HALF_HOUR_SECONDS: Final[int] = 1800


def levels_of(*, columns: list[str]) -> dict[str, float]:
    """Return the quantile columns of a table and their levels."""
    return {c: int(c[1:]) / 100.0 for c in columns if QUANTILE_COLUMN.fullmatch(c)}


def pinball(*, y: pl.Expr, q_pts: pl.Expr, level: float) -> pl.Expr:
    """Return the pinball loss of one quantile level, in points of capacity."""
    return pl.max_horizontal(level * (y - q_pts), (level - 1.0) * (y - q_pts))


def upper_of(*, clip: str) -> pl.Expr:
    """Return the upper clip of a clip name, in MW, as an expression."""
    if clip == "prod":
        return paths.CLIP_FACTOR * pl.col("new_mw")
    if clip == "nm":
        return pl.col("new_mw")
    return pl.col("cap_mw")


def clipped(*, name: str, clip: str) -> pl.Expr:
    """Return a quantile column clipped to the upper bound of `clip`, in points of capacity."""
    return 100.0 * pl.min_horizontal(pl.col(name), upper_of(clip=clip)) / pl.col("cap_mw")


def arm_statistics(*, rows: pl.DataFrame, served: pl.DataFrame) -> pl.DataFrame:
    """Return the per-row statistics of one arm joined on `rows`' keys.

    Args:
        rows: The scored rows (keys, `cap_mw`, `actual`).
        served: The arm's table (keys, `new_mw`, `mean_mw`, and its quantile columns).

    Returns:
        The keys and the `STATS` columns.

    Raises:
        ValueError: If the arm lacks a scored row.
    """
    joined = rows.select(*KEYS, "cap_mw", "actual").join(
        served, on=KEYS, how="left", validate="1:1"
    )
    if joined["q50"].null_count():
        msg = f"an arm lacks {joined['q50'].null_count()} of the scored rows"
        raise ValueError(msg)
    levels = levels_of(columns=served.columns)
    y = 100.0 * pl.col("actual")
    own = [pinball(y=y, q_pts=clipped(name=q, clip="prod"), level=v) for q, v in levels.items()]
    shared = [
        pinball(y=y, q_pts=clipped(name=q, clip="prod"), level=v)
        for q, v in levels.items()
        if v in paths.SHARED_LEVELS
    ]
    shared_nm = [
        pinball(y=y, q_pts=clipped(name=q, clip="nm"), level=v)
        for q, v in levels.items()
        if v in paths.SHARED_LEVELS
    ]
    pins = {q: pinball(y=y, q_pts=clipped(name=q, clip="prod"), level=levels[q]) for q in levels}

    def inside(clip: str) -> pl.Expr:
        low, high = clipped(name="q05", clip=clip), clipped(name="q95", clip=clip)
        return ((low <= y) & (y <= high)).cast(pl.Float64) * 100.0

    return joined.select(
        *KEYS,
        err=clipped(name="q50", clip="prod") - y,
        gap=100.0
        * (pl.min_horizontal("q50", upper_of(clip="prod")) - pl.col("mean_mw"))
        / pl.col("cap_mw"),
        crps=2.0 * pl.mean_horizontal(*own),
        crps7=2.0 * pl.mean_horizontal(*shared),
        crps7_nm=2.0 * pl.mean_horizontal(*shared_nm),
        q01=pins["q01"],
        q05=pins["q05"],
        q95=pins["q95"],
        q99=pins["q99"],
        above99=(y > clipped(name="q99", clip="prod")).cast(pl.Float64) * 100.0,
        inside90=inside("prod"),
        inside90_nm=inside("nm"),
        inside90_cap=inside("cap"),
        below05=(y < clipped(name="q05", clip="prod")).cast(pl.Float64) * 100.0,
        width=clipped(name="q95", clip="prod") - clipped(name="q05", clip="prod"),
    ).with_columns(abs=pl.col("err").abs())


def add_statistics(
    *, rows: pl.DataFrame, tables: dict[str, dict[datetime, pl.DataFrame]], months: list[Any]
) -> pl.DataFrame:
    """Join every arm's per-row statistics, named `<stat>_<arm>`, onto the rows."""
    for arm, per_refit in tables.items():
        frames = [
            arm_statistics(
                rows=rows.filter(pl.col("month_start") == month),
                served=per_refit[paths.month_start(month=month)],
            )
            for month in months
        ]
        stats = pl.concat(frames).select(*KEYS, *STATS)
        rows = rows.join(
            stats.rename({s: f"{s}_{arm}" for s in STATS}), on=KEYS, how="left", validate="1:1"
        )
    return rows


class Contrasts807(e795.Contrasts):
    """Experiment 795's block statistics and contrasts with this experiment's statistics."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics, with RNG seed 807."""
        setattr(e788, "RNG_SEED", paths.RNG_SEED)  # noqa: B010 - the attribute is Final for `ty`
        setattr(e788, "RESAMPLES", paths.RESAMPLES)  # noqa: B010
        self.columns = [f"{s}_{a}" for a in arms for s in STATS]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(e795.INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}
        assert e788.RNG_SEED == paths.RNG_SEED == 807


def contrast(
    *, stats: Contrasts807, x: str, ref: str, months: tuple[Any, ...], level: float, stat: str
) -> dict[str, Any]:
    """Return the facts of `stat(x) - stat(ref)` over `months`; empty when no month is scored."""
    pos = stats.pos(months=months)
    if not pos:
        return {}
    return stats.facts(fn=stats.diff(x, ref, stat, pos), level=level)


def arm_table(
    *, stats: Contrasts807, arms: tuple[str, ...], blocks: dict[str, tuple[Any, ...]]
) -> dict[str, Any]:
    """Return each arm's statistics over each block, with 95% intervals."""
    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {}
        for name, months in blocks.items():
            pos = stats.pos(months=months)
            if not pos:
                continue
            out[arm][name] = {
                label: stats.facts(
                    fn=lambda a, arm=arm, stat=stat, pos=pos: stats.stat(a, arm, stat, pos),
                    level=paths.DESCRIPTIVE_LEVEL,
                )
                for label, stat in ARM_STATS
            }
    return out


def month_means(*, rows: pl.DataFrame, arm: str, stat: str, months: tuple[Any, ...]) -> float:
    """Return the equal-weight mean over `months` of the monthly means of one statistic."""
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    monthly = sub.group_by("month_start").agg(v=pl.col(f"{stat}_{arm}").mean())
    return float(monthly.select(pl.col("v").mean()).item())


def farm_leave_out(
    *, rows: pl.DataFrame, arm: str, ref: str, months: tuple[Any, ...]
) -> dict[str, list[float]]:
    """Return inside90 and the CRPS contrast over `months` with each farm left out in turn.

    The values are sorted and carry no farm identifier, so none traces to a metered farm.
    """
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    inside: list[float] = []
    inside_nm: list[float] = []
    crps: list[float] = []
    for farm in sorted(sub["time_series_id"].unique().to_list()):
        kept = sub.filter(pl.col("time_series_id") != farm)
        monthly = kept.group_by("month_start").agg(
            i=pl.col(f"inside90_{arm}").mean(),
            n=pl.col(f"inside90_nm_{arm}").mean(),
            h=(pl.col(f"crps_{arm}") - pl.col(f"crps_{ref}")).mean(),
        )
        if monthly.height:
            inside.append(float(monthly.select(pl.col("i").mean()).item()))
            inside_nm.append(float(monthly.select(pl.col("n").mean()).item()))
            crps.append(float(monthly.select(pl.col("h").mean()).item()))
    return {
        "inside90_ranked": sorted(inside),
        "inside90_nm_ranked": sorted(inside_nm),
        "crps_minus_ref_ranked": sorted(crps),
    }


# ---------------------------------------------------------------------------------------------
# V-trail: experiment 796's trailing rescaling at any level set.
# ---------------------------------------------------------------------------------------------


def side_loss_levels(
    *, rows: pl.DataFrame, names: tuple[str, ...], scale: float, clip_factor: float
) -> np.ndarray:
    """Return each row's summed pinball loss of the quantiles `names` rescaled by `scale`.

    The rescaled quantile is `q50 + scale * (q - q50)`, clipped to 0 and `clip_factor` times the
    row's `new_mw`; the loss is in points of the farm's effective capacity.
    """
    q50 = rows["q50"].to_numpy()[:, None]
    offsets = rows.select(names).to_numpy() - q50
    new_mw = rows["new_mw"].to_numpy()[:, None]
    cap = rows["cap_mw"].to_numpy()[:, None]
    levels = np.array([int(q[1:]) / 100.0 for q in names])
    forecast = 100.0 * np.clip(q50 + scale * offsets, 0.0, clip_factor * new_mw) / cap
    error = rows["y"].to_numpy()[:, None] - forecast
    return np.maximum(levels * error, (levels - 1.0) * error).sum(axis=1)


def trail_cubes(
    *,
    rows: pl.DataFrame,
    low_names: tuple[str, ...],
    high_names: tuple[str, ...],
    clip_factor: float,
) -> arms796.Cubes:
    """Sum every row's pinball loss at every grid value by (valid day, band) and side."""
    valid_day = rows["valid_day"].to_numpy()
    first = int(valid_day.min())
    n_days = int(valid_day.max()) - first + 1
    group = (valid_day - first) * paths796.N_BANDS + rows["band"].to_numpy()
    size = n_days * paths796.N_BANDS
    count = np.bincount(group, minlength=size).reshape(n_days, paths796.N_BANDS)
    loss = {}
    for side, names in (("lo", low_names), ("hi", high_names)):
        cube = np.zeros((n_days, paths796.N_BANDS, len(paths796.GRID)))
        for g, scale in enumerate(paths796.GRID):
            per_row = side_loss_levels(rows=rows, names=names, scale=scale, clip_factor=clip_factor)
            cube[:, :, g] = np.bincount(group, weights=per_row, minlength=size).reshape(
                n_days, paths796.N_BANDS
            )
        loss[side] = cube
    return arms796.Cubes(first_day=first, loss=loss, count=count)


def split_names(*, names: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the quantile names below the median and above it."""
    low = tuple(q for q in names if int(q[1:]) < 50)
    high = tuple(q for q in names if int(q[1:]) > 50)
    return low, high


def trail_rescale(
    *, table: pl.DataFrame, scales: pl.DataFrame, names: tuple[str, ...], clip_factor: float
) -> pl.DataFrame:
    """Return `table` with each run's and band's offsets from q50 multiplied by its factors.

    The median and the mixture mean are unchanged; the quantiles are clipped to 0 and
    `clip_factor` times `new_mw` and then sorted.

    Args:
        table: A reference or arm table with the quantile columns, `q50`, and `new_mw`.
        scales: The lower and upper factors per run day and lead band.
        names: The quantile column names.
        clip_factor: The multiple of `new_mw` at which the quantiles are clipped.

    Returns:
        The table with the offsets from q50 rescaled.

    Raises:
        ValueError: If a row has no factor, or the median changed.
    """
    low, _ = split_names(names=names)
    joined = table.with_columns(
        init_day=arms796.days_since_epoch(column="init_time"),
        band=arms796.lead_band(
            lead_minutes=(pl.col("time") - pl.col("init_time")).dt.total_minutes()
        ),
    ).join(
        scales.select("init_day", "band", "s_lo", "s_hi"),
        on=["init_day", "band"],
        how="left",
        validate="m:1",
    )
    if joined["s_lo"].null_count():
        msg = "a stored run has no scaling factor"
        raise ValueError(msg)
    q50 = joined["q50"].to_numpy()
    upper = clip_factor * joined["new_mw"].to_numpy()
    values = np.empty((joined.height, len(names)))
    for i, name in enumerate(names):
        if name == "q50":
            values[:, i] = np.minimum(q50, upper)
            continue
        factor = joined["s_lo" if name in low else "s_hi"].to_numpy()
        values[:, i] = np.clip(q50 + factor * (joined[name].to_numpy() - q50), 0.0, upper)
    values = np.sort(values, axis=1)
    if not np.array_equal(values[:, names.index("q50")], np.minimum(q50, upper)):
        msg = "the median changed during rescaling"
        raise ValueError(msg)
    return joined.select(*KEYS, "new_mw", "mean_mw").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(names)}
    )


def trail_tables(
    *,
    tables: dict[datetime, pl.DataFrame],
    names: tuple[str, ...],
    clip_factor: float,
    first_fold: Any = None,
) -> tuple[dict[datetime, pl.DataFrame], pl.DataFrame]:
    """Return experiment 796's trailing rescaling of every table, and the factors.

    Args:
        tables: The seed-averaged tables of one arm by refit.
        names: The arm's quantile names (11 stored or 13 delivery levels).
        clip_factor: The upper clip in units of `new_mw` (1.0 reproduces A2S; 1.025 is primary).
        first_fold: The first origin month (a date), whose runs take factor 1 because the arm has
            no earlier forecasts; None for none.

    Returns:
        The rescaled tables by refit and the factors of every (run day, band).
    """
    rows = arms796.daylight_rows(tables=list(tables.values()))
    low, high = split_names(names=names)
    cubes = trail_cubes(rows=rows, low_names=low, high_names=high, clip_factor=clip_factor)
    run_days = sorted(
        {
            int(d)
            for t in tables.values()
            for d in t.select(arms796.days_since_epoch(column="init_time").alias("d"))["d"]
            .unique()
            .to_list()
        }
    )
    scales = arms796.factors(cubes=cubes, run_days=run_days)
    if first_fold is not None:
        first_days = {
            int(d)
            for d in tables[paths.month_start(month=first_fold)]
            .select(arms796.days_since_epoch(column="init_time").alias("d"))["d"]
            .unique()
            .to_list()
        }
        scales = scales.with_columns(
            s_lo=pl.when(pl.col("init_day").is_in(list(first_days)))
            .then(1.0)
            .otherwise(pl.col("s_lo")),
            s_hi=pl.when(pl.col("init_day").is_in(list(first_days)))
            .then(1.0)
            .otherwise(pl.col("s_hi")),
        )
    return (
        {
            r: trail_rescale(table=t, scales=scales, names=names, clip_factor=clip_factor)
            for r, t in tables.items()
        },
        scales,
    )


# ---------------------------------------------------------------------------------------------
# Descriptive tables.
# ---------------------------------------------------------------------------------------------


def band_expression() -> pl.Expr:
    """Return an expression naming the sun-elevation band of a row (0-5, 5-15, 15-30, >30)."""
    elevation = pl.col("elevation_deg")
    return (
        pl.when(elevation < paths.ELEVATION_BANDS[0][1])
        .then(pl.lit(paths.BAND_LABELS[0]))
        .when(elevation < paths.ELEVATION_BANDS[1][1])
        .then(pl.lit(paths.BAND_LABELS[1]))
        .when(elevation < paths.ELEVATION_BANDS[2][1])
        .then(pl.lit(paths.BAND_LABELS[2]))
        .otherwise(pl.lit(paths.BAND_LABELS[3]))
    )


def band_table(
    *, rows: pl.DataFrame, arms: tuple[str, ...]
) -> dict[str, dict[str, dict[str, float]]]:
    """Return, for every arm and sun-elevation band, the rows and the scores of that band.

    Args:
        rows: The scored rows with `elevation_deg`, `actual`, and the columns `<stat>_<arm>` that
            `add_statistics` adds.
        arms: The arms (references and candidates) to report.

    Returns:
        By arm and band label: `rows`, `CRPS` (points of capacity), `inside90` (percent),
        `share_above_q99` (percent), `bias` (points of capacity), and `share_zero` (percent of the
        band's rows with exactly zero observed power).
    """
    banded = rows.with_columns(band=band_expression())
    out: dict[str, dict[str, dict[str, float]]] = {}
    for arm in arms:
        out[arm] = {}
        for label in paths.BAND_LABELS:
            sub = banded.filter(pl.col("band") == label)
            if sub.height == 0:
                out[arm][label] = {"rows": 0.0}
                continue
            row = sub.select(
                rows=pl.len().cast(pl.Float64),
                CRPS=pl.col(f"crps_{arm}").mean(),
                inside90=pl.col(f"inside90_{arm}").mean(),
                share_above_q99=pl.col(f"above99_{arm}").mean(),
                bias=pl.col(f"err_{arm}").mean(),
                share_zero=(pl.col("actual") == 0.0).mean() * 100.0,
            ).row(0, named=True)
            out[arm][label] = {k: float(v) for k, v in row.items()}
    return out


def missing_share(*, rows: pl.DataFrame, table: pl.DataFrame) -> float:
    """Return the share of `rows`' keys that `table` lacks."""
    present = table.select(*KEYS).unique()
    lacking = rows.select(*KEYS).join(present, on=KEYS, how="anti").height
    return lacking / max(rows.height, 1)


def clip_binding(*, table: pl.DataFrame) -> dict[str, int]:
    """Return how many rows' median sits at the 1.025 clip, and how many exceed `new_mw`."""
    at_clip = (pl.col("q50") >= paths.CLIP_FACTOR * pl.col("new_mw") * (1.0 - 1e-12)).sum()
    above = (pl.col("q50") > pl.col("new_mw")).sum()
    row = table.select(at_clip=at_clip, above_new_mw=above, rows=pl.len()).row(0, named=True)
    return {k: int(v) for k, v in row.items()}
