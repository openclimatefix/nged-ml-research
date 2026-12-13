# ruff: noqa: DTZ001, E402 - experiment 778's tables hold naive UTC times; sys.path is set first
"""Tests of experiment 779's row builder on synthetic rows, its imports, and K1's forward pass.

The builder tests need no file and no torch. The forward and backward pass of every arm skips
where torch is missing, as in CI.
"""

import ast
import importlib
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00779_paths import add_to_sys_path

add_to_sys_path()

from e00778_settings import FRANCE
from e00778_tables import history_column_names
from e00779_settings import (
    FRANCE_779,
    HELD_WEEK_ANCHOR,
    HELD_WEEK_PERIOD,
    STEP_ENS,
    STEP_FINETUNE,
    plan_jobs,
)
from e00779_world import (
    LAG_BLOCK,
    Layout,
    OriginError,
    add_day_lag,
    add_day_mean_temperature,
    assert_known_at_origin,
    held_week,
    knot_count,
    knot_position,
    layout_for,
    select_rows,
)

CODE_DIR = Path(__file__).resolve().parent
ORIGIN = FRANCE.origin(name="08utc")
TARGET_DAY = date(2025, 1, 10)


def test_day_lag_is_the_newest_same_hour_value_ending_by_the_cutoff() -> None:
    """Each target hour's lag ends at or before the cutoff, and no later same-hour value does."""
    times = [datetime(2025, 1, 9, 23) + timedelta(hours=h) for h in range(24)]
    cutoff = datetime(2025, 1, 9, 6)
    frame = pl.DataFrame(
        {
            "series_id": ["FR"] * 24,
            "time": times,
            "measured_cutoff": [cutoff] * 24,
            "rescale_factor": [2.0] * 24,
        }
    )
    history = [datetime(2025, 1, 1) + timedelta(hours=h) for h in range(24 * 12)]
    values = pl.DataFrame(
        {"series_id": ["FR"] * len(history), "time": history, "value_mw": range(len(history))},
        schema_overrides={"value_mw": pl.Float64},
    )
    out = add_day_lag(frame=frame, values=values)
    assert out["day_lag_end"].null_count() == 0
    assert (out["day_lag_end"] <= cutoff).all()
    assert (out["day_lag_end"] + timedelta(days=1) > cutoff).all()
    lag_hours = (out["time"] - out["day_lag_time"]).dt.total_hours()
    assert (lag_hours % 24 == 0).all()
    assert out["day_lag_time"].n_unique() == 24
    np.testing.assert_allclose(out["day_lag_mw"].to_numpy(), 2 * out["day_lag_raw_mw"].to_numpy())


def test_day_mean_temperature_is_null_on_a_partial_or_gappy_day() -> None:
    """A full day gets its mean; a day with a missing hour or a null value gets null."""
    temperature = f"{FRANCE.history_variable}_mean"
    rows = []
    for day, hours in ((date(2025, 1, 1), 24), (date(2025, 1, 2), 23)):
        rows += [
            {"series_id": "FR", "local_date": day, "hours_in_day": 24, temperature: float(h)}
            for h in range(hours)
        ]
    rows += [
        {
            "series_id": "FR",
            "local_date": date(2025, 1, 3),
            "hours_in_day": 24,
            temperature: None if h == 5 else 1.0,
        }
        for h in range(24)
    ]
    out = add_day_mean_temperature(frame=pl.DataFrame(rows), country=FRANCE)
    by_day = (
        out.group_by("local_date").agg(pl.col("day_mean_temperature").first()).sort("local_date")
    )
    assert by_day["day_mean_temperature"].to_list() == [11.5, None, None]


def _rows(*, first: date, days: int) -> pl.DataFrame:
    """Return one national row per day, with a target and one feature column `f`."""
    dates = [first + timedelta(days=d) for d in range(days)]
    return pl.DataFrame(
        {
            "series_id": ["FR"] * days,
            "local_date": dates,
            "target_mw": [1.0] * days,
            "actual_filled": [False] * days,
            "f": [0.5] * days,
        }
    )


LAYOUT = Layout(weather=("f",), history=(), datetime=(), mixer=())


def test_fine_tune_rows_follow_the_window_embargo_half_life_and_half_weight() -> None:
    """The fine-tune keeps ages 7 to 730 days, halves ages 7 to 13, and decays by 90 days."""
    frame = _rows(first=date(2022, 1, 1), days=1277)
    train, held = select_rows(
        settings=FRANCE_779, frame=frame, step=STEP_FINETUNE, month="2025-07", layout=LAYOUT
    )
    rows = pl.concat([train, held])
    assert rows["age_days"].min() == 7
    assert rows["age_days"].max() == 730
    expected = 0.5 ** (rows["age_days"].to_numpy() / 90.0) * np.where(
        rows["age_days"].to_numpy() < 14, 0.5, 1.0
    )
    np.testing.assert_allclose(rows["weight"].to_numpy(), expected, rtol=1e-6)
    assert held["held"].all()
    assert not train["held"].any()


def test_ens_step_rows_have_flat_weights_and_a_3_day_embargo() -> None:
    """Step 1 keeps every day from the first ENS day to 3 days before the fold, weight 1."""
    frame = _rows(first=date(2020, 10, 1), days=1800)
    train, held = select_rows(
        settings=FRANCE_779, frame=frame, step=STEP_ENS, month="2025-07", layout=LAYOUT
    )
    rows = pl.concat([train, held])
    assert rows["local_date"].min() == FRANCE_779.ens_first_day
    assert rows["age_days"].min() == 3
    assert (rows["weight"] == 1.0).all()


def test_one_week_in_twelve_is_held_and_weeks_start_on_the_anchor_weekday() -> None:
    """Held days come in whole weeks, one week in `HELD_WEEK_PERIOD`."""
    dates = pl.DataFrame(
        {"d": [HELD_WEEK_ANCHOR + timedelta(days=d) for d in range(7 * HELD_WEEK_PERIOD * 4)]}
    )
    out = dates.with_columns(held=held_week(dates=pl.col("d")))
    assert out["held"].sum() == 7 * 4
    starts = out.filter(pl.col("held") & ~pl.col("held").shift(1).fill_null(value=False))
    assert (starts["d"].dt.weekday() == HELD_WEEK_ANCHOR.isoweekday()).all()


def test_knots_are_monthly_from_the_knot_start() -> None:
    """The fold's last knot sits on its first day; positions are fractional months."""
    assert knot_count(settings=FRANCE_779, month="2020-10") == 1
    assert knot_count(settings=FRANCE_779, month="2025-07") == 58
    times = pl.DataFrame({"t": [datetime(2020, 10, 1), datetime(2020, 11, 16)]})
    position = times.select(knot_position(settings=FRANCE_779, times=pl.col("t")))["t"].to_list()
    assert position == pytest.approx([0.0, 1.5])


def test_each_arm_changes_only_its_own_columns() -> None:
    """Every arm's layout differs from K1's in the columns the plan names, and nowhere else."""
    k1 = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="k1"), step=STEP_ENS)
    assert "day_min_temperature" in k1.history
    assert "day_max_temperature" in k1.history
    assert "doy_sin" in k1.datetime
    calendar = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="calendar"), step=STEP_ENS)
    assert set(k1.features) - set(calendar.features) == {"doy_sin", "doy_cos"}
    upper = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="no-925hpa"), step=STEP_ENS)
    assert set(k1.features) - set(upper.features) == set(FRANCE_779.upper_air_columns)
    no_history = layout_for(
        settings=FRANCE_779, arm=FRANCE_779.arm(name="no-history"), step=STEP_ENS
    )
    assert no_history.history == ()
    assert set(k1.features) - set(no_history.features) == set(k1.history)
    t_max = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="t-max"), step=STEP_ENS)
    assert set(k1.features) - set(t_max.features) == {"day_min_temperature"}
    t_mean = layout_for(settings=FRANCE_779, arm=FRANCE_779.arm(name="t-mean"), step=STEP_ENS)
    assert set(t_mean.features) ^ set(k1.features) == {
        "day_min_temperature",
        "day_max_temperature",
        "day_mean_temperature",
    }
    station = FRANCE_779.arm(name="station")
    layouts = [layout_for(settings=FRANCE_779, arm=station, step=step) for step in station.steps]
    assert layouts[0].weather == ("station_temperature_c", "station_dew_point_c")
    assert len({len(layout.weather) for layout in layouts}) == 1
    assert layouts[0].datetime == layouts[1].datetime == k1.datetime
    assert set(layouts[1].features) == set(k1.features)


def test_the_phases_plan_the_planned_chain_counts() -> None:
    """The screen, main, ablation, and extension phases hold 40, 120, 54, and 36 chains."""
    counts = {
        phase: len(plan_jobs(settings=FRANCE_779, phase=phase))
        for phase in ("screen", "main", "ablation", "extension")
    }
    assert counts == {"screen": 40, "main": 120, "ablation": 54, "extension": 36}


def _origin_row() -> dict[str, object]:
    """Return one ENS row at the 08:00 UTC origin that passes every origin rule."""
    run = datetime(2025, 1, 8)
    time = datetime(2025, 1, 10, 12)
    row: dict[str, object] = {
        "series_id": "FR",
        "time": time,
        "local_date": TARGET_DAY,
        "measured_cutoff": datetime(2025, 1, 9, 6),
        "day_lag_raw_mw": 1.0,
        "day_lag_end": datetime(2025, 1, 9, 6),
        "week_lag_raw_mw": 1.0,
        "week_lag_end": datetime(2025, 1, 3, 13),
        "rescale_factor": 1.0,
        "rescale_window_end": None,
        "tariff_colour_previous_day": 1,
        "tariff_known_at": datetime(2025, 1, 8, 10),
        "ens_init_time": run,
        "temperature_2m_mean": 3.0,
        "ens_lead_hours": int((time - run).total_seconds() // 3600),
        "history_newest_init": run,
        "day_lag_weather_init": datetime(2025, 1, 7),
        "week_lag_weather_init": datetime(2025, 1, 1),
    }
    row |= dict.fromkeys(history_column_names(settings=FRANCE), 1.0)
    return row


def _frame(row: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame([row], schema_overrides={"rescale_window_end": pl.Datetime("us")})


def test_a_row_known_at_the_origin_passes() -> None:
    """The valid row raises nothing."""
    assert_known_at_origin(
        settings=FRANCE_779, origin=ORIGIN, frame=_frame(_origin_row()), ens=True
    )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("ens_init_time", datetime(2025, 1, 9)),
        ("day_lag_end", datetime(2025, 1, 9, 7)),
        ("week_lag_end", None),
        ("history_newest_init", None),
        ("day_lag_weather_init", datetime(2025, 1, 9)),
        ("measured_cutoff", datetime(2025, 1, 9, 7)),
        ("tariff_known_at", datetime(2025, 1, 9, 9)),
        ("time", datetime(2025, 1, 9, 8)),
    ],
)
def test_a_row_read_after_the_origin_or_with_a_null_provenance_fails(
    column: str, value: datetime | None
) -> None:
    """Each corruption of the valid row raises `OriginError`."""
    row = _origin_row() | {column: value}
    if column == "time":
        row["ens_lead_hours"] = 24
    with pytest.raises(OriginError):
        assert_known_at_origin(settings=FRANCE_779, origin=ORIGIN, frame=_frame(row), ens=True)


def _imported_names(path: Path) -> list[tuple[str, str]]:
    """Return every (module, attribute) a script takes from another module, by `from` or alias."""
    tree = ast.parse(path.read_text())
    pairs: list[tuple[str, str]] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            pairs += [(node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and aliases[node.value.id].startswith("e00")
        ):
            pairs.append((aliases[node.value.id], node.attr))
    return pairs


def test_every_attribute_taken_from_an_imported_module_exists() -> None:
    """Every `from module import name` and every `alias.name` of an experiment module resolves."""
    try:
        importlib.import_module("torch")
        has_torch = True
    except ModuleNotFoundError:
        has_torch = False
    checked = 0
    for path in sorted(CODE_DIR.glob("e00779_*.py")):
        for module_name, attribute in _imported_names(path):
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if not has_torch and error.name == "torch":
                    continue
                raise
            assert hasattr(module, attribute), f"{path.name}: {module_name}.{attribute} is missing"
            checked += 1
    assert checked > 50


def _tiny_batch(
    *, layout: Layout, n_hours: int, n_knots: int, rows: int = 64
) -> tuple[Any, Any, Any]:
    """Return random inputs, targets, and series indices for one layout."""
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(rows, layout.n_features + len(LAG_BLOCK), generator=generator)
    lag = {name: layout.n_features + LAG_BLOCK.index(name) for name in LAG_BLOCK}
    x[:, lag["day_lag_index"]] = torch.randint(-1, n_hours, (rows,), generator=generator).float()
    x[:, lag["week_lag_index"]] = torch.randint(0, n_hours, (rows,), generator=generator).float()
    x[:, lag["knot_position"]] = torch.rand(rows, generator=generator) * (n_knots - 1)
    series = torch.randint(0, len(FRANCE.series_ids), (rows,), generator=generator)
    return x, torch.randn(rows, generator=generator), series


@pytest.mark.parametrize("arm_name", [arm.name for arm in FRANCE_779.arms])
def test_one_batch_forward_and_backward_per_arm(arm_name: str) -> None:
    """Every step of every arm runs one batch forward and backward with finite gradients."""
    torch = pytest.importorskip("torch")
    from e00779_model import FranceK1, Widths, mixture_nll

    arm = FRANCE_779.arm(name=arm_name)
    n_hours, n_knots = 48, 5
    last = layout_for(settings=FRANCE_779, arm=arm, step=arm.steps[-1])
    model = FranceK1(
        n_series=len(FRANCE.series_ids), n_knots=n_knots, widths=Widths.of(layout=last)
    )
    for index, step in enumerate(arm.steps):
        layout = layout_for(settings=FRANCE_779, arm=arm, step=step)
        model.table = torch.randn(len(FRANCE.series_ids), n_hours, len(layout.expected)).half()
        model.pretraining = step.rows == "station"
        model.use_widths(widths=Widths.of(layout=layout))
        x, z, series = _tiny_batch(layout=layout, n_hours=n_hours, n_knots=n_knots)
        model.zero_grad()
        loss = mixture_nll(out=model(x, series), z=z).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)
        if index == 0:
            model.freeze_old_knots()


def test_one_training_step_runs_on_cpu() -> None:
    """`train_step` runs one epoch of K1's first step and keeps a finite held-out loss."""
    torch = pytest.importorskip("torch")
    from e00779_model import FranceK1, Widths
    from e00779_train import Tensors, train_step

    arm = FRANCE_779.arm(name="k1")
    layout = layout_for(settings=FRANCE_779, arm=arm, step=STEP_ENS)
    model = FranceK1(n_series=len(FRANCE.series_ids), n_knots=5, widths=Widths.of(layout=layout))
    model.table = torch.randn(len(FRANCE.series_ids), 48, len(layout.expected)).half()
    data = {}
    for name in ("train", "val"):
        x, z, series = _tiny_batch(layout=layout, n_hours=48, n_knots=5)
        data[name] = Tensors(x=x, z=z, series=series, weight=torch.ones(len(x)))
    result = train_step(
        model=model, step=STEP_ENS, train=data["train"], val=data["val"], seed=0, max_epochs=1
    )
    assert result.epochs == 1
    assert np.isfinite(result.best_val)


def test_station_control_follows_k1s_three_step_recipe() -> None:
    """Every station step runs up to 60 epochs with patience 8; K1's own `FTh90d` is unchanged."""
    from e00779_settings import STEP_STATION_ENS, STEP_STATION_FINETUNE, STEP_STATION_PRETRAIN

    station = FRANCE_779.arm(name="station").steps
    assert station == (STEP_STATION_PRETRAIN, STEP_STATION_ENS, STEP_STATION_FINETUNE)
    assert [(step.max_epochs, step.patience) for step in station] == [(60, 8)] * 3
    assert STEP_STATION_FINETUNE.half_life_days == 90.0
    assert (STEP_ENS.max_epochs, STEP_ENS.patience) == (60, 6)
    assert (STEP_FINETUNE.max_epochs, STEP_FINETUNE.patience) == (40, 6)


def test_a_later_step_keeps_every_earlier_columns_scaling() -> None:
    """Columns standardised in pre-training keep their statistics; new columns are fitted."""
    from e00779_settings import STEP_STATION_ENS, STEP_STATION_PRETRAIN
    from e00779_world import step_standardiser

    arm = FRANCE_779.arm(name="station")
    pre = layout_for(settings=FRANCE_779, arm=arm, step=STEP_STATION_PRETRAIN)
    ens = layout_for(settings=FRANCE_779, arm=arm, step=STEP_STATION_ENS)
    generator = np.random.default_rng(0)
    columns = sorted(set(pre.features) | set(ens.features))
    train = pl.DataFrame({column: generator.normal(5.0, 2.0, 200) for column in columns})
    previous = {column: (float(index), 1.0 + index) for index, column in enumerate(pre.features)}
    out = step_standardiser(
        arm=arm, step=STEP_STATION_ENS, layout=ens, train=train, previous=previous
    )
    for column in pre.features:
        assert out[column] == previous[column]
    assert out["temperature_2m_mean"] == previous["station_temperature_c"]
    assert out["dew_point_temperature_2m_mean"] == previous["station_dew_point_c"]
    fitted = list(ens.mixer)
    assert all(out[column][0] == pytest.approx(5.0, abs=0.5) for column in fitted)


def _contrast(*, lower: float, upper: float, t_lower: float, t_upper: float) -> dict:
    return {
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": t_lower,
        "t_upper": t_upper,
    }


@pytest.mark.parametrize(
    ("c1", "plain", "expected"),
    [
        ((-3, -1, -3, -1), (-5, -2, -5, -2), "supported"),
        ((-3, -1, -3, 1), (-5, -2, -5, -2), "small gain"),
        ((-3, 1, -3, 1), (-5, -2, -5, 1), "inconclusive"),
        ((1, 3, 1, 3), (1, 3, 1, 3), "refuted"),
        ((1, 3, 1, 3), (1, 3, -1, 3), "inconclusive"),
    ],
)
def test_the_verdict_needs_the_t_interval_in_every_branch(
    c1: tuple[float, ...], plain: tuple[float, ...], expected: str
) -> None:
    """Each verdict holds only when the t interval agrees with the bootstrap interval."""
    from e00779_score import verdict

    keys = ("lower", "upper", "t_lower", "t_upper")
    result = verdict(
        c1=_contrast(**dict(zip(keys, c1, strict=True))),
        plain=_contrast(**dict(zip(keys, plain, strict=True))),
    )
    assert result == expected


def _ablation_rows() -> pl.DataFrame:
    """Return 40 winter days of hourly rows with falling temperatures."""
    rows = []
    for day in range(40):
        local_date = date(2025, 1, 6) + timedelta(days=day)
        rows += [
            {
                "local_date": local_date,
                "utc_hour": hour,
                "local_hour": (hour + 1) % 24,
                "daily_temperature_c": 10.0 - day * 0.5,
                "daily_short_wave": 50.0,
                "public_holiday": False,
                "bridge_day": False,
            }
            for hour in range(24)
        ]
    return pl.DataFrame(rows)


def test_midday_is_the_four_hours_from_10_to_14_utc() -> None:
    """Midday keeps the hours starting 10:00, 11:00, 12:00, and 13:00 UTC."""
    from e00779_score import midday_mask

    hours = pl.DataFrame({"utc_hour": list(range(24))})
    kept = hours.filter(midday_mask(settings=FRANCE_779))["utc_hour"].to_list()
    assert kept == [10, 11, 12, 13]


def test_the_ablation_scores_two_slices_at_all_hours_and_midday() -> None:
    """The ablation scopes are the ordinary winter weekdays and the coldest tenth of its days."""
    from e00779_score import ablation_scopes

    rows = _ablation_rows()
    scopes = ablation_scopes(settings=FRANCE_779, losses=rows)
    assert set(scopes) == {
        "ordinary_winter_weekdays_all_hours",
        "ordinary_winter_weekdays_midday",
        "coldest_tenth_of_days_all_hours",
        "coldest_tenth_of_days_midday",
    }
    coldest = rows.filter(scopes["coldest_tenth_of_days_all_hours"])
    assert coldest["local_date"].n_unique() in (4, 5)
    assert coldest["daily_temperature_c"].to_numpy().max() <= np.quantile(
        rows["daily_temperature_c"].to_numpy(), 0.15
    )
    midday = rows.filter(scopes["ordinary_winter_weekdays_midday"])
    assert sorted(midday["utc_hour"].unique().to_list()) == [10, 11, 12, 13]
    assert (midday["local_date"].dt.weekday() <= 5).all()


def test_the_launcher_reports_a_failure_before_the_stop_line_and_counts_cuda_context() -> None:
    """A failed chain sets the exit code even at the stop line; each worker loses 0.5 GB."""
    from e00779_gate import EXIT_CHAIN_FAILED, EXIT_STOP_LINE
    from e00779_launch import chain_memory_gb, launcher_exit_code

    assert launcher_exit_code(failed=1, stopped=True) == EXIT_CHAIN_FAILED
    assert launcher_exit_code(failed=0, stopped=True) == EXIT_STOP_LINE
    assert launcher_exit_code(failed=0, stopped=False) == 0
    assert chain_memory_gb(gpu_share_gb=12.0, workers=4) == pytest.approx(2.5)


def test_stale_staging_folders_are_removed(tmp_path: Path) -> None:
    """Every staging folder an interrupted chain left is removed before the chain restarts."""
    from e00779_gate import chain_dir, remove_stale_staging

    # PIDs above the kernel's maximum can never belong to a live process, unlike small PIDs, which
    # a CI container's own processes may hold.
    pid_max = int(Path("/proc/sys/kernel/pid_max").read_text())
    folder = chain_dir(root=tmp_path, arm="k1", month="2025-07", seed=0)
    folder.parent.mkdir(parents=True)
    for pid in (pid_max + 1, pid_max + 2):
        (folder.parent / f".s0.{pid}.tmp").mkdir()
    (folder.parent / f".s1.{pid_max + 3}.tmp").mkdir()
    assert remove_stale_staging(root=tmp_path, arm="k1", month="2025-07", seed=0) == 2
    assert [path.name for path in folder.parent.iterdir()] == [f".s1.{pid_max + 3}.tmp"]


def test_stopped_workers_are_terminated_logged_and_counted_as_failed(tmp_path: Path) -> None:
    """A worker running when the launcher stops is terminated, and its time is logged."""
    import subprocess

    from e00779_launch import Running, failures_since, stop_workers
    from e00779_settings import Job

    log_path = tmp_path / "time_log.jsonl"
    started = datetime.now(tz=UTC)
    process = subprocess.Popen(["sleep", "60"])
    running = [
        Running(
            job=Job(phase="screen", arm="k1", month="2025-07", seed=0),
            process=process,
            started=started,
            log_path=tmp_path / "chain.log",
        )
    ]
    assert stop_workers(running=running, log_path=log_path, phase="screen", device="cpu") == 1
    assert process.poll() is not None
    assert not running
    assert failures_since(log_path=log_path, since=started) == 1


def test_a_live_processs_staging_folder_is_kept(tmp_path: Path) -> None:
    """A staging folder whose process is alive survives; a dead process's folder is removed."""
    import os
    import subprocess

    from e00779_gate import chain_dir, remove_stale_staging

    finished = subprocess.Popen(["true"])
    finished.wait()
    folder = chain_dir(root=tmp_path, arm="k1", month="2025-07", seed=0)
    folder.parent.mkdir(parents=True)
    (folder.parent / f".s0.{os.getpid()}.tmp").mkdir()
    (folder.parent / f".s0.{finished.pid}.tmp").mkdir()
    assert remove_stale_staging(root=tmp_path, arm="k1", month="2025-07", seed=0) == 1
    assert [path.name for path in folder.parent.iterdir()] == [f".s0.{os.getpid()}.tmp"]


def test_a_worker_dies_when_its_launcher_is_killed(tmp_path: Path) -> None:
    """A worker started with `worker_preexec` ends when its launcher gets SIGKILL."""
    import os
    import signal
    import subprocess
    import time

    from e00779_paths import pythonpath

    pid_file = tmp_path / "worker.pid"
    script = (
        "import subprocess, sys, time\n"
        "from e00779_launch import worker_preexec\n"
        "p = subprocess.Popen(['sleep', '60'], preexec_fn=worker_preexec)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    launcher = subprocess.Popen(
        [sys.executable, "-c", script],
        env=os.environ | {"PYTHONPATH": pythonpath()},
    )
    deadline = time.monotonic() + 30
    while not pid_file.exists() or not pid_file.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.1)
    worker = int(pid_file.read_text())
    launcher.send_signal(signal.SIGKILL)
    launcher.wait()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            return
        # The orphaned `sleep` is reparented; a zombie still answers `os.kill`, so check its state.
        try:
            state = Path(f"/proc/{worker}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            state = "X"  # the process was reaped between the `os.kill` check and the read, or during it
        if state in ("Z", "X"):
            return
        time.sleep(0.1)
    pytest.fail("the worker outlived its killed launcher")
