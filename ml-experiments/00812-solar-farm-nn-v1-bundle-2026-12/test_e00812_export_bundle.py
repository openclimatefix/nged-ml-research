"""Tests of experiment 812's bundle export on synthetic data (no real data, no fit).

The tests that need `torch` skip when it is not installed, as in CI. The tests that need the
read-only checkout of experiment 807 skip when `E00812_807_DIR` (or the default scratch checkout)
is absent.
"""

import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Final

import numpy as np
import polars as pl
import pytest

CODE_DIR: Final[Path] = Path(__file__).resolve().parent
CAP: Final[float] = 1.025
SCALE_MW: Final[float] = 6.0


def load_module(*, name: str) -> ModuleType:
    """Import a module of this folder by name."""
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def export() -> ModuleType:
    """Return the export module."""
    return load_module(name="e00812_export_bundle")


@pytest.fixture(scope="module")
def check() -> ModuleType:
    """Return the reference-check module."""
    return load_module(name="e00812_bundle_reference_check")


def need_807(*, export: ModuleType) -> None:
    """Skip the test when the pinned experiment 807 checkout is absent."""
    if export.pinned_807_folder() is None:
        pytest.skip("the pinned checkout of experiment 807 is absent")


def calibrator_section(*, export: ModuleType) -> dict:
    """Return the calibrator fields that the numpy forward pass reads."""
    return {
        "activation": "silu",
        "scale_range_log2": 3.0,
        "median_index": export.MEDIAN_INDEX,
        "offset_positions": export.OFFSET_POSITIONS,
        "quantile_cap": CAP,
    }


def test_constants_have_the_names_the_plan_fixes(export: ModuleType) -> None:
    """Check the 21 calibrator columns and the 13 quantile names."""
    assert len(export.CALIBRATOR_COLUMNS) == 21
    assert export.CALIBRATOR_COLUMNS[:3] == ["q50_frac", "off_q01", "off_q02"]
    assert export.CALIBRATOR_COLUMNS[11:13] == ["off_q98", "off_q99"]
    assert export.CALIBRATOR_COLUMNS[13:] == [
        "ghi_sd",
        "temp_sd",
        "wind_sd",
        "pl_sd",
        "lead_scaled",
        "elevation_deg",
        "doy_sin",
        "doy_cos",
    ]
    assert export.QUANTILE_COLUMNS[6] == "q50"
    assert len(export.QUANTILE_COLUMNS) == 13
    assert export.COMMON.COMPONENT_KIND == "solar_farm_nn_v1"
    assert export.COMMON.BUNDLE_NAME == "Solar farm neural net v1"


def test_column_names_agree_with_experiments_807_and_791(export: ModuleType) -> None:
    """Check the quantile names, levels, and the A2 columns against the experiments' own."""
    need_807(export=export)
    paths = export.load_module(name="e00807_common")
    assert list(paths.QUANTILES) == export.QUANTILE_COLUMNS
    assert list(paths.LEVELS) == export.LEVELS
    assert paths.MEDIAN_INDEX == export.MEDIAN_INDEX
    assert list(paths.OFFSET_POSITIONS) == export.OFFSET_POSITIONS
    assert list(paths.SPREAD_COLUMNS) == export.SPREAD_COLUMNS
    assert paths.MAX_LEAD_HOURS == export.COMMON.MAX_LEAD_HOURS
    assert len(export.load_module(name="e00791_common").COLUMNS) == 11


def test_every_attribute_taken_from_an_imported_module_exists(export: ModuleType) -> None:
    """Check each attribute in `REQUIRED_ATTRIBUTES`."""
    pytest.importorskip("torch")
    need_807(export=export)
    export.check_required_attributes()


def test_calibrator_features_match_experiment_807_feature_frame(
    export: ModuleType, check: ModuleType
) -> None:
    """Check the 21 inputs of 807's `feature_frame` against the reference check's formulas."""
    need_807(export=export)
    rng = np.random.default_rng(3)
    n = 40
    times = pl.datetime_range(
        datetime(2026, 6, 24, 12, 30, tzinfo=UTC),
        datetime(2026, 6, 25, 8, 0, tzinfo=UTC),
        "30m",
        eager=True,
    )[:n]
    day = pl.DataFrame(
        {
            "valid_time": times,
            "lead_hours": rng.uniform(12, 348, n),
            "elevation_deg": rng.uniform(0, 60, n),
            **{c: rng.uniform(0, 3, n) for c in export.SPREAD_COLUMNS},
        }
    )
    base = np.sort(rng.uniform(0, CAP, (n, 13)), axis=1)
    features = export.calibrator_feature_frame(day=day, base=base)
    assert features.columns == export.CALIBRATOR_COLUMNS
    section = {
        **calibrator_section(export=export),
        "offset_columns": export.OFFSET_COLUMNS,
        "input_columns": export.CALIBRATOR_COLUMNS,
    }
    mine = check.calibrator_features(
        base=base,
        spreads={c: day[c].to_numpy() for c in export.SPREAD_COLUMNS},
        lead_scaled=day["lead_hours"].to_numpy() / 348.0,
        elevation_deg=day["elevation_deg"].to_numpy(),
        doy=day["valid_time"].dt.ordinal_day().to_numpy() * (2.0 * np.pi / 366.0),
        section=section,
    )
    assert np.allclose(features.to_numpy(), mine, atol=1e-12)


def test_calibrator_numpy_forward_equals_the_torch_calibrator(
    export: ModuleType, check: ModuleType
) -> None:
    """Check the numpy calibrator against experiment 807's torch calibrator on random weights."""
    torch = pytest.importorskip("torch")
    need_807(export=export)
    module = export.load_module(name="e00807_calibrator")
    rng = np.random.default_rng(4)
    torch.manual_seed(4)
    model = module.Calibrator(n_inputs=21)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.4)
    model.eval()
    n = 300
    x = rng.normal(size=(n, 21)) * 2.0 + 0.5
    mean, std = rng.normal(size=21) * 0.1, rng.uniform(0.5, 2.0, 21)
    base = np.sort(rng.uniform(0.0, 1.0, (n, 13)), axis=1)
    fitted = module.Fitted(model=model, mean=mean, std=std)
    theirs, _, _ = module.predict(fitted=fitted, x=x, base=base, hi=np.full(n, CAP))
    arrays = export.layer_arrays(state=model.state_dict(), names=export.CALIBRATOR_LAYERS)
    z, mine = check.calibrator_quantiles(
        x=x,
        base=base,
        weights=arrays,
        standardiser={"mean": mean.tolist(), "std": std.tolist()},
        section=calibrator_section(export=export),
    )
    assert np.max(np.abs(mine - theirs)) < 1e-5
    standardised = module.standardise(x=x, mean=mean, std=std, spec=module.InputSpec())
    with torch.no_grad():
        assert np.max(np.abs(z - model(standardised).numpy())) < 1e-5
    assert (np.diff(mine, axis=1) >= 0).all()
    assert mine.min() >= 0.0
    assert mine.max() <= CAP


def test_a2_read_out_equals_experiment_785(export: ModuleType, check: ModuleType) -> None:
    """Check the numpy A2 forward pass and read-out against experiment 785's `read_out`."""
    torch = pytest.importorskip("torch")
    e785 = export.load_module(name="e00785_export_bundle")
    network = export.load_module(name="e00666_network")
    torch.manual_seed(5)
    model = network.MixtureHead(11)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.3)
    model.eval()
    x_std = np.random.default_rng(5).normal(size=(120, 11))
    _, theirs = e785.read_out(model=model, x_std=x_std, levels=export.LEVELS)
    arrays = export.layer_arrays(state=model.state_dict(), names=export.A2_LAYERS)
    raw = check.forward(x=x_std, weights=arrays, activation="gelu")
    parts = check.mixture(raw=raw, log_std_clamp=export.LOG_STD_CLAMP)
    mine = check.offsets(
        parts=parts,
        levels=export.LEVELS,
        steps=export.BISECTION_STEPS,
        half_width=export.BISECTION_HALF_WIDTH,
    )
    # The numpy and the torch float32 read-outs differ by up to 2.2e-5, so 2.5e-5 is the bound here.
    assert np.max(np.abs(mine - theirs)) < 2.5e-5


def test_cap_then_sort_and_the_seed_mean_cap(export: ModuleType) -> None:
    """Check that quantiles are clipped to [0, cap] and sorted, and capped again after the mean."""
    rows = np.array([[1.2, -0.1, 0.5, 1.1], [0.2, 0.1, 0.3, 0.0]])
    out = export.cap_and_sort(quantiles=rows, cap=CAP)
    assert out.tolist() == [[0.0, 0.5, 1.025, 1.025], [0.0, 0.1, 0.2, 0.3]]
    seeds = [np.array([[0.0, 1.0, 1.2]]), np.array([[0.0, 1.1, 1.3]])]
    assert export.serve_calibrated(per_seed=seeds, cap=CAP).tolist() == [[0.0, 1.025, 1.025]]


def test_climatology_is_clipped_sorted_and_zero_at_night(export: ModuleType) -> None:
    """Check `finish_climatology` clips to cap x scale, sorts, and zeroes the night rows."""
    values = np.array([[9.0, 2.0, 1.0, 100.0], [3.0, 2.0, 1.0, 4.0]])
    out = export.finish_climatology(
        values_mw=values, scale=SCALE_MW, cap=CAP, daylight=np.array([True, False])
    )
    assert out[0].tolist() == pytest.approx([1.0, 2.0, 6.15, 6.15])
    assert out[1].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_a2_input_frame_is_null_at_night_and_standardised(export: ModuleType) -> None:
    """Check the `weather_to_power_inputs` fixture frame."""
    table = pl.DataFrame(
        {
            "time": [datetime(2026, 6, 24, h, tzinfo=UTC) for h in (3, 12)],
            "lead_hours": [3.0, 12.0],
            "daylight": [False, True],
            **{c: [1.0, 3.0] for c in export.load_module(name="e00791_common").COLUMNS},
            **{c: [0.5, 0.7] for c in export.SPREAD_COLUMNS},
        }
    )
    columns = list(export.load_module(name="e00791_common").COLUMNS)
    frame = export.farm_frame(table=table, time_series_id=7, columns=columns)
    assert frame["ghi_mean"].to_list() == [None, 3.0]
    assert frame["ghi_sd"].to_list() == [None, 0.7]
    inputs = export.a2_input_frame(
        frame=frame, columns=columns, mean=np.full(11, 2.0), std=np.full(11, 4.0)
    )
    assert inputs["std__ghi_mean"].to_list() == [None, 0.25]
    assert inputs["raw__ghi_mean"].to_list() == [None, 3.0]


def test_manifest_has_the_fields_the_plan_names(export: ModuleType, tmp_path: Path) -> None:
    """Check the manifest's fields, values, and hashes."""
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_text("{}")
    manifest = export.build_manifest(
        origins=[{"name": "clear_summer"}],
        checks={"ok": True},
        git={"commit": "abc", "experiment_807_checkout_commit": export.PINNED_807_COMMIT},
        versions={"python": "3.14"},
        last="2026-12-13T23:30:00Z",
        built=datetime(2026, 12, 15, 8, 0, tzinfo=UTC),
        partial=tmp_path,
    )
    assert manifest["bundle_format_version"] == "2"
    assert manifest["model_release"] == 0
    assert manifest["refit_month"] == "2026-12"
    assert manifest["refit_time_utc"] == "2026-11-30T00:00:00Z"
    assert manifest["training_cutoff_utc"] == "2026-11-30T00:00:00Z"
    assert manifest["built_utc"] == "2026-12-15T08:00:00Z"
    assert manifest["quantile_cap"] == CAP
    assert manifest["seeds"]["weather_to_power"] == list(range(310, 320))
    assert manifest["seeds"]["calibrator"] == [8070, 8071, 8072, 8073, 8074]
    assert manifest["last_observed"] == "2026-12-13T23:30:00Z"
    assert manifest["component_kind"] == "solar_farm_nn_v1"
    assert len(manifest["pinned_production_package_commit"]) == 40
    assert manifest["training_cutoff_rule"] == export.TRAINING_CUTOFF_RULE
    assert "archive of each month's 13-level A2 forecasts" in manifest["training_cutoff_rule"]
    assert manifest["research_git"]["commit"] == "abc"
    assert "research_commit" not in manifest
    assert manifest["stage_training_cutoff_utc"] == {
        "weather_to_power": "2026-11-30T00:00:00Z",
        "calibrator": "2026-11-30T00:00:00Z",
    }
    assert manifest["calibrator_training_months"][0] == "2024-10"
    assert manifest["calibrator_training_months"][-1] == "2026-11"
    assert len(manifest["calibrator_training_months"]) == 26
    component = manifest["components"]["solar_farm_nn_v1"]
    assert component["kind"] == "solar_farm_nn_v1"
    assert component["stages"]["weather_to_power"]["seeds"] == list(range(310, 320))
    assert component["stages"]["calibrator"]["seeds"] == [8070, 8071, 8072, 8073, 8074]
    assert component["stages"]["calibrator"]["training_cutoff_utc"] == "2026-11-30T00:00:00Z"
    assert manifest["shared_files"] == {"config": "config.json", "farms": "farms.json"}
    assert "sha256" in manifest
    assert list(manifest["sha256"]) == ["a/x.json"]
    assert not [k for k in manifest if "holiday" in k]
    json.dumps(manifest)


def test_export_refuses_a_non_empty_target(
    export: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that `prepare_target` refuses a non-empty bundle folder and prepares a free one."""
    monkeypatch.setattr(export.COMMON, "DATA_DIR", tmp_path)
    monkeypatch.setattr(export.COMMON, "BUNDLE_DIR", tmp_path / "bundle")
    target, partial = export.prepare_target()
    assert partial.exists()
    assert partial.name == "bundle.partial"
    partial.rmdir()
    target.mkdir()
    (target / "file").write_text("x")
    with pytest.raises(FileExistsError):
        export.prepare_target()


def test_export_refuses_a_path_outside_the_data_folder(
    export: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that `prepare_target` and `build_climatology` refuse paths outside `DATA_DIR`."""
    inside, outside = tmp_path / "inside", tmp_path / "outside"
    inside.mkdir()
    monkeypatch.setattr(export.COMMON, "DATA_DIR", inside)
    monkeypatch.setattr(export.COMMON, "BUNDLE_DIR", outside / "bundle")
    with pytest.raises(ValueError, match="refusing to write outside"):
        export.prepare_target()
    monkeypatch.setattr(export.COMMON, "CLIMATOLOGY_DIR", outside / "climatology")
    with pytest.raises(ValueError, match="refusing to write outside"):
        export.build_climatology(farms=[{"time_series_id": 1, "site": "x"}])


def test_the_default_paths_stay_under_the_data_folder(export: ModuleType) -> None:
    """Check that the default paths are under experiment 812's data folder."""
    data = export.COMMON.DATA_DIR
    assert export.A2_MODEL_DIR.is_relative_to(data)
    assert export.CALIBRATOR_MODEL_DIR.is_relative_to(data)
    assert export.COMMON.BUNDLE_DIR.is_relative_to(data)
    assert export.COMMON.CLIMATOLOGY_DIR.is_relative_to(data)
    assert export.a2_model_path(seed=310).name == "solar_PLP_A2_2026-12-01_seed310.pt"
    assert export.calibrator_model_path(index=0).name == "seed=8070.pt"


def test_readme_states_the_required_sentences(export: ModuleType) -> None:
    """Check that the README carries each statement the plan requires."""
    text = " ".join(export.readme_text(built_utc="2026-12-15T08:00:00Z").split())
    assert "2026-12-15T08:00:00Z" in text
    for phrase in (
        "ERA5T",
        "1 to 2 days late",
        "about 5 days late",
        "about 6 days after the month's end",
        "horizon filter",
        "exact-zero readings",
        "production's continuous integration",
        "archive of each past month's 13-level A2 forecasts",
        "p1",
        "q01",
    ):
        assert phrase in text, phrase


def test_stage_config_states_the_calibrator_architecture(export: ModuleType) -> None:
    """Check `config.json`'s calibrator section and the sun-position section."""
    pytest.importorskip("torch")
    need_807(export=export)
    section = export.stage_config_calibrator()
    assert section["hidden_layers"] == [32, 32]
    assert section["activation"] == "silu"
    assert section["n_outputs"] == 12
    assert section["scale_range_log2"] == 3.0
    assert section["median_copied"] is True
    assert section["order"] == "sort then clip"
    assert section["input_dtype"] == "float32"
    assert section["input_columns"] == export.CALIBRATOR_COLUMNS
    assert section["climatology_fallback"]["columns"][0] == "p1"
    config = export.config_content()
    assert config["shared"]["sun_position"]["spa"]["temperature_c"] == 12.0
    assert list(config["components"]) == ["solar_farm_nn_v1"]
    assert set(config["components"]["solar_farm_nn_v1"]) == {"weather_to_power", "calibrator"}


def test_labels_and_levels_follow_production(export: ModuleType) -> None:
    """Check the fixture labels and the contract's column names."""
    assert export.QUANTILE_LABELS[:3] == ["p1", "p2", "p5"]
    assert export.QUANTILE_LABELS[6] == "p50"
    assert export.CONTRACT_COLUMNS[0] == "power_fcst_p1"
    assert export.CONTRACT_COLUMNS[-1] == "power_fcst_p99"
    assert "mixture_quantiles" in export.REQUIRED_ATTRIBUTES["e00666_network"]


def test_quantile_fixture_holds_each_seed_and_the_mean(export: ModuleType) -> None:
    """Check the wide `seed<N>__p*`, raw output, and `mean__p*` columns."""
    keys = pl.DataFrame({"time_series_id": [1, 1], "valid_time": [1, 2]})
    quantiles = np.tile(np.linspace(0.0, 1.0, 13), (2, 1))
    frame = export.quantile_fixture(
        keys=keys,
        per_seed={310: (np.ones((2, 9)), quantiles), 311: (np.ones((2, 9)), quantiles)},
        mean=quantiles,
        raw_prefix="raw",
    )
    assert "seed310__p1" in frame.columns
    assert "seed311__raw8" in frame.columns
    assert frame["mean__p99"].to_list() == [1.0, 1.0]
    assert len([c for c in frame.columns if c.startswith("mean__")]) == 13


def test_calibrator_training_months(export: ModuleType) -> None:
    """Check the list of calibrator forecast months, 2024-10 to 2026-11."""
    months = export.calibrator_training_months()
    assert months[:4] == ["2024-10", "2024-11", "2024-12", "2025-01"]
    assert months[-2:] == ["2026-10", "2026-11"]


def test_config_follows_the_names_production_reads(export: ModuleType) -> None:
    """Check the config keys that production's loader reads."""
    pytest.importorskip("torch")
    need_807(export=export)
    config = export.config_content()
    shared = config["shared"]
    assert shared["lead_hours"]["min_exclusive"] == 12.0
    assert shared["lead_hours"]["max_inclusive"] == 347.5
    assert shared["sun_position"]["offset_minutes"] == -15.0
    assert shared["sun_position"]["spa"] == {
        "temperature_c": 12.0,
        "delta_t_s": 67.0,
        "atmospheric_refraction_deg": 0.5667,
    }
    assert shared["daylight"]["max_apparent_zenith_deg"] == 90.0
    assert shared["physics_lite"]["clip"] == [0.0, 1.0]
    assert shared["magnus"]["a"] == 17.625
    stages = config["components"]["solar_farm_nn_v1"]
    w2p, cal = stages["weather_to_power"], stages["calibrator"]
    assert w2p["pl_mean_dtype"] == "float32"
    assert w2p["input_std_floor"] == 1e-6
    assert w2p["mixture_components"] == 3
    assert w2p["bisection_range"] == 2.0
    assert w2p["log_std_clamp"] == [-6.0, 1.0]
    assert cal["shift"] is False
    assert cal["lead_divisor_hours"] == 348.0
    assert cal["day_of_year_divisor"] == 366.0
    assert cal["scale_range_log2"] == 3.0
    assert cal["quantile_levels"] == export.LEVELS


def test_solar_position_agrees_with_pvlib_and_raises_when_it_does_not(
    export: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the sun-position comparison at fixture half-hours, and that it fails loudly."""
    pytest.importorskip("pvlib")
    alt2pres = importlib.import_module("pvlib.atmosphere").alt2pres
    farm = {
        "latitude": 52.0,
        "longitude": -1.5,
        "altitude_m": 100.0,
        "pressure_pa": float(alt2pres(100.0)),
    }
    times = [datetime(2026, 6, 24, h, 30, tzinfo=UTC) for h in range(4, 20)]
    result = export.compare_solar_position(farms=[farm], valid_times=times)
    assert result["status"] == "compared"
    assert result["largest_deg"] <= export.SUN_TOLERANCE_DEG
    with pytest.raises(RuntimeError, match="no fixture half-hours"):
        export.compare_solar_position(farms=[farm], valid_times=[])
    monkeypatch.setattr(export, "SUN_TOLERANCE_DEG", 0.0)
    with pytest.raises(RuntimeError, match="differs"):
        export.compare_solar_position(farms=[farm], valid_times=times)


def test_farm_labels_are_private_stable_and_not_derived_from_ids(
    export: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check `farm_label_map` against a stored order inside a scratch data folder."""
    monkeypatch.setattr(export.COMMON, "DATA_DIR", tmp_path)
    farms = [{"time_series_id": i} for i in (3, 7, 9, 12, 15, 20)]
    path = tmp_path / "scores" / "farm_label_order.json"
    first = export.farm_label_map(farms=farms, path=path)
    assert export.farm_label_map(farms=farms, path=path) == first
    assert sorted(first.values()) == [f"Farm {i}" for i in range(1, 7)]
    assert sorted(json.loads(path.read_text())["order"]) == [3, 7, 9, 12, 15, 20]


def test_weight_file_stems_equal_the_manifest_seeds_for_both_stages(
    export: ModuleType, tmp_path: Path
) -> None:
    """Check that `weights/seed<N>.npz` is named by the seeds that the manifest lists."""
    one_layer = {short: np.zeros((2, 2)) for short in export.ARRAY_NAMES}
    layers = {"weather_to_power": export.A2_LAYERS, "calibrator": export.CALIBRATOR_LAYERS}
    seeds = {
        "weather_to_power": dict.fromkeys(export.COMMON.A2_SEEDS, one_layer),
        "calibrator": dict.fromkeys(export.calibrator_paths(), one_layer),
    }
    for stage, arrays_by_seed in seeds.items():
        export.write_weights(
            folder=tmp_path / stage, arrays_by_seed=arrays_by_seed, layer_names=layers[stage]
        )
    (tmp_path / "x.json").write_text("{}")
    manifest = export.build_manifest(
        origins=[],
        checks={},
        git={"commit": "abc", "experiment_807_checkout_commit": export.PINNED_807_COMMIT},
        versions={},
        last="2026-12-13T23:30:00Z",
        built=datetime(2026, 12, 15, 8, 0, tzinfo=UTC),
        partial=tmp_path,
    )
    for stage in ("weather_to_power", "calibrator"):
        stems = sorted(
            int(f.stem.removeprefix("seed")) for f in (tmp_path / stage / "weights").glob("*.npz")
        )
        component = manifest["components"][export.COMMON.COMPONENT_KIND]
        assert stems == sorted(component["stages"][stage]["seeds"])
    assert sorted(export.calibrator_paths()) == [8070, 8071, 8072, 8073, 8074]


def test_farm_frame_nulls_every_input_where_the_model_did_not_run(export: ModuleType) -> None:
    """Check that night, over-lead, and non-finite rows are null in every input column."""
    columns = list(export.load_module(name="e00791_common").COLUMNS)
    table = pl.DataFrame(
        {
            "time": [datetime(2026, 6, 24, 12 + h, tzinfo=UTC) for h in range(5)],
            "lead_hours": [20.0, 21.0, 22.0, 347.5, 348.0],
            "daylight": [True, False, True, True, True],
            **{c: [1.0, 1.0, float("nan"), 1.0, 1.0] for c in columns},
            **{c: [0.5] * 5 for c in export.SPREAD_COLUMNS if c not in columns},
        }
    )
    frame = export.farm_frame(table=table, time_series_id=7, columns=columns)
    assert frame["model_ran"].to_list() == [True, False, False, True, False]
    for column in (*columns, *export.SPREAD_COLUMNS):
        assert frame[column].is_null().to_list() == [False, True, True, False, True]


def test_config_records_the_fixture_null_convention(export: ModuleType) -> None:
    """Check that `config.json` states the null mask and that the inputs are masked."""
    pytest.importorskip("torch")
    need_807(export=export)
    fixtures = export.config_content()["shared"]["fixtures"]
    assert fixtures["inputs_unmasked"] is False
    assert "null exactly on the rows where the model did not run" in fixtures["null_mask"]
    assert "## Fixture null convention" in export.readme_text(built_utc="x")


def test_readme_and_constants_record_both_experiment_807_commits(export: ModuleType) -> None:
    """Check that the README names the pinned commit, the main merge commit, and the statement."""
    text = " ".join(export.readme_text(built_utc="2026-12-15T08:00:00Z").split())
    assert export.PINNED_807_COMMIT[:9] == "cb90043ba"
    assert export.MAIN_807_MERGE_COMMIT == "ffa3ab014"
    assert " ".join(export.EXPERIMENT_807_STATEMENT.split()) in text
    assert "only in docstrings and one test string" in text
    assert "AST-identical" in text


def test_readme_states_the_comparison_rule_for_quantiles(export: ModuleType) -> None:
    """Check that the README states the hard bound, the share, the listing, and the counts."""
    text = " ".join(export.readme_text(built_utc="x").split())
    assert "## Comparison rule for quantiles" in text
    assert "ill-conditioned" not in text
    for phrase in (
        "within 5e-4 of `power_scale_mw` on every row",
        "within 2e-5 on at least 95% of the daylight rows where the model ran",
        "each column and each origin separately",
        "the 20 largest gaps",
        "`export_checks` (`reference_check`, `rows_above_2e5_by_origin`)",
    ):
        assert phrase in text, phrase


def test_run_reference_check_stores_the_rows_above_2e_5_summary(
    export: ModuleType, tmp_path: Path
) -> None:
    """Check that the export stores the script's summary line under `rows_above_2e5_by_origin`."""
    summary = {"origin=2026-06-24": {"rows_above_total": 2, "entries": [{"gap": 3e-5}]}}
    (tmp_path / "reference_check.py").write_text(
        "import json\n"
        f"print({export.SUMMARY_PREFIX!r} + json.dumps({summary!r}))\n"
        "print(json.dumps({'origin=2026-06-24': {'contract_fraction_of_power_scale': 1e-6}}))\n"
        "print('reference check passed')\n"
    )
    result = export.run_reference_check(partial=tmp_path)
    assert result["passed"] is True
    assert result["rows_above_2e5_by_origin"] == summary
    assert "ill_conditioned_quantiles_by_origin" not in result


def test_the_summary_prefix_is_the_same_in_the_export_and_the_reference_check(
    export: ModuleType,
) -> None:
    """Check that the export parses the exact prefix that the shipped check prints."""
    module = importlib.import_module("e00812_bundle_reference_check")
    assert export.SUMMARY_PREFIX == module.SUMMARY_PREFIX
