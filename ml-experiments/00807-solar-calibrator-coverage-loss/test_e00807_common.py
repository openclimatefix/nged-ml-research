"""Tests of experiment 807's constants, arm table, and guards."""

import pytest

pytest.importorskip("polars")

import e00807_common as paths


def test_levels() -> None:
    """The 13 delivery levels share 7 levels with the 11 stored ones; the median is index 6."""
    assert len(paths.LEVELS) == 13
    assert paths.SHARED_LEVELS == (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99)
    assert paths.MEDIAN_INDEX == 6
    assert paths.LEVELS[paths.MEDIAN_INDEX] == 0.5
    assert len(paths.OFFSET_POSITIONS) == paths.N_SCALED == 12
    assert paths.QUANTILES[paths.Q05_INDEX] == "q05"
    assert paths.QUANTILES[paths.Q95_INDEX] == "q95"
    assert len(paths.UNION_LEVELS) == 17


def test_planned_fits_and_exit_codes() -> None:
    """The plan's 745 fits and four distinct exit codes."""
    assert sum(paths.PLANNED_FITS.values()) == 745
    codes = {
        paths.FAILURE_EXIT_CODE,
        paths.REVIEW_EXIT_CODE,
        paths.BUDGET_EXIT_CODE,
        paths.GPU_GUARD_EXIT_CODE,
    }
    assert len(codes) == 4
    assert paths.CPU_HOURS_STOP == 5.0
    assert paths.CPU_HOURS_WARN == 4.0


def test_blocks() -> None:
    """Y has 14 months, Z the first 6, and Y minus Z 8."""
    assert len(paths.Y_MONTHS) == 14
    assert paths.Y_MONTHS[:6] == paths.Z_MONTHS
    assert len(paths.YZ_MONTHS) == 8
    assert len(paths.FOLD_MONTHS) == 15
    assert len(paths.ALL_REFITS) == 26


def test_clip_upper() -> None:
    """The primary clip is 1.025 times new_mw; the sensitivities are new_mw and capacity."""
    assert paths.clip_upper(name="prod", new_mw=10.0, cap_mw=12.0) == pytest.approx(10.25)
    assert paths.clip_upper(name="nm", new_mw=10.0, cap_mw=12.0) == 10.0
    assert paths.clip_upper(name="cap", new_mw=10.0, cap_mw=12.0) == 12.0


def test_arm_table() -> None:
    """Seed counts and folds of the arms."""
    assert paths.ARMS["Cmed"].seeds == 5
    assert paths.ARMS["VcovNM"].seeds == 3
    assert paths.ARMS["Cmed806clip"].clip == "nm"
    assert paths.ARMS["Cmed806clip"].months == paths.CLIP_FOLDS
    assert all(paths.ARMS[a].seeds == 3 for a in paths.SELECTION_ARMS)
    assert paths.ARMS["VtccP"].cloud == "perm"


def test_assert_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A redirecting variable of an earlier experiment is refused."""
    for name in ("E00795_DATA_DIR", "E00796_DATA_DIR", "E00792_DATA_DIR", "E00795_SMOKE"):
        monkeypatch.delenv(name, raising=False)
    paths.assert_environment()
    monkeypatch.setenv("E00796_DATA_DIR", "/nowhere")
    with pytest.raises(RuntimeError, match="E00796_DATA_DIR"):
        paths.assert_environment()


def test_no_absolute_home_paths() -> None:
    """No script of this experiment names a path under a home folder."""
    for path in paths.CODE_DIR.glob("*"):
        if path.suffix in (".py", ".sh", ".md"):
            text = path.read_text()
            marker = "/ho" + "me/" + "jack"
            assert marker not in text, path.name
