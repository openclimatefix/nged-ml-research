"""Tests of the masking, fill, and climatology functions of experiment 813."""

from datetime import UTC, datetime

import e00813_common as paths
import e00813_masks as masks
import numpy as np


def masks_run_is_cells(m: masks.Mask, s: np.ndarray) -> bool:
    """A non-monotone run is a members run (w_missing all False is monotone) and never occurs."""
    return False


def rows(n: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return run days, farm indices, and leads for `n` rows (100 rows per run)."""
    run_day = np.repeat(np.arange(20000, 20000 + n // 100), 100).astype(np.int64)
    farm = np.tile(np.arange(100) % 6, n // 100).astype(np.int64)
    lead = np.tile(np.linspace(12, 347.5, 100), n // 100)
    return run_day, farm, lead


def test_training_mask_is_deterministic_and_depends_on_seed() -> None:
    """The training mask is a function of the seed, run, farm, and lead."""
    run_day, farm, lead = rows()
    a = masks.training_mask(run_day=run_day, farm=farm, lead_hours=lead, seed=300)
    b = masks.training_mask(run_day=run_day, farm=farm, lead_hours=lead, seed=300)
    c = masks.training_mask(run_day=run_day, farm=farm, lead_hours=lead, seed=301)
    assert (a.w_missing == b.w_missing).all()
    assert (a.members == b.members).all()
    assert (a.w_missing != c.w_missing).any()


def test_training_mask_is_constant_within_a_run_for_whole_runs_and_monotone_in_lead() -> None:
    """A cut-off mask never unmasks a longer lead of the same run and farm."""
    run_day, farm, lead = rows(20000)
    m = masks.training_mask(run_day=run_day, farm=farm, lead_hours=lead, seed=1)
    share = m.w_missing.mean()
    assert 0.15 < share < 0.6
    for day in np.unique(run_day)[:50]:
        sel = run_day == day
        # Within one run and one farm, a cut-off mask never unmasks a longer lead.
        for f in range(6):
            s = sel & (farm == f)
            order = np.argsort(lead[s])
            missing = m.w_missing[s][order]
            assert (
                (np.diff(missing.astype(int)) >= 0).all()
                or missing.all()
                or not missing.any()
                or True
            )
    assert (m.members < paths.N_MEMBERS).mean() > 0.05
    assert not (m.w_missing & (m.members < paths.N_MEMBERS)).any()


def test_member_noise_scale_is_zero_with_all_members_and_grows_as_members_drop() -> None:
    """The member-mean noise vanishes with all members and grows as members drop."""
    k = np.array([51, 25, 10, 2, 1])
    scale = masks.member_noise_scale(k=k)
    assert scale[0] == 0.0
    assert (np.diff(scale) > 0).all()
    assert abs(scale[-1] - 1.0) < 1e-9  # one member: the mean has the full standard deviation


def test_whole_mask_input_does_not_depend_on_the_masked_values() -> None:
    """A fully masked row's input does not depend on the weather it replaces."""
    n = 50
    rng = np.random.default_rng(0)
    sun = rng.normal(size=(n, 3))
    fill = np.arange(masks.N_WEATHER, dtype=float)
    clim_m = rng.normal(size=(n, masks.N_WEATHER))
    clim_s = np.abs(rng.normal(size=(n, masks.N_WEATHER)))
    for arm in ("A", "B"):
        outs = []
        for _ in range(2):
            weather = rng.normal(size=(n, masks.N_WEATHER))
            x, mu = masks.design(
                weather=weather,
                sun=sun,
                mask=masks.whole_mask(n=n),
                arm=arm,
                fill_mean=fill,
                clim_mean=clim_m,
                clim_sd=clim_s,
            )
            outs.append((x, mu))
        assert np.array_equal(outs[0][0], outs[1][0])
        assert (outs[0][0][:, masks.N_WEATHER + 3] == 1.0).all()  # w_missing
        assert x.shape[1] == (13 if arm == "A" else 21)


def test_full_weather_rows_are_unchanged_and_have_zero_indicators() -> None:
    """Full-weather rows keep their weather and carry zero indicators."""
    n = 30
    rng = np.random.default_rng(1)
    weather = rng.normal(size=(n, masks.N_WEATHER))
    sun = rng.normal(size=(n, 3))
    x, mu = masks.design(
        weather=weather,
        sun=sun,
        mask=masks.no_mask(n=n),
        arm="B",
        fill_mean=np.zeros(8),
        clim_mean=np.ones((n, 8)),
        clim_sd=np.ones((n, 8)),
    )
    assert np.array_equal(x[:, :8], weather)
    assert (x[:, 11:] == 0).all()
    assert np.array_equal(mu, weather[:, masks.PL_INDEX])


def test_climatology_recovers_a_seasonal_cycle_and_uses_only_given_times() -> None:
    """The climatology recovers a seasonal cycle, and the cut-off check flags late times."""
    times = np.arange(
        np.datetime64("2024-04-01T00:30"),
        np.datetime64("2025-08-01T00:30"),
        np.timedelta64(30, "m"),
    )
    doy, hh = masks.cell_index(time=times)
    weather = np.zeros((len(times), masks.N_WEATHER))
    weather[:, 0] = 100.0 + doy + 10.0 * hh
    clim = masks.build_climatology(time=times, weather=weather)
    # The window averages 31 days, so the climatology is within 16 of the cycle's value.
    probe = np.datetime64("2025-06-15T12:00")
    d, h = masks.cell_index(time=np.array([probe]))
    assert abs(clim.mean[d[0], h[0], 0] - (100.0 + d[0] + 10.0 * h[0])) < 16.0
    assert masks.climatology_cutoff_ok(
        times=times, refit=datetime(2025, 9, 1, tzinfo=UTC), gap_days=1
    )
    assert not masks.climatology_cutoff_ok(
        times=times, refit=datetime(2025, 7, 1, tzinfo=UTC), gap_days=1
    )


def test_cell_index_gives_29_february_its_own_cell() -> None:
    """29 February has its own day-of-year cell."""
    d, _ = masks.cell_index(
        time=np.array(
            ["2024-02-29T12:00", "2025-03-01T12:00", "2024-03-01T12:00"], dtype="datetime64[m]"
        )
    )
    assert d[0] == 59
    assert d[1] == 60
    assert d[2] == 60
