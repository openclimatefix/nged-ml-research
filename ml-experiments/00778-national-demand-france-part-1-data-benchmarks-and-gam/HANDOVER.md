# Experiment 778 handover

**State (2026-12-11, 19:20 UTC):** the fixes from the second code review are applied and
smoke-tested under `.claude/scratch/e00778_smoke3/`. The ENS download runs as the user systemd
service `e00778-fetch-ens`. The real fits are on hold until two conditions hold: the positive
control passes, and the fixed code is re-reviewed. The manager has approved up to 6 CPU-hours for
the 48 fits: cores 0 to 7, at most 4 processes, an 8 GB cap on each, and single-threaded BLAS.

## Fixes from the second code review (commit d878219f6)

- **Item 1, training window and ENS read.** Each scored GAM row and each climatology row carries
  `train_features_end`; the checks require it at or before `measured_cutoff` and at or before
  `training_end_limit`. `ens_init_time` is now the newest init of the ENS rows the temperature
  path matched, checked against the permitted run and, through `ens_available_at`, the origin.
  `check_gam_frame` compares every scored hour's `temp` with the hourly ENS table minus the
  correction. `smoother_start_end` (the `features_end` of the row whose smoother values start the
  path) must be at or before the cutoff.
- **Item 2, null provenance in `check_frame`.** `provenance_pairs` pairs each value with its
  provenance column (ENS values, correction, station summaries, day and week lags, regional
  rescaling, Tempo colour, and temperature history), and a non-null value with a null provenance
  fails.
- **Item 3, ridge on an empty column.** The ridge of a column whose diagonal entry is exactly zero
  is `RIDGE` times 10^-12 times the mean diagonal entry. The reviewer's `np.maximum` floor binds on
  23 of 128 columns per hour (tensor-product edge columns, diagonal entries down to 10^-14). It
  leaves `g` unchanged but moves the greedy noise search of hour 0 of the post hoc control, and
  the post hoc `gk` MAPE moved by 0.0019 points (1.1924% to 1.1943%), above the 0.001 limit. The
  zero-only floor reproduces all four MAPEs of the unfloored ridge to 6 decimals.
- **Item 5, `summary.json`.** The post hoc control carries `within_tolerance_posthoc` only. The
  verdict is `invalid` where P0's `verdict_void` is true.
- **Item 6, empty filter state.** Where the state used holds no row, `filter_row_end` and
  `filter_features_end` are null, so `check_gam_frame` fails on them. Of the two options offered,
  this one was chosen over skipping the day's scored rows.

**`training_end_limit` is the end of the local day `embargo_days` before the month's first day.**
The training rows hold the local days up to that day, so the newest `features_end` is local
midnight `embargo_days - 1` days before the month starts. Read literally, "the month start minus
the embargo" is one day earlier and fails every fold; the limit keeps the date convention of the
first review's item 5.

Smoke results (`e00778_smoke3`): the tables and both origins' look-ahead tests pass; the
positive controls give 1.565% (`g`) and 1.544% (`gk`) pre-registered, and 1.368% and 1.192% post
hoc; both 2026-01 folds pass `check_gam_frame`; the benchmarks pass `check_benchmark_frame`; the
scorer and the report run. Deliberately broken rows fail each new check (scripts
`negative_checks.py` and `negative_gam.py` in the smoke folder).

## Fixes applied (2026-12-11, after the diagnosis of the positive control)

The per-entry ridge is in `fit_hour`, and review items 1, 2, 3, and 5 to 10 below are applied. The
pre-registered control keeps the 7 weekday types; a post hoc control with the calendar day types is
written beside it as `positive_control_calendar_posthoc` and sets no verdict. The smoke run under
`.claude/scratch/e00778_smoke2/` gave MAPEs of 1.565% (`g`) and 1.544% (`gk`) for the
pre-registered control and 1.368% and 1.192% for the post hoc control. With the old 168-hour week
lag and interpolated temperatures the same code gives the diagnosis's 1.549%, 1.538%, 1.376%, and
1.197%. The fixed code needs a fresh review before the real fits.

## Triage of the first Opus code review (commit 8fb0bd333)

Accepted:

1. A null week lag aborts folds 2025-12 and 2026-01. Fall back to 14 days, and count the fallbacks.
2. The filter state leaks temperature measured after the cutoff (`.over("local_date")` for the
   daily minimum and maximum, and `interpolate()` across gaps). Admit only update rows whose
   features are known at the cutoff, and do not interpolate gaps.
3. The look-ahead test does not cover the GAM's own features, and several provenance columns are
   tautological. The GAM must write provenance columns, which `check_frame` must check. Recompute
   the correction and rescaling windows from the rows used, fail on a null provenance value, and
   check that the initialisation time plus 9 h is at or before the origin.
4. The positive-control gap is being diagnosed separately.
5. The training gap is 4 days. Make it 3 days, as the page says.
6. The verdict asks the t-test to agree before calling a result refuted. Align it with the plan, so
   that agreement is needed only for a gain.
7. Reject a sealed month (2026-07 onwards) unless a `--sealed` flag is given.
8. The debiased RTE forecast must drop days whose forecast was not published.
9. Nit accepted: shift the week lag and the last-week benchmark by 7 local days, not 168 UTC
   hours.
10. Nit accepted: count the day-lag fallbacks, and report the count.

Rejected:

- Hand-rolled climatology rather than `ClimatologyForecaster`: the class is tied to the London
  clock and the production contracts. The page will state the substitute.
- Correction applied to the hours of D-1 after the cutoff: those hours are never scored. They only
  continue the temperature smoothers, at shorter leads with a slightly different bias. Record this
  as a caveat.
