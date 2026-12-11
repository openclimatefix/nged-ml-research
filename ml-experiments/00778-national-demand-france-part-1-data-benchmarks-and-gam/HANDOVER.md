# Experiment 778 handover

**State (2026-12-11, 18:10 UTC):** the code is at commit 8fb0bd333 and has been smoke-tested on
scratch. The ENS download runs as the user systemd service `e00778-fetch-ens`. The real fits are on
hold until two conditions hold: the positive control passes, and the code-review fixes are applied
and re-reviewed. The manager has approved up to 6 CPU-hours for the 48 fits: cores 0 to 7, at most 4
processes, an 8 GB cap on each, and single-threaded BLAS.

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
