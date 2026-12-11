# Opus plan review of experiment 783 (solar cap 1.025 confirmation from July 2026)

Read-only review of `docs/ml-experiments/00783-solar-cap-1025-confirmation-from-july-2026/result.md`
against the code of experiments 666, 742, 745, 775, and 777 and the stored data of experiments 745
and 775. No confirmation-block outcome was computed: the counts below read only the arm C inputs'
`ghi_mean` and `elevation_deg`, never observed power or a forecast.

## Findings

1. **HIGH — The B contrast has a fixed sign, so "refuted" through B is unreachable and "partly
   supported" is close to certain.** `predict_capped` takes `min(raw, ceiling)` and then sorts, the
   served forecast is a seed mean, a sort, and a night clamp, and every step is monotone, so PB's
   q99 is at least R0's on every row and PB's day peak of q99 is at least R0's on every farm-day. A
   farm-day can therefore only leave B, never enter it: PB minus R0 in B is at most 0 in the point
   estimate and in every resample, and the centred lower end (point minus (mean minus low
   percentile)) is at most 0. Branch (b) via B can never fire, branch (d) fires whenever a single
   farm-day has an observed peak between 1.0 and 1.025 of `capacity_before` with q99 at the cap, and
   prediction (5) and prediction (4) ("the sign does not depend on the largest block") are true by
   construction. Fix: state the hypothesis as a size claim (for example, PB minus R0 in B at most -1
   point with the 98.75% upper end below 0, and the same with the largest block left out), and make
   the leave-largest-block-out magnitude a deciding condition for `supported`, since 777 found
   three-quarters of the gain in one fortnight.
2. **HIGH — The harm guard is close to vacuous.** In experiment 777, PB minus R2 in daylight CRPS
   was +0.0001 [-0.0004, +0.0006] at 99.82%, an interval 0.0010 wide, against a +0.02 tolerance 20
   times larger than that width; branch (b) via "CRPS lower end above +0.02" cannot fire in practice
   either. The guard also drops three of 777's PB guard clauses with no stated reason: (i) the CRPS
   lower end not above zero, (ii) T's upper end below +5% of R0's T, and (iii) no farm with a CRPS
   contrast above +0.05 and a 95% interval wholly above zero. Restore those three clauses, or
   justify dropping them before any number exists. As written, a significant but small CRPS increase
   passes, and so does an increase in T on clear days, which is exactly where the cap moves the
   forecast.
3. **MEDIUM — q01 is a degenerate member of the Bonferroni family, and T is a member that decides
   nothing.** 777's audit found PB minus R2 in q01 pinball loss to be exactly 0, because q01 never
   reaches the cap. Its interval is [0, 0], so the q01 guard always passes. T is in the family of
   four but appears in neither the harm guard nor the verdict mapping. Either use T in the guard
   (finding 2) or take it out of the family; replace q01 by a contrast the cap can move (for
   example, CRPS on the forecast-clear farm-days' rows), or keep q01 as a printed identity check
   outside the family.
4. **MEDIUM — Under-powered for `supported`, and the plan gives no power statement.** Raw
   forecast-clear day-ahead farm-days (K_ens at least 0.75, before the 90%-present eligibility
   filter) number 331 in July to October (July 119, August 99, September 50, October 63), against
   534 raw (477 after filtering) on 777's headline rows, so expect about 295 eligible. 777's PB gain
   outside the April fortnight was -0.95 points on 477 farm-days, which is about 4 to 5 farm-days.
   If PB changes farm-days in only m of the 9 informative blocks, a resample misses all of them with
   probability ((9 - m)/9)^9. That probability exceeds the 0.625% tail at m of 3 or fewer (3/9 gives
   2.6%), which puts the upper end at or above about 0. So `supported` needs changed farm-days in
   roughly 4 or more blocks. Prediction (2)'s range of -6 to -1 is optimistic against 777's
   non-April -0.95. Write the expected verdict distribution into the plan, from 777's non-April
   rate.
5. **MEDIUM — The blocks control cannot fire.** With origins from 2026-07-01 to 2026-10-31 and
   blocks counted from 2025-11-01 (`block_expr`), there are 10 blocks, 17 to 26. Block 17 holds 10
   origins (07-01 to 07-10), and block 26 holds one origin (2026-10-31) with no forecast-clear
   farm-day. All of blocks 17 to 25 hold 13 to 54 forecast-clear farm-days, so "fewer than 6 blocks
   hold a forecast-clear farm-day" always passes. 777's control counted R2's *failing* farm-days
   across blocks, which tests the concentration that matters. Use R0's failing farm-days, or the
   farm-days that PB changes, at 6 or more of the 9 informative blocks, and say how the partial
   blocks 17 and 26 are handled (a ratio estimator weights them by their counts, which is acceptable
   if stated).
6. **MEDIUM — 775's `parameters.parquet` has no row for the 2026-08-01 refit, and 775's code assumes
   three refits.** The table holds refits 2025-11-01, 2026-02-01, and 2026-05-01 only, so `run_job`
   raises for refit 4 unless the parameters are recomputed. `e00775_common.REFITS` is
   `old_fit.REFITS[:3]`, so `refit_of_origin_expr()` with its default maps every origin from
   2026-08-01 to the 2026-05-01 refit, which corrupts the post-hoc reading by refit. `window_of`
   gives the 2026-05-01 job origins from 05-01, and these need `origin_from=2026-07-01`. The plan
   says it imports 775 "unedited", so it must state how each of these is overridden. Read
   `capacity_before` for each refit from the `new_mw` column of 745's stored PM30 table (the divisor
   the networks trained with), rather than recomputing it from today's cleaned power. The cleaned
   record now runs to 2026-12-11 and has been revised before (file 666 needed rescaling in 775). A
   revised history would fail the 1e-4 reproduction control and end in a spurious `inconclusive`.
   745's stored `new_mw` at 2026-08-01 is 6.086 MW at farm A against 6.472 MW at 2026-05-01. That 6%
   fall makes farm A the likely carrier of PB's effect from August, which is worth a pre-registered
   by-farm note.
7. **LOW — Leakage check passes.** 745's PM30 fit (`e00745_solar_fit.fit_and_predict`) trains on
   rows with valid time before refit minus 1 day and run before the refit, and early-stops on the
   last 61 days of those rows. The 2026-05-01 refit therefore reads power before 2026-04-30 only,
   and its stopping window (about 2026-02-28 to 2026-04-29) does not overlap the block. The
   2026-08-01 refit reads July 2026 power for training, stopping, and `capacity_before`. That refit
   serves only origins from 2026-08-01 (stored table: origins 2026-08-01 to 2026-10-31), so no row
   it serves has a target it saw. `capacity_before` (`e00666_common.capacity_before`, cross-checked
   by 775's parameters script) reads only power before the refit. The physics-lite inputs use no
   fitted plant parameters, and K_ens reads no observed power. Add one row-level assertion to
   `e00783_rows.py`: every scored row's `nwp_init_time` is at or after its serving refit, and before
   the next refit.
8. **LOW — The data-horizon wording does not match the scoring path.** The inputs' last run is
   2026-10-31 00 UTC (correct), and rows reach valid time 2026-11-14 11:30. The figure "observed
   power to 2026-11-08" matches no source: the inputs' `actual` column is last finite at 2026-11-09
   08:00, and 775's scorer reads `studies.power.scan_power`, which now runs to 2026-12-10 or
   2026-12-11 at every farm, so every block row has an observation. "To the last observed half-hour"
   is therefore ambiguous. Pre-register an explicit valid-time end (for example, before 2026-11-15)
   and the row count it gives.
9. **LOW — The benchmark claim is inaccurate.** 777's PB ran R2's networks (777's own 30-seed
   retrain of the PM30 recipe on torch 2.15), not 745's stored PM30 networks. The plan says PB "was
   exactly this". Reword it to say that 783 replicates the PB rule on a different set of networks
   with the same recipe, which also adds independence.
10. **LOW — Verdict control (a) names the wrong arm.** "PB's cap-1.0 reproduction" should be "R0's
    reproduction". Also state that the reproduction compares only the window's rows
    (`identity_stats` skips the row-count check when `origin_from` is set), and that it covers both
    refits.
11. **LOW — The seed draws are under-specified.** "30 seed draws" should read as 777 does: 2,000
    stored seed draws, each drawing 30 seed indices with replacement and using the same indices for
    both arms (paired), with each of the 40,000 resamples paired with a random stored draw.
12. **LOW — The pooled share above q99 needs its arm and rows named.** The guard should say that it
    applies to PB's pooled share over all block daylight rows, not over the forecast-clear rows.

## Verdict

FAIL. The fixes are cheap and need no data: restate the B claim as a size claim with the
leave-largest-block-out condition, restore 777's PB harm-guard clauses, repair the Bonferroni
family, replace the blocks control, and pin down the refit-4 capacity source and the valid-time end
before any confirmation-block number exists.

## Triage by the worker

- 1 (B sign fixed): accepted; B is now a size claim with a -1.0 point floor and a
  leave-out-largest-block condition.
- 2 (guard clauses): accepted; the three clauses of experiment 777 are restored.
- 3 (family): accepted; the family is B and CRPS, and T, q01, and the share above q99 are printed.
- 4, 5 (power, blocks control): accepted; the control now counts blocks with a changed or failing
  farm-day. The expected size is stated in the predictions.
- 6 (775 code stops at May refit): accepted; refits, window, and `capacity_before` are passed
  explicitly, read from 745's `new_mw`.
- 7: no change; the assertion that each row is served by its own refit is added.
- 8 to 12: accepted as wording fixes.
