# Experiment 783: Opus code verdict (light tier)

- **Tier:** light (CPU-only prediction and scoring, no fit, no GPU).
- **Plan's estimate:** CPU only, about 0.3 core-hours for prediction, plus scoring of up to about
  40 minutes; 0 GPU-process-hours.
- **Commit reviewed:** `3387531d438266440dc8a9a40bd9467842c1417f`. The code files
  (`e00783_common.py`, `e00783_predict.py`, `e00783_score.py`) are unchanged since the first
  review at `3d8ddffad`; the only other change is the clarified plan text in `result.md`
  (decision_rule and a new Amendment bullet).
- **Reused code unchanged:** since experiment 777's merge (`a4dad57b3`), no commit touches
  `e00775_predict.py`, `e00775_rows.py`, `e00775_common.py`, `e00745_score.py`, `e00745_common.py`,
  `e00745_export.py`, or the 618, 666, 742, and 743 folders. The last commit to the 775 files is
  `6cf6f8b39`. Only `src/studies/sources.py` changed (8 added lines).
- **Smoke run:** the scorer ran on the one-seed scratch tables (`--seeds 100 --draws 5 --resamples
  500`, cores 8 and 9) and exited 0. A read-only oracle script checked that the rows frame has the
  key table's height (268,711 rows, no duplicate keys), that the rows follow the key order
  exactly, that the 9 blocks 0 to 8 are all present, that the 725 farm-days each have day rows,
  and that the `reduceat` day peaks equal a Polars group-by maximum exactly. This verdict quotes no
  B number.

## Findings

1. **REJECTED (was MEDIUM): T's farm-days.** The first review found that `Frame.row_in_clear`
   scores T only on farm-days that are eligible and forecast-clear, while experiment 775's
   `build_base` applies no eligibility filter to T. Experiment 777, whose arm PB this experiment
   confirms, defines T the same way as 783's code. In `e00777_analysis_common.py`, `T_ROWS` (line
   119) and `RowSpace.t_rows` (line 203) restrict T to the 477 eligible farm-days, and `row_space`
   (line 221) filters `eligible & clear`. The decision_rule at this commit now states that B and T
   use the eligible forecast-clear farm-days, as in 777, and the Amendment section discloses the
   choice. The code matches the clarified rule.
2. LOW: leakage is clean. `target_rows` reads no `actual` column and asserts 00 UTC runs at least
   9 hours before the origin; `kens_table` calls `assert_origin_time_weather`; `capacity_before`
   is the stored `new_mw` of the same refit and seed, after a key-equality check; `build_rows`
   asserts every row's `refit` equals `refit_of_origin_expr` (2026-05-01 before 2026-08-01, then
   2026-08-01); only `e00783_score.build_rows` reads observed power.
3. LOW: the day-ahead window ((time - run) in [1.0, 2.0) days, that is leads of 12 to 36 hours
   from an origin at run + 12 hours), the valid date (time minus 15 minutes), eligibility
   (`n_obs >= 0.9 * n_daylight`, with `n_daylight` from the PM inputs' daylight flags on the same
   farm-day window and run range), clear (K_ens >= 0.75), and the peak (maximum of the seed-mean
   q99 over all day-ahead rows, observed or not, as 775's `day_peaks`) all match 775.
4. LOW: the rows differ from 775's in one respect that the plan's row definition allows: 775
   also required a climatology row, so 783's `n_obs` and CRPS rows can hold slightly more rows.
   State this in the write-up.
5. LOW: blocks are counted from 2026-07-01 (blocks 0 to 8, block 8 holding 11 origins), not from
   775's anchor of 2025-11-01 (the plan review counted blocks 17 to 26). The decision rule fixes
   no anchor; state the anchor in the write-up.
6. LOW: the 775 fallback (top decile of K_ens when fewer than 60 clear farm-days) is replaced by
   an `AssertionError`, and 783 counts eligible-and-clear farm-days where 775 counted clear ones.
   Both are stricter than 775 and cannot change a scored number.
7. PASS (no finding): the bootstrap mirrors `e00745_score`. Seed draws use one weight vector for
   both arms (paired), the full estimate uses the equal-weight seed mean, `resample` gets the
   per-metric counts and `n_seeds` for the sqrt(n / (n - 1)) inflation, the tails are 1.25/98.75
   (97.5%) and 2.5/97.5 (95%), the B point and bounds alone are multiplied by 100 after
   `centred`, and leaving a block out slices `full`, `sums`, and `counts` consistently.
8. PASS (no finding): the verdict mapping matches the pre-registered text clause by clause:
   (a) R0's B below 3.0% and fewer than 4 blocks holding a failing farm-day in either arm give
   `inconclusive`; (b) CRPS lower end above +0.02 or any guard clause failing (CRPS upper below
   +0.02, CRPS lower not above +0.005 per the amendment, T upper below 5% of R0's T, PB's pooled
   share above q99 at least 0.5%, no farm with CRPS point above +0.05 and 95% lower end above 0)
   gives `refuted`; (c) B upper below 0, point at most -1.0 points, and point below 0 without the
   block holding the most R0-failing farm-days gives `supported`; (d) B point below 0 gives
   `partly supported`; (e) otherwise `not supported`. Because raising the cap only raises q99,
   PB-failing is a subset of R0-failing, so "changed or failing" equals "R0-failing".
9. LOW: the other controls of clause (a) (R0 reproduction above 1e-4, weather after origin, a row
   served by the wrong refit) raise and write `failures/` with exit code 3 rather than writing an
   `inconclusive` verdict. The worker must report such a stop as `inconclusive` with the reason.
10. INFO: `np.argmax` picks the lowest block index on a tie for the most R0-failing farm-days;
    report the tie if one occurs. The first clause of the monotonicity assertion
    (`max(pb_q99 - r0_q99) < 0`) is redundant with the second.
11. INFO: `farm_harmed` in `verdict.json` holds indices in alphabetical order of site name, and
    `farm_days.parquet` holds the `farm` column. Both stay in the private data folder; the
    write-up must use 775's shuffled labels.
12. INFO: the edited `result.md` has lines over 100 characters (lines 48, 50, 98, 107, 109, and
    129; line 50 is 123 characters). Rewrap before merge if the markdown linter flags them.

## Verdict

PASS
