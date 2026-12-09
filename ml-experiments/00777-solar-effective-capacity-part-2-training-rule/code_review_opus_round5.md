# Experiment 777 (solar effective capacity, part 2): Opus code review, round 5

**Scope:** `git diff 40edcfb91..HEAD`. The diff adds `e00777_tolerances.py`, runs the tolerances
phase in `e00777_phases.sh` outside the smoke run, and moves the `power_version()` read in
`e00777_capacity.py` to the start of `write_saturation`. The reviewer also read
`e00745_score.py` in full (1,149 lines), `e00745_export.py`, and `e00742_export.average_seeds`,
`night_mask`, and `e00743_score.seed_forecasts`.

**Verdict: PASS.** No blocker and no major finding remains. One plan inconsistency must be
settled before the reproduce code is reviewed (minor 1).

## Checks

- **The formula matches the plan and experiment 745's bootstrap.** The script draws 2,000 sets of
  30 seed indices with replacement (`rng.integers(0, n, size=n)`, weights = counts / n), as
  `e00745_score.draw_difference` does. It takes the standard deviation (ddof 1) of the draws'
  daylight CRPS and B and multiplies it by sqrt(30 / 29). That equals the spread of experiment
  745's `resample`, which inflates each draw's deviation from the all-seeds value by the same
  factor. The tolerance is 4 sqrt(2) times the CRPS spread. The CRPS margin is the larger of 0.005
  and the tolerance. The B margin is the larger of 1.5 and 4 sqrt(2) times B's spread. Each rule
  matches the plan's "Controls" section.
- **The served forecast is rebuilt as experiment 745's export builds it.** The export averages the
  raw quantiles, sorts each row, then zeroes rows with no daylight flag or with the sun not above
  the horizon. The script does the same. Experiment 745's scorer sorts each seed before
  averaging. That ordering is a small departure from the export, and 777 correctly follows the
  export instead. The CRPS per row (11 levels, ×100, points of the stored capacity) matches
  `e00745_score.row_losses`. The lead (valid time minus run minus 12 hours) and the valid date
  (valid time minus 15 minutes) match `e00775_rows.day_peaks`, because 666's
  `power_fcst_init_time` is the run plus 12 hours.
- **The rebuild was checked independently.** Scoring experiment 745's stored
  `export/PM30/solar.parquet` on part 1's 434,600 base rows gives daylight CRPS 3.103156. The same
  export gives B 6.7086% (32 of 477 farm-days). The script's `--print-only` run gives all-seeds
  CRPS 3.1031560 and B 6.7086%, the same values.
- **Numbers from `--print-only` (245 s for the draws):** sd_crps 0.005128, so the reproduction
  tolerance is 0.029009 and the TA-against-PB CRPS margin is 0.029009. sd_b is 0.3058 points, so
  the B margin is 1.7297 points.
- **The script writes nothing to experiment 745's folder.** It reads PM30's 90 tables and the PM
  inputs with `pl.read_parquet` only. A `find -newermt` over the folders of experiments 745, 775,
  and 777 after the run found no new files.
- **The JSON write is atomic, claimed, stamped, and gated by the marker.** `require_marker` runs
  before `claim_outputs`. `write_json` writes a temporary file and renames it. The stamp is
  written after the JSON. The stamp covers the code of the script, `e00777_common`, 745's export,
  and 742's export, plus the draw settings and the SHA-256 of every table read. A JSON left
  without its stamp makes the next run raise rather than overwrite it. `e00777_fit.py` requires
  the JSON's hash in every real fit's marker. The smoke run refuses to run the script.
- **No look-ahead or leakage.** The script scores stored PM30 forecasts on part 1's headline rows
  (valid time before 2026-07-01). No output of experiment 777 is read.
- **Capacity diff.** `power_version()` is now read before the stage's reads. That fixes round 4's
  minor.
- **Linters.** Ruff check and format pass, and `ty` passes on the new script.

## Minor findings

1. **The plan's stop rule conflicts with the frozen tolerance.** This must be settled before the
   reproduce review marker. The plan says a deviation of R2 from PM30 of more than "about 3 seed
   standard deviations" stops the run (result.md lines 245 and 1201). The plan also says a
   reproduction failure "labels K5 and stops nothing" (lines 871 and 1397). The single 30-seed
   standard deviation gives 3 sd = 0.0154. The standard deviation of a 30-against-30 difference
   gives 3 sd = 0.0218. Both are below the 0.0290 tolerance, so read literally, the run would
   stop at deviations the control passes. The one reading that fits the rest of the plan is a
   stop threshold above the tolerance. The reproduce code must use these constants:
    - `reproduction_tolerance_crps` (0.029009), read from `frozen_tolerances.json` and never
     recomputed, for the pass-or-label decision on K5;
    - the reference PM30 3.1032, or the JSON's `all_seeds_crps` 3.103156 (the two differ by 4e-5);
    - a stop threshold written into the plan and the code before any R2 score is read. One choice
     is a multiple of the frozen tolerance, such as 2 × 0.0290. A second choice is 3 times the
     single-seed standard deviation of PM30's CRPS, computed from PM30's tables alone. The
     manager or the maintainer chooses.

   The TA-against-PB margins (0.0290 CRPS points and 1.73 B points) need no change.
2. **The stamp does not hash two imported modules.** It omits `e00666_common` (`QUANTILES`,
   `LEVELS`, `RUN_TO_ORIGIN_HOURS`) and `e00745_common`. The reuse hashes pin both files, so the
   risk is low.
3. **A crash under `--print-only` would still write a failure record.** `guarded_main` would write
   it to 777's `failures/` folder, so "writes nothing" holds only on success.

## Hashes

The reused files, `pyproject.toml`, and `uv.lock` are unchanged from round 4, and
`git diff 40edcfb91..HEAD` touches none of them. `e00742_export.py` is newly imported. Its SHA-256
is `bcef572e6c67119737ad219bca0cd6fb9563a44e6cf311edf0f2147c88a725f6`; this round read
`average_seeds` and `night_mask`. `e00745_score.py` (full read, not imported) has SHA-256
`69102987a9c3663b4714827f0d846c166e1040a0154cceb9903c121028b43c67`.
