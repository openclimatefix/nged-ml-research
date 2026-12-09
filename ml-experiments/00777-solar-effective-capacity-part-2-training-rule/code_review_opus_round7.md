# Experiment 777 code review, round 7 (Opus, diff-limited)

**Verdict: PASS. No blocker or major remains in the deliverable fix or in the analysis fixes.** The
review covers `git diff c516880fa..55a281d8f`: the fit-side deliverable in `e00777_capacity.py`, and
the analysis changes since the first analysis review (commit d407bc0d4).

## (A) The capacity deliverable

**The deliverable matches the plan's section "Arm F's capacity deliverable for NGED".** The checks
ran `deliverable_tables` read-only on the stored inputs, writing nothing to the data folder.

- `estimates.parquet` holds 14,988 rows: 6 farms times 2,498 days, from 2019-09-01 to the last
  update-day date plus 3 days, with no farm and day repeated.
- Every column the plan lists is present. A row that takes the fallback carries the reason, null
  megawatt columns, and null ratios; `mu` of 0 and `s` at the fallback spread remain, as arm F
  serves them.
- No row reads an update day later than its origin minus 3 days. The anchor reads of all 7 fitted
  farm-refits pass `assert_anchor_reads`, which the check called outside the stage.
- `now.parquet` holds one row per farm at the latest origin and at refit 3, in megawatts and as a
  share of the stored effective capacity.
- `claimed` refuses a rerun whose stamp differs, and a rerun with the same stamp skips the stage.

**Days before 2025-11-01 use parameters fitted on later data, but this is not a blocker.** These
13,518 rows take refit 1's saturation threshold and anchor `m_ref`, and both read data up to
2025-10-29. The as-of level `m` still reads only update days at least 3 days before each origin. The
deliverable is a capacity history for NGED rather than a forecast input, and no score reads it. The
plan specifies this choice, and `threshold_note` labels every one of the 13,518 rows.

**No public output identifies a farm.** The estimates and the capacity now stay in the private data
folder with their real identifiers. The printed summary drops `site` and `time_series_id`. Figures 7
and 8 are private and use part 1's anonymous labels.

## (B) The analysis fixes

**Each finding of the first analysis review is fixed, and the CPU checks pass.**

- Stage 1 starts a `spawn` pool after the parent has used Polars. Each worker's initializer maps
  the `.npy` cubes read-only. `scores/stage1_work/` is deleted after stage 1. The check run with R2,
  TA, and PM30 used 1.7 GB of disk. Runs with `--workers 4` and with `--workers 1` wrote an identical
  `draws.npz`.
- T, the day-ahead time-aligned share, the block control, and the slice "T's rows" all read
  `t_rows`, which `row_space` asserts holds 11,138 rows on 477 farm-days. Part 1's `clear` flag marks
  12,264 rows.
- Arm F's verdict line prints which bars failed, the anchor gate, and the activity gate. K1-L
  resamples the 17 blocks left after dropping block 12, and stays outside the 28-interval family.
  The table counts the non-finite resamples and the report prints the count.
- The charts claim a manifest and stamp it after drawing, and write PNGs to the private
  `charts/png/`. Figure 3's parameter chart draws only the mean over the six farms. The interval
  caps and the key glyphs match the marks they explain.
- The export, the scorer (20 draws, 2,000 resamples), and the charts all exit 0 with `--check-dir`
  on R2 and TA. Figures 7 and 8 rendered in scratch from an in-memory deliverable. `ruff check`,
  `ruff format --check`, and `ty check` pass.

## Minor findings (none blocks the markers)

1. `write_deliverable` does not call `assert_anchor_reads` on its own states, which now include
   farms that arm F leaves inactive. This review's run of the assert passed.
2. Figure 7's key reads "causal median" across the span before refit 1 as well. Its x axis starts in
   2019 for a farm whose first update day at its serving threshold falls in 2026.
3. `smallest_component_lines` says the fit records `smallest_component_sd`, but no script writes the
   field, so the report prints "not recorded" for every arm.
4. The deliverable's stamp does not cover the cleaned power store, the site list, or the capacity
   tables, as with the earlier stages.

## Reuse and hashes

**No reused file, `uv.lock`, or `src/` file changed. `pyproject.toml` adds only the
`analysis/*.py` glob to the `ty` override.** The reused files keep the hashes of the earlier rounds:
`e00745_score.py` 69102987…, `e00742_export.py` bcef572e…, and `e00743_score.py` 862fd8c7….

```text
943355b13a4dbd5273e0744b1dad4db08d15b218fbf0d99ebb3dc838e631c889  e00777_capacity.py
ea422cc014787c3fab515b4e9394ac489c27dc8a69f66ca005aec3bddc638e91  analysis/e00777_analysis_common.py
51c4559dd9c2858af5f6154762eceb848076b9bc54d0a985dc92bcb4a4fe0838  analysis/e00777_charts.py
d8c2fdadd251d4f81eae6e291b83a8dfa7e2273aa158d487965c97b75a437fdd  analysis/e00777_export.py
63032a47f07205ad7bd4362e371f9e15bcd3ea1cac3eb2e7bc5e857c78f909fb  analysis/e00777_score.py
29fd93922313698f51e660ef851a099fbc685086d6fa625f47511e5b9d4d0d2e  pyproject.toml
02b7e4e7c7b5d2de1527c206acfec5375ec40aef1975c0ab5bee7590ca9c1f94  uv.lock (unchanged)
ee95453f18680ff2d650cf4692d5a680ecc395916c5451ebb09ba1cf9270547c  docs/ml-experiments/00777-*/result.md
```
