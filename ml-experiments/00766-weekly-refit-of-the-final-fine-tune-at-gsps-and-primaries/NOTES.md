# Experiment 766: implementation notes

**These notes record how the code resolves the open questions of the code design, and what is
untested.** Nothing here has been run on a GPU. The CPU checks that ran are `ruff`, `ty`, imports
of every module, and `test_e00766_guards.py` (53 tests, with experiments 759 and 760 on the path).

## Dependencies

**Experiments 759 and 760 are unmerged, so this folder imports them from their worktrees.**
`e00766_common.py` pins `E760_SHA` and `E759_SHA`. Every launcher call and every script refuses to
run (exit 7) unless each worktree is at its pin with a clean tree. `e00766_pythonpath.txt` lists
the 55 experiment folders that the entry modules of experiments 677, 754, 759, and 760 import,
because
the folders of the whole repository together make a `PYTHONPATH` longer than a child process
accepts. `gpu.sh` builds the path with `e00766_common.py pythonpath`.

**The folder is not yet listed in `pyproject.toml`'s `pythonpath` and `extra-paths`.** Pytest finds
`test_e00766_guards.py` only with the folder on `PYTHONPATH`. The two lists are outside this
folder, so the manager adds the folder there when the experiment merges.

## Answers to the open questions

- **O1, quantile levels of the stored Primary forecasts.** Experiment 754's and 759's stored
  `fits/P5/<refit>_d0_s<seed>.parquet` hold the 11 research levels (q01, q05, q10, q25, q40, q50,
  q60,
  q75, q90, q95, q99) as shares of capacity. `e00766_primary.py control13` reads every stored day-0
  network out at the 13 delivery levels over the whole month, writes `primary/control13/`, and
  refuses (exit 4) if the 7 shared levels differ from the stored file by more than 5e-4 or any
  stored row is missing. That check is also the test that the read-out sees the same inputs as the
  stored fit (the CAMS columns at zero).
- **O2, the command line of arm C and of arm P0.** Both ran `e00759_chain.sh` steps through
  `e00759_run.py` with `E00759_ARM=P0`, `E00677_SPAN=1`, `E00677_MONTH=<refit>`, `E00704_ARM=drop`,
  the
  chain folder in `CHAIN677`, and `e00759_k1.py <name> fit` with the defaults `--step 5 --e3 1
  --synthetic 1 --offset d5`. Phase `train` hides the held-out power for the fit and phase `predict`
  opens it for the forecast. The driver runs the same script through `runpy`, so every patch of that
  script (the 7-day embargo, the half weight on the next 7 days, the synthetic shifts) applies. The
  driver uses arm `P0` for the refits of experiment 754 as well, because experiment 759's gate
  found arm P0 equal to arm C to 2e-6.
- **O3, ENS interpolation.** `e00048_build_frames._half_hourly_rows` upsamples the per-member rows
  to
  half-hourly, and `e00397_prep.summarise` takes the mean and the population standard deviation over
  members afterwards. The interpolation therefore runs per member before the mean and the spread.
- **O4, 702 or 672 half-hours.** The scorer reads each forecast file through experiment 751's
  `read_arm`, which calls experiment 740's `scored_window`, exactly as experiment 760's scorer does,
  so both arms are cut to the same scored window.
- **O5, `DriftColumns` with extension rows.** Not settled by reading. The reproduction gate L5 (day
  0
  refitted under the weekly build, row report equal and 13-level forecast within 1e-3) is the test.
- **O6 and O7, isolation.** The GSP driver calls experiment 760's `check_isolation` with
  `E760_ROOT` set to the run's own root, and never calls a helper that writes below
  experiment 760's `DATA_DIR`, its reviews folder, or its sealed marker. `assert_writable` refuses a
  write below experiments 754, 759, or 760's data folders or outside the run's root. Whether
  `check_isolation` accepts the run's root is untested; the first `import-check` shows it.
- **O8, synthetic shifts at the Primaries.** `e00591_arm.build_month_syn` draws the lag-only shifts
  over the first to the last target of every row of the build. The weekly build adds the extension
  rows, which would move every event and change the day-0 fit. `install_synthetic_range` passes
  `synthetic_clean` the range of the first `n_base` rows (the rows of the monthly build), read from
  the caller's `mr`. Day 0 is then reproduced, and extension rows whose lags fall outside that range
  carry no synthetic shift. This is a design limit to state in the write-up. The synthetic seed is
  the month (`e00591_arm.py:128`), so the placebo's new training seed changes the dropout but not
  the
  synthetic shifts.

## How the design maps to files

- `e00766_common.py`: constants, dates, paths, exit codes, failure record, markers, look-ahead
  rules.
- `e00766_weekly.py`: the weekly cut-off patch, `fit_month`, and `readout_windows`, shared by both
  networks.
- `e00766_gsp.py` and `e00766_primary.py`: the drivers.
- `e00766_gate.py`: L5, L4, and the scans of L1 and L2.
- `e00766_score.py`, `e00766_stats.py`, `e00766_report.py`, `e00766_sealed.py`, `e00766_figures.py`.
- `gpu.sh` and `run_phases.sh`: the launcher and the phase chain.

## Untested and open

- **No fit, read-out, or scoring ran.** The first GPU phase is P0 (`import-check`), then P1 (the
  smoke run).
- **`e00766_primary.py` is the least certain file.** It intercepts `e.fit_arm` through a wrapper of
  `e00677_fold.install`, which `e00759_k1.py` calls before it patches the embargo and the
  synthetic shifts. The smoke run on refit 2026-04 is the first test of that order.
- **The Primary L3 check tests the origin hour only.** Experiment 740's test of the ENS run is the
  version for the grid supply points.
- **Loss curves are not drawn.** The format of the loss-history files was not read.
- **The `E501` rule is switched off per file** (`# ruff: noqa: E501`), as experiment 759's scripts
  do.
