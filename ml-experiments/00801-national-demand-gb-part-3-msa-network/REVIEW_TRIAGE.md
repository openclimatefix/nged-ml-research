# Experiment 801: triage of the first code review (snapshot 2328b97c2)

The review found 0 blocking, 11 should-fix, and 17 nit findings. Each line names the finding by its
file and topic, then says fixed or rejected, with the reason for a rejection.

## Should-fix

1. `e00801_gate.py` fingerprint hashes only `e00801_*.py`: **fixed.** `PINNED_IMPORT_HASHES` holds the
   sha256 of the 14 imported files of experiments 799, 778, 713, 559, and 397 at commit 66ce4d657;
   `require_markers` refuses any difference, and `code_fingerprint` (the value in `done.json`)
   covers them.
2. `e00801_score.py` futility gate's failure branch is dead: **fixed.** The screen scorer skips a
   chain without `done.json` (`gather(skip_unfinished=True)`), counts it as failed, and an arm
   with no finished chain is `pending`; the interim contrasts read only the months where both
   arms finished every seed (`paired_chains`). K1's chains stay required.
3. Planned contrasts lack the sensitivity resamplings: **fixed.** `planned()` passes
   `sensitivities=True`, so `final.json` holds `season_*` and `block3_*` bounds for C1, C2, C3, and
   the plain contrast; the report prints them.
4. Look-ahead report records neither `--limit-months` nor a fingerprint: **fixed.** The report
   records `limit_months` and `fingerprint` (`lookahead_fingerprint`: the look-ahead script, the
   settings, the world, and the pinned imports); the launcher refuses a partial, old-format, or stale
   report. The report was regenerated on the full window.
5. `e00801_report.py` prints four slices: **fixed.** All nine fixed slices, and the decile table;
   `reported_slices` raises when a slice has no rows.
6. The smoke chain never runs the test-month path: **fixed, with a reading.** The ml-experiment
   skill says the smoke test never reads the fold's test months. A smoke chain therefore builds
   its row set of kind `test` from the held-out validation rows of its last step (weight 1), through
   the same `checked_row_set`, `forecast`, finite check, and attention record, and
   `smoke_test_rows` refuses any row on or after the fold's first day.
7. No guard on a non-finite loss: **fixed.** `require_finite` raises `FloatingPointError` on a NaN
   or infinite training loss (before the update), held-out loss, or initial loss; the chain records
   the failure.
8. `check_placebo_window` promised a lockdown check it did not make: **fixed.** It now fails on a
   drawn row that is a lockdown day, has incomplete weather, or had a demand token unpublished at the
   sample's origin.
9. GSP groups' rows 1 to about 6 are dropped whole: **fixed in the code.** A row exists when its
   weather is complete; only its demand tokens are masked. The plan already said the mask hides
   those tokens, so the plan page needed no change.
10. `has_demand` counts runs published after the origin: **fixed.** `World.demand_complete_second`
    holds the second at which every token of a day had a run; the placebo pool compares it with each
    sample's origin, and row existence no longer needs complete demand (a missing INDO hour no longer
    drops its row).
11. Coverage gaps in the tests: **fixed.** New: `test_e00801_build.py` (`build_world`, the cache
    check, a NaN run, fractional seconds), BST and clock-change tests in `test_e00801_world.py`,
    network tests with absent rows, absent column 24, a weather-only row, and a NaN in hidden demand,
    `test_e00801_train.py` (`train_step` best-state restore and the NaN guard, `held_out_loss`,
    `forecast`, `smoke_test_rows`), `test_e00801_score.py` (`score_final` and `score_screen` on
    synthetic chains), and `test_e00801_launch.py` (the loop, a stop line, a kill and a rerun).

## Nits

- `e00801_launch.py` stop line checked only before a chain starts: **rejected.** The launcher already
  adds the running chain's elapsed hours to the logged hours, so it starts no further chain, and it
  never kills a chain that has done most of its work; the overrun is at most one chain (about
  0.1 GPU-process-hours), which the stop lines' margins allow.
- `e00801_launch.py` hours of a SIGKILLed launcher never reach the log: **rejected.** A SIGKILL
  cannot be handled, and the workers' own `summary.json` holds their seconds; the stop-line total
  under-counts by one chain at most, and the manager reads the stage files.
- `e00801_launch.py` a launcher-killed chain counts as failed and the exit is 6: **rejected.** The
  exit code is 6 so a supervisor reruns the stage, and a rerun skips every finished chain; a
  separate "after one rerun" counter would add state for no decision.
- `e00801_launch.py` / `e00801_chain.py` a stale `failure.json` survives: **fixed.** The launcher
  deletes a chain's failure record before it starts the chain.
- `e00801_chain.py` no "fine-tune kept a worse state" flag: **fixed.** `summary.json` holds
  `kept_worse_state` per step.
- `e00801_score.py` smoke guard checks an empty join only: **fixed.** `require_joined_rows`.
- `e00801_score.py` `C1_FACTOR` imported from experiment 799: **fixed.** It is `e00801_settings`'s.
- `e00801_gate.py` the fingerprint includes tests and the report: **fixed.** `CHAIN_FILES` lists the
  seven scripts a chain runs; the review markers still hash every script.
- `e00801_model.py` `_readout` multiplies a hidden NaN by zero: **fixed.** `torch.where` replaces
  the hidden tokens' values, and a test poisons them with NaN.
- `e00801_world.py` docstrings on the GSP and INDO publication delays: **fixed.**
- `e00801_world.py` "the same draw for every series": **fixed.** The docstring says the draws match
  only where the pools match.
- `e00801_world.py` `drop_nulls` keeps NaN: **fixed.** A NaN value is dropped when the index is
  built.
- `e00801_world.py` `second_stamp` truncates: **fixed.** Seconds round up, so a time up to 1 second
  after an origin is not at or before it.
- `e00801_world.py` the ENS-means cache is never invalidated: **fixed.** The cache is rebuilt when its
  number of runs differs from the number of run files.
- `e00801_lookahead.py` vintage comparison samples columns 0 to 23: **fixed for column 24** (it
  samples 0 to 24). **Rejected for the raw pair columns and the extra poison cases:**
  `assert_history_known` already checks the runs behind them, and the weather-value check compares
  the world with the ENS files directly.
- `e00801_train.py` SDPA backward on CUDA is not deterministic: **rejected.** The same holds for
  experiment 780; seeded reruns can differ slightly, and the plan reads three seeds per fold.
