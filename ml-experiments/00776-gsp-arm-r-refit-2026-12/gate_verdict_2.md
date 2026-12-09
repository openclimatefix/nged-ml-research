# Second re-check: is the changed hunk of `e00087_offset.py` reachable from experiment 776? (2026-12-08)

Reviewer: fresh Sonnet agent, read-only, no command run, given `gate_verdict.md` and the first
reviewer's concern.

**VERDICT: NO CALL PATH.** No path from `e00776_run.py` (fit and bundle), `e00740_fit.py`,
`e00740_bundle.py`, `e00740_common.py`, `e00776_finalise.py`, `e00776_inputs.py`, or the import
closure of experiment 669 as experiment 740 installs it reaches `read_run_shortwave`, `build_run`,
`build_u_means`, or a file that `build_run` writes.

Evidence (file:line, all under `ml-experiments/`):

- `00087-*/e00087_offset.py:186` defines `read_run_shortwave`. Its only caller is `build_run`
  (`:277`), which is reached only from the file's own `main` (`:615`,
  `--part u_mean|anomaly|capacity`). Module-level code (`:46-121`) makes no call.
- The modules that import `e00087_offset`, besides `e00087_fit_demand.py:58`, are `e00394_fit.py`,
  `e00389_fit.py`, `e00701_common.py`, and `e00701_build_inputs.py`. None is in `CLOSURE_MODULES`
  (`e00740_common.py:302-370`).
- The closure uses only `fd._series_and_arrays`, `fd._CACHE`, and `fd.add_lags` of
  `e00087_fit_demand`. None calls `e00087_offset`. `fd._anomaly_of` (which reads `anomaly.parquet`)
  is reached only by `train_inputs`, `predict_inputs`, `run_job`, and `run_pooled_job`, which no
  closure script and no experiment 776 script calls.
- The NWP folders on disk are named `init_time=...T00%3A00%3A00.000000Z`, the new format, so the
  changed path would resolve if it were ever called.

Marker basis: the first reviewer found every other hunk docstring-only or a test name; this reviewer
found the one path-changing hunk unreachable. Writing experiment 776's own review marker was denied
by the auto-mode classifier twice, so no marker exists and the gate still refuses.
