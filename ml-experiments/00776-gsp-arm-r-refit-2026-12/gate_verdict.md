# Re-check of the diffs behind experiment 740's stale code-review marker (2026-12-08)

Reviewer: fresh Sonnet agent, read-only, given `e776_gate_diffs.patch` (3 commits: a8a43621c, 04d3c8544, 4be837369).

**VERDICT: NOT PASS** (the reviewer's own word; see the note below).

- `e00087_offset.py`, `read_run_shortwave`: the old stamp `2024-04-01%2000%3A00%3A00.000000` becomes
  `init_time_stamp(run=run)` = `2024-04-01T00%3A00%3A00.000000Z`, so the folder path read changes.
- Every other hunk (docstring `Args` sections in `e00740_common.py` and `e00740_fit.py`, one test script name in
  `test_e00740_guards.py`) changes nothing the fit or export code computes.

Note (checked by the experiment's session after the verdict, read-only): the folders under
`data/NWP/nwp_model_id=ECMWF_ENS_0_25_degree` are named `init_time=2026-12-08T00%3A00%3A00.000000Z`, the new
format, so the old expression would find no folder and the new one reads the same data the old one read before the
store's naming changed. The experiment's fit path does not call `read_run_shortwave` for the 2026-12 refit as far
as the session has checked (not verified by a reviewer). No marker has been written.
