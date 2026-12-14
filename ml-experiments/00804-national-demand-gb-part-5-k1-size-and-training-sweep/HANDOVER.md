# Experiment 804 handover

- State (2026-12-14): plan passed the Opus plan and delta plan reviews. The code is rebased on
  K1-Ns (experiment 802's arm `k1-ns`, commit `e611216e4`) and carries the fixes of the first code
  review 1. Review 2's fixes (blocking: `repro` and `checks` crashes; the reference-switch hash
  records; the `repro` gate before S1; an end-to-end report test) are in the head after 2f7020c32,
  awaiting review 3. No chain has run and no marker exists.
- Order: Opus code review of the new head, fixes, fixed-code review, real-device smoke
  (`e00804_launch.py smoke --smoke`), markers by the manager, then stage `repro` and
  `e00804_report.py repro`, then S1, then the screen scoring (needs 802's 12 screen chains), S2,
  C (needs all 111 chains of the 37 months), or R if 802's chains never arrive
  (`scores/reference_source.json` = `{"source": "804"}`).
- The launcher refuses S1 until `scores/repro.json` records `passed`. Run order: `repro`, then
  `e00804_report.py repro`, then S1.
- Run with `PYTHONPATH=$(python e00804_paths.py)`, `.venv/bin/python`, cores 26 to 31.
- Any edit to this folder changes the fingerprint: re-run `python e00804_gate.py pin` only if an
  imported module was meant to change (it should not), and record the markers again.
- Switching the reference source to `804` after the first stage C launch changes `screen.json`, so
  the launcher refuses stage C until `logs/inputs_C.json` is removed by hand (it pins the screen
  files). `repro` always compares with experiment 802's stored chain, so it still runs after the
  switch. A rescreen that changes the combined arm leaves the old combined chains unscored (the
  screen record says `combined_stale`); delete them before running the new combined arm.
- A killed launcher: SIGTERM and SIGINT log the running chain at kill time. After a SIGKILL, the next
  launch logs the chain up to its newest staging file (a lower bound, flagged in the log line).
- The smoke test cannot exercise `repro`, `screen`, or `confirm`, which need real chains.
- The `repro` chain's overrun limit is 72 s against a typical 35 to 40 s. GPU contention can make the
  launcher exit with the stop-line code after the chain has finished; the chain stays valid, and
  the manager is told.
