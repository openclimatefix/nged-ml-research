# Experiment 804 handover

- State (2026-12-14): plan passed the Opus plan and delta plan reviews. The code is rebased on
  K1-Ns (experiment 802's arm `k1-ns`, commit `e611216e4`) and carries the fixes of the first code
  review. No chain has run and no marker exists.
- Order: Opus code review of the new head, fixes, fixed-code review, real-device smoke
  (`e00804_launch.py smoke --smoke`), markers by the manager, then stage `repro` and
  `e00804_report.py repro`, then S1, then the screen scoring (needs 802's 12 screen chains), S2,
  C (needs all 111 chains of the 37 months), or R if 802's chains never arrive
  (`scores/reference_source.json` = `{"source": "804"}`).
- Run with `PYTHONPATH=$(python e00804_paths.py)`, `.venv/bin/python`, cores 26 to 31.
- Any edit to this folder changes the fingerprint: re-run `python e00804_gate.py pin` only if an
  imported module was meant to change (it should not), and record the markers again.
