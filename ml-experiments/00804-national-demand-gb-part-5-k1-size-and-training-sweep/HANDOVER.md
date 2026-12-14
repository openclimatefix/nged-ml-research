# Experiment 804 handover

- State (2026-12-14): plan passed the Opus plan review and was fixed; code written, tested on
  synthetic tensors (19 tests), not yet reviewed. No chain has run. No marker exists.
- Next: Opus code review, then fixes, fixed-code review, then the real-device smoke
  (`e00804_launch.py smoke --smoke`), then the manager records the markers with `gate_record.py`.
- Run with `PYTHONPATH=$(python e00804_paths.py)`, `.venv/bin/python`, cores 26 to 31.
- After any edit to this folder, rerun `python e00804_gate.py pin` only if an imported file was
  meant to change (it should not), and record the markers again.
