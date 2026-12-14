# Handover: experiment 803 (GB part 4, group forecasts then sum)

**State: code review 1 fixes applied (27 tests pass); waiting for review 2.**

- Plan: `docs/ml-experiments/00803-.../result.md` (plan v3, NESO solar input, K1-Ns comparator).
- Code: `e00803_{paths,settings,gate,oof,stage2,chain,score,launch,lookahead}.py`; tests in `test_e00803_code.py`.
- Imports 799's code unedited, pinned by sha256 in `e00803_gate.py`.
- Next: code review (manager), fixed-code review, real-device smoke, screen stage S, then scoring.
- Stage F also needs the manager's `approvals/full.json` and a passed screen.
- Run with `.venv/bin/python`, cores 26-31, one GPU process only when the GPU is light.
- Known risk: the out-of-fold level leak through monthly knots is clamped and measured.
- Known risk: 802 stage B chains must finish before the full contrasts can be scored.
- Stage F never re-runs the 4 screen months, so the final score reads their pairs from the screen.
  A screen pair that failed, or went stale after a code edit, makes the final score refuse until
  that pair is re-run by hand with `e00803_chain.py`.
- A pair's failure record is deleted when the pair finishes, and the scorer judges a pair by a
  `done.json` that matches the current code.
- The launcher and the scorer need `PYTHONPATH=$(.venv/bin/python <folder>/e00803_paths.py)` set
  before they start, because 799's folder and the earlier experiments' folders are not on the path.
- `scores/*.json` holds `pairs_by_oof_groups` as counts only. Each pair's `diagnostics.json` names
  the month and the group count (`oof_groups`).
- **Stage F arm set (decision of 2026-12-14): `H1`, `H2`, `H1-all15`, no `H3`.** The launcher cannot
  run this set without a code edit: `FULL_ARMS` in `e00803_settings.py` is the arms of kind `main`
  (`h1`, `h2`, `h3a`, `h3b`), `H1-all15` has kind `control`, and `CONTRASTS` and the final scorer
  still hold the seven old contrasts. Two ways to restrict it: a settings edit (`FULL_ARMS`,
  the kind of `h1-all15`, `CONTRASTS`) that needs a delta review, a smoke re-run, and a re-run of
  the 12 screen pairs (about 0.6 GPU-hours), because the edit makes them stale; or a driver and a
  scorer outside the hashed top-level files, which skip the launcher's guards.
