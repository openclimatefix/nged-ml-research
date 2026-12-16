# Handover: experiment 803 (GB part 4, group forecasts then sum)

**State (2026-12-16): all runs done; `scores/final.json` written; verdict inconclusive.**

- Write-up: `result.md` with 4 figures from `figures/e00803_figures.py`; prose and numbers review
  triaged. Draft PR next. Start no further runs.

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
- **Stage F arm set (decision of 2026-12-14): `H1`, `H2`, `H1-all15`, no `H3`.** `FULL_ARMS`,
  the kind of the arms, and `CONTRASTS` in `e00803_settings.py` now say so, and `score_final` reads
  only those arms. The edit makes the 12 screen pairs stale, so stage S runs again before stage F
  (about 0.6 GPU-hours), after the manager records the markers and the `blocks` and `canary`
  reports match the new fingerprint.
