# Handover: experiment 803 (GB part 4, group forecasts then sum)

**State: code written, tests pass (22), CPU smoke passed, code review 1 fixes applied (B1-B3, S1-S8, nits), waiting for review 2.**

- Plan: `docs/ml-experiments/00803-.../result.md` (plan v3, NESO solar input, K1-Ns comparator).
- Code: `e00803_{paths,settings,gate,oof,stage2,chain,score,launch,lookahead}.py`; tests in `test_e00803_code.py`.
- Imports 799's code unedited, pinned by sha256 in `e00803_gate.py`.
- Next: code review (manager), fixed-code review, real-device smoke, screen stage S, then scoring.
- Stage F also needs the manager's `approvals/full.json` and a passed screen.
- Run with `.venv/bin/python`, cores 26-31, one GPU process only when the GPU is light.
- Known risk: the out-of-fold level leak through monthly knots is clamped and measured.
- Known risk: 802 stage B chains must finish before the full contrasts can be scored.
