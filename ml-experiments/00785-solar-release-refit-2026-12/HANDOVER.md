# Experiment 785 handover (2026-12-11)

- Manager session: session_01VHhfgwtHaiuKdn6S1Zqnpp. Brief: `data/ml-experiments/briefs/solar_release_refit_2026-12_brief_2026-12-11.md`.
- Done: Opus light-tier verdict (PASS) for reusing 745's unedited fit script; reproduction fits
  (20 seeds, refit 2026-05-01, 642 s GPU) in `data/ml-experiments/00785-*/fits/PM30`; reproduction
  score passes (`repro_check.json`); extension inputs for runs 2026-11-01..12-10 built (`ext/PM`),
  overlap check matched 745's stored rows to 1e-6.
- Pending: Opus review of fixed code, climatology script and smoke
  (`reviews/fixed_code_and_smoke_review.md`); then `--merge <E>/release`, climatology run, tell the
  manager, `release_fit.sh`, `e00785_steps.py --set release`, charts, write-up, Opus review, PR.
- Do not rerun anything that writes into 745's data folder; always set `E00745_DATA_DIR`.
