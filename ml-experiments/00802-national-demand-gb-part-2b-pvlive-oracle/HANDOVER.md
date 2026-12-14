# Experiment 802: handover

## State (2026-12-13)

- Plan accepted by the manager; branch `ml-exp-pvlive-oracle-gb-part-2b`, rebased on main after
  experiment 799 merged (PR 538).
- PV_Live downloaded and validated: `data/ml-experiments/00802-.../inputs/pv_live/` (15 areas,
  2020-10-01 to 2026-05-31, 0 missing half-hours, no duplicates, no night values at 22:00 to 02:59
  UTC, June peak at 12:00 UTC, sum of 14 areas over national 1.025 median); `validation.json`
  beside it. Licence read from PV_Live's page: CC BY 4.0.
- Code written and unit-tested (28 CPU tests), ruff and ty clean. A CPU smoke of each arm
  (`--smoke --max-epochs 1 --limit-days 40`) ran under `.claude/scratch/e00802_smoke`; no GPU used.
- `e00802_lookahead.py --smoke` passed on the real rows (only the PV pair is post-origin).

## Next

1. Manager runs the Opus code review and fixed-code review, then records `code_review` and
   `fixed_code_review` markers (recorded by `gate_record.py`, which hashes this folder's top-level
   `.py` files; the gate separately pins experiment 799's files to their main-branch sha256).
2. Real look-ahead run (no `--smoke`) writes `lookahead/pv_live.json`; GPU smoke
   (`e00802_launch.py smoke --smoke`), then the `smoke_review` marker.
3. Stage A (`e00802_launch.py A`), `e00802_score.py --mode screen`, then stage B and
   `--mode final`.

## State after stage B (2026-12-14)

- Stages A and B finished (258 chains, 0 failed, 2.48 GPU-process-hours); `scores/verdict.json` says
  `supported`. `post/e00802_report.py` prints the page's numbers and draws its four figures.
- The page is written. Next: a Sonnet review of the page against the printed report, a prose review,
  then a draft PR; report the PR number and head to the manager. No GPU process runs; cores 14 to 19
  are free.
