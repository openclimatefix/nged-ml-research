# Experiment 776 handover (written 2026-12-08)

State: plan committed; gate P0 passed (gate/bundle_2026-10 equals experiment 740's fixtures, max diff 0.0);
inputs built under data/ml-experiments/00776-*/ (frames, inputs/, work/ CAMS to 2026-12-08 00:00);
`e00776_run.py fit import-check` passes. Refit time: 2026-12-08 00:00 UTC (E00776_REFIT_TIME).
Blocker: experiment 740's code_review marker is stale (4 files, docstring/helper edits only). Manager chose
option 1: a read-only Sonnet agent re-checks the diffs in .claude/scratch/e776_gate_diffs.patch; verdict file
goes in this folder (gate_verdict.md); only on a pass write 776's own markers (needs wrapper patch
mine.REVIEWS_DIR = ROOT/"reviews" and a `mark` subcommand). If the classifier denies it, stop and tell the manager
(session_01VHhfgwtHaiuKdn6S1Zqnpp).
Next commands (worktree root; env: DATA_PATH_INTERNAL=/home/jack/dev/nged-substation-forecast/data, dummy NGED_S3_*,
E00776_REFIT_TIME=2026-12-08T00:00:00+00:00, E00776_TEST_FROM=2026-12-01):
1. smoke: ml-experiments/00776-*/smoke.sh (writes .claude/scratch/e776_smoke; log in data/.../logs/smoke.log)
2. real fit: scoped.sh 16G e00776_run.py fit {pretrain-wt,step2,fit} --arm R --seeds 0 1 --months 2026-12 ; then
   `fit readout --rows test --arm R --months 2026-12 --seeds 0 1` (13-level GPU readout, needed by bundle stored_gap)
3. fit origin-test; bundle: e00776_run.py bundle --month 2026-12 --out data/.../bundle/2026-12 --contrasts
   data/ml-experiments/00740-*/scores/test/contrasts.json ; then e00776_finalise.py BUNDLE --refit-time <same>
   (export from a clean commit).
4. Checks: reference_check.py; day-ahead median difference vs 2026-10 bundle on fixture origins; scores vs cleaned
   readings over newly covered weeks (in-sample); series 28 median bias; write result.md (plan claim fix: 740's frames
   use production's smooth _upsample_nwp_to_half_hourly, not step-held); theme plan row; PR draft; ask manager to mark ready.
5. Comment on production issue 1741; summary to session aa8e26 ("Epic v1.0 next task").
Caveats to write: findings 4,5,6,8,9 of the code review (see PR); CAMS top-up added raw CSVs to the shared CAMS folder;
hidden-power leakage gate needs mine.SMOKE_MONTH patch (applied in wrapper) and was not yet run.
Manager id for reports: session_01VHhfgwtHaiuKdn6S1Zqnpp.
