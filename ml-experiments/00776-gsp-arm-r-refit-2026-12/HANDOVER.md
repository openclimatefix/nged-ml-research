# Experiment 776 handover (written 2026-12-08)

State: plan committed; gate P0 passed (gate/bundle_2026-10 equals experiment 740's fixtures, max diff 0.0);
inputs built under data/ml-experiments/00776-*/ (frames, inputs/, work/ CAMS to 2026-12-08 00:00);
`e00776_run.py fit import-check` passes. Refit time: 2026-12-08 00:00 UTC (E00776_REFIT_TIME).
Gate: experiment 740's marker was stale; the maintainer approved (chat, 2026-12-09) experiment 776's own marker. Two read-only
Sonnet verdicts (gate_verdict.md NOT PASS on one path hunk, gate_verdict_2.md NO CALL PATH) are the marker's basis;
`e00776_run.py mark code_review V1 V2` wrote data/.../00776-*/reviews/code_review.json (mine.REVIEWS_DIR patched to 776's folder).
Marker is stale if any hashed script (740 folder, closure, src/studies, 776's own .py under the folder? no: only 740's folder) changes.
smoke_review marker still needed for real GPU fits: write it the same way (`mark smoke_review V1 V2`) only after the smoke passes.
Smoke: ml-experiments/00776-*/smoke.sh (log data/.../logs/smoke.log) was running on 2026-12-09 (pretrain-wt, step2, fit, readout
validation, 1 epoch each, scratch root .claude/scratch/e776_smoke). Check its log for errors before anything else.
Reports go to session_01VHhfgwtHaiuKdn6S1Zqnpp (manager): fits started, fits finished, PR open, merged.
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
Do not run `gh pr ready`; ask the manager. Draft PR not yet opened.
