# Experiment 776 handover (updated 2026-12-09)

Done: plan; gate P0 (identical fixtures); inputs; fits; bundle data/.../00776-*/bundle/2026-12 (reference_check PASSED);
comparison e00776_compare.py -> data/.../00776-*/compare.json (old 2026-10 weights on new raw rows vs new weights; in-sample, 5 fixture origins).
Refit time 2026-12-08 00:00 UTC; env: DATA_PATH_INTERNAL, dummy NGED_S3_*, E00776_REFIT_TIME, E00776_TEST_FROM=2026-12-01.
Reports go to session_01VHhfgwtHaiuKdn6S1Zqnpp (manager). Fits started/finished lines already sent? check transcript; PR lines not yet.
Next: write result.md (finished; fix plan claim: 740 frames use production smooth _upsample_nwp_to_half_hourly; disclose both gate
verdicts + marker basis, CAMS top-up, code-review findings 4,5,6,8,9, in-sample caveat, old-bundle December inputs beyond its knots);
delete the 776 row in themes/production-reference-and-best-guess/plan.md; experiment_tables.py --check; pymarkdown; pre-commit;
merge origin/main; DRAFT PR (no closing keyword; 'Problems caused by the move'); one Sonnet review of write-up; ask manager to mark ready
(never `gh pr ready`); merge after green CI. Then issue 1741 comment; summary to session_01VHhfgxdZLTLGVYRgea23t2; tidy .claude/scratch.
