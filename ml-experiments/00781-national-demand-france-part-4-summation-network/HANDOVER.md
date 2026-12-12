# Experiment 781 handover

**Every phase has run, and the write-up is finished with the verdict "inconclusive"; an audit is
pending.** Two Opus code reviews and a smoke review wrote their markers, then the look-ahead test,
the measure, screen, and main phases (216 chains, none failed, 0.70 CPU-process-hours), the scoring,
the report, and the export ran on 12 December 2026. The write-up is
`docs/ml-experiments/00781-national-demand-france-part-4-summation-network/result.md`, status
`finished`, with the six figures beside it.

**What remains:** the audit (triggers 2 and 5 fired: every point estimate goes against the
prediction, and the nested arm `F` beats `N`), a review of the write-up against
`logs/run.log`, the prose review, and the draft PR. The audit's findings replace the placeholder in
the write-up's Checks list. No script may be edited or rerun, because the review markers hash
every script.

## Order of work after the code review

1. An Opus reviewer reviews the code. Fix the findings, triage the rejected ones in the PR body,
   and write `review/code_review.json` (the body `python e00781_gate.py hashes` prints, or
   `ml-experiments/gate_record.py record`).
2. A fresh reviewer re-reviews the fixed code, limited to the diff if the first review found
   little; write `review/fixed_code_review.json` with the new hashes.
3. Smoke test on the real files, writing only under `.claude/scratch/e00781_smoke`:
   `e00781_launch.py smoke --smoke --workers 3`, then `e00781_lookahead.py --smoke`,
   `e00781_score.py --smoke`, and `e00781_report.py --smoke`. Check one network chain of each arm
   and the scaled sum's chain, the held-out scores, and the figures.
4. A reviewer reads the smoke output; write `review/smoke_review.json`.
5. `e00781_lookahead.py` on every development fold and seed (writes `lookahead/counts.json`).
6. `e00781_launch.py measure --workers 1`: one chain per arm, with the projected process-hours in
   `logs/measure.json`. Send the manager a "fits starting" line with the fit count (216), the
   projection, the memory cap, and the cores.
7. `e00781_launch.py screen --workers 6`, then `e00781_score.py --mode screen` (writes
   `scores/screen.json`, interim).
8. `e00781_launch.py main --workers 6` (refuses unless the screen advanced), then
   `e00781_score.py --mode final`, `e00781_report.py`, and `e00781_score.py --mode export`.
9. Write up, review the write-up and its prose, and open the draft PR.

The projection before measuring is about 15 seconds per chain on one CPU core, so about 0.9
CPU-process-hours for the 216 chains; the stop line is 3 process-hours on any device. Every phase
writes each chain's device, start, and end to the time log under `logs/`.

## Command

Run every script from the worktree root inside this scope (cores 24 to 29, 16 GB, one BLAS
thread), with the earlier experiments' folders on `PYTHONPATH`:

```bash
export DATA_PATH_INTERNAL=/path/to/shared/data NGED_S3_BUCKET_URL=https://example.com \
  NGED_S3_BUCKET_ACCESS_KEY=dummy NGED_S3_BUCKET_SECRET=dummy
D=ml-experiments/00781-national-demand-france-part-4-summation-network
PYTHONPATH=$(uv run --no-sync python "$D/e00781_paths.py") \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
systemd-run --user --scope --quiet -p MemoryMax=16G -p MemorySwapMax=0 -p AllowedCPUs=24-29 \
  uv run --no-sync python "$D/e00781_launch.py" screen --workers 6
```

On the GPU, add `--device cuda --gpu-share-gb <slot GB>` and one `--allow-gpu-pid <pid>` for each
GPU process the manager approved; the launcher refuses any other GPU process (exit 7) and logs each
sharing to `logs/gpu_sharing.jsonl`.

## Exit codes

- 5: a review marker is missing or a script hash changed, or a sealed month was asked for.
- 6: a chain failed; `s<seed>.failure.json` beside its folder holds the traceback.
- 7: the GPU holds a process that was not allowed.
- 8: the stop line of process-hours was reached.
- 9: the phase was refused (the screen did not advance, or the arguments are wrong).
