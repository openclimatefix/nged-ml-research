# Experiment 801 handover

**State: the code is written, tested on CPU, and fixed after the first code review. No chain has
been trained, no GPU was used, and no review marker exists.** The plan is
`docs/ml-experiments/00801-national-demand-gb-part-3-msa-network/result.md`. The triage of the first
review, finding by finding, is `REVIEW_TRIAGE.md` in this folder.

## What exists

- `e00801_settings.py`, `e00801_paths.py`: arms m, q, k; stages screen (36 chains), main (111), and
  comparison (222, approval-gated); stop lines 5, 15, 18 (screen plus main), and 26 GPU-process-hours.
- `e00801_gate.py`: review markers (`code_review`, `fixed_code_review`, `smoke_review`), the pinned
  sha256 of the 14 imported files of experiments 799, 778, 713, 559, and 397 (commit 66ce4d657), the
  chain fingerprint (`CHAIN_FILES` plus those imports) and the look-ahead fingerprint (`LOOKAHEAD_FILES`
  plus those imports), exit codes (gate 5, chain failed 6, GPU busy 7, stop line 8, phase refused 9).
- `e00801_world.py`: the dense world, per-token vintage visibility, day types, placebo draw, history
  weather rule, frame builder. Needs no `torch`. A history row exists when its weather is complete;
  its demand tokens are visible one by one, so a GSP group's newest rows keep their weather.
- `e00801_model.py`, `e00801_train.py`, `e00801_chain.py`: the network, the batch assembly, one chain.
  These three import `torch`. A non-finite loss raises `FloatingPointError` and fails the chain. A smoke
  chain takes the test-month path on its validation rows (`smoke_test_rows`).
- `e00801_launch.py`: one GPU process, time log, stop lines, "fits starting" line, phase refusals. A
  real stage needs `lookahead/09utc.json` with `limit_months` null and the current look-ahead fingerprint.
- `e00801_lookahead.py`: the look-ahead check on the real tables (writes `lookahead/09utc.json`, which
  records `limit_months` and `fingerprint`).
- `e00801_score.py`, `e00801_report.py`: screen and final scoring (sensitivity resamplings for every
  planned contrast; the screen skips unfinished chains and counts them as failed), and the text report
  of the nine fixed slices and the decile table.
- Tests: `test_e00801_world.py`, `test_e00801_build.py`, `test_e00801_code.py`, `test_e00801_score.py`,
  `test_e00801_launch.py` (no `torch`), and `test_e00801_network.py`, `test_e00801_train.py` (torch only).

## Next steps, in order

1. A second Opus review of the fixed code writes `review/fixed_code_review.json`.
2. Run the smoke chain on the real device (`e00801_chain.py ... --smoke --max-epochs 1 --limit-days 60`
   for each arm), then `e00801_score.py --smoke`; then write `review/smoke_review.json`.
3. Run the launcher, stage `screen`, then `e00801_score.py --mode screen`; stage `main` starts only
   if `scores/screen.json` says `advance`. Stage `comparison` needs the manager's
   `approvals/comparison.json`.

## Commands

```bash
source <env>   # DATA_PATH_INTERNAL, dummy NGED_S3_*; PYTHONPATH=$(python e00801_paths.py)
.venv/bin/python -m pytest ml-experiments/00801-national-demand-gb-part-3-msa-network   # CPU, no torch
# the torch tests need an environment with torch: /home/jack/dev/nged-substation-forecast/.venv/bin/python
#   -m pytest -p no:cacheprovider ml-experiments/00801-national-demand-gb-part-3-msa-network
```

## Known open points

- Rerun `e00801_lookahead.py` (full window, CPU, about 15 minutes) after any edit to
  `e00801_world.py`, `e00801_settings.py`, or `e00801_lookahead.py`; the launcher refuses a stale report.
- `ty check ml-experiments/00801-*/` is clean without options: `pyproject.toml` puts the folders of
  experiments 799, 713, 559, and 397 on `extra-paths`. The repository's pre-commit `ty` hook fails on
  diagnostics in other experiments' files.
- `pyproject.toml` has three `import-not-found = "ignore"` entries (chain, model, train), the same
  torch override the earlier experiments use.
- The plan states the measured count of late-committed ENS runs: none before June 2026, so the rule
  drops no history row of a development fold.
