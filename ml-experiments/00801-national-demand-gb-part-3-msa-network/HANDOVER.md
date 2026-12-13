# Experiment 801 handover

**State: the code is written and tested on CPU. No chain has been trained, no GPU was used, and no
review marker exists.** The plan is `docs/ml-experiments/00801-national-demand-gb-part-3-msa-network/result.md`.

## What exists

- `e00801_settings.py`, `e00801_paths.py`: arms m, q, k; stages screen (36 chains), main (111), and
  comparison (222, approval-gated); stop lines 5, 15, 18 (screen plus main), and 26 GPU-process-hours.
- `e00801_gate.py`: review markers (`code_review`, `fixed_code_review`, `smoke_review`), code
  fingerprint, exit codes (gate 5, chain failed 6, GPU busy 7, stop line 8, phase refused 9).
- `e00801_world.py`: the dense world, per-token vintage visibility, day types, placebo draw,
  history weather rule, frame builder. Needs no `torch`.
- `e00801_model.py`, `e00801_train.py`, `e00801_chain.py`: the network, the batch assembly, one
  chain. These three import `torch`.
- `e00801_launch.py`: one GPU process, time log, stop lines, "fits starting" line, phase refusals.
- `e00801_lookahead.py`: the look-ahead check on the real tables (writes `lookahead/09utc.json`).
- `e00801_score.py`, `e00801_report.py`: screen and final scoring, text report.
- Tests: `test_e00801_world.py`, `test_e00801_code.py`, `test_e00801_network.py` (torch only).

## Next steps, in order

1. A fresh reviewer reads the code (Opus per the manager's brief) and writes `review/code_review.json`.
2. Fix the findings, then a second review of the fixed code writes `review/fixed_code_review.json`.
3. Run the smoke chain on the real device (`e00801_chain.py ... --smoke --max-epochs 1 --limit-days 60`
   for each arm), then `e00801_score.py --smoke`; then write `review/smoke_review.json`.
4. Run the launcher, stage `screen`, then `e00801_score.py --mode screen`; stage `main` starts only
   if `scores/screen.json` says `advance`. Stage `comparison` needs the manager's
   `approvals/comparison.json`.

## Commands

```bash
source <env>   # DATA_PATH_INTERNAL, dummy NGED_S3_*, PYTHONPATH from e00801_paths.py
.venv/bin/python -m pytest ml-experiments/00801-national-demand-gb-part-3-msa-network   # CPU
# the torch tests need the production venv: <production venv>/bin/python -m pytest ...
```

## Known open points

- The real-data look-ahead passed (`lookahead/09utc.json`); rerun it after any edit to the world.
- `pre-commit`'s `ty` hook fails on 400 diagnostics in other experiments' files; `ty check` on this
  folder alone is clean.
- `pyproject.toml` gained three `import-not-found = "ignore"` entries (chain, model, train), the
  same torch override the earlier experiments use.
