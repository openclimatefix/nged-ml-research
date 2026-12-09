# Experiment 777: third Opus code review (commit e40a0092f, diff from febde0ed4)

**Verdict: FAIL, on one new major finding that the fix for minor 4 introduced.** N1 and minors 1,
2, 3, 5, and 6 of the second review (`code_review_opus_round2.md`) are fixed, and N1 was re-verified
by a run. The new saturation stamp includes the cleaned power store's Delta version. That version
changes every few hours, so a re-run of `e00777_phases.sh` refuses at its first phase. The fix is
small, and a Sonnet re-check of that diff then suffices for a PASS.

The reviewer ran `ruff check`, `ruff format --check`, and `ty` on the folder (all clean), the
quadrature self-test (all 5 passes), the known-answer test with `--synthetic` (2.5 minutes on the
CPU), `smoke_rates` on a crafted ledger, and `power_and_sites_token` on the real store. No fit ran.

## Blocker

None.

## Major

**N2. The saturation stamp changes whenever the power store gets a new Delta version, so a re-run
refuses at the saturation phase.** `e00777_capacity.py:154-158` puts `power_version=<Delta
version>` into the stamp of `saturation.parquet` and `update_days.parquet`. The store at
`NGED/cleaned_power_time_series.delta` is at version 703. Its history shows a `WRITE` and a
`VACUUM` every 6 to 12 hours (versions 648 to 703 between 2026-12-04 and 2026-12-09). Neither kind
A `VACUUM` commit changes no rows. The saturation stage reads rows only up to a fixed end date
(`:190`), so a `WRITE` of recent data probably leaves those rows unchanged. `write_saturation` checks its claim before computing anything. On a run after a new
version, `e745_paths.claim` raises `RefuseOverwriteError` ("Delete it ... by hand"), and the step
exits 3. A run of `e00777_phases.sh` with no phase named re-runs saturation first. The script is
meant to resume that way after an exit of 4 (GPU busy), 8 (budget), or 9 (load wait), so a resume
the next day fails at the first phase. Deleting the outputs, as the message says, writes new
`saturation.parquet` bytes. Every later stage hashes those bytes, so each one then refuses in turn.
**Fix:** take the version out of the stamp's identity. Either record it in the sidecar through
`e745_paths.write_stamp(..., extra={"power_version": ...})`, or hash the power rows that the stage
actually reads, which stay fixed. Keep the PV site list's hash in the stamp: `pv_sites()` is a
fixed file.

## Minor

1. **The ledger rounds training seconds to 0.1 s, coarser than one smoke epoch of R2 or TA.**
   `gpu_fit` writes `train_seconds` with `:.1f` (`e00777_common.py`). One epoch of R2 or TA on the
   50,978 smoke rows takes about 0.06 s, from experiment 745's 1.2 µs a row-epoch. The 2-epoch
   minus 1-epoch difference is therefore 0.0 s (the code falls back to the total rate, which
   over-projects) or 0.1 s (2.0e-6 s a row-epoch, about 1.6 times too high). Both errors are
   fail-safe. An under-projection needs a true difference near 0.15 s and is at most about 30%. The
   per-fit stop line still holds. The capacity arms' epochs are slower, so their difference is
   resolved better. **Fix, if wanted:** write the ledger's seconds with `:.3f`, or read
   `train_seconds` from the fit histories, which keep full precision.
2. `e00777_phases.sh:25` runs past 100 characters. The line is cosmetic.

## Second-round findings, re-verified

- **N1.** `rates[penalty]` is now the largest per-farm rate, `TUNE_SHUFFLES` is 40, and the
  per-farm, per-penalty table prints before any `run_part` call. The plan (`result.md:590-592`)
  says the limit holds at every tuned farm. The `--synthetic` run printed this table:

  | Penalty | A | B | C | Largest |
  |---|---|---|---|---|
  | 3 | 0.74 | 0.46 | 1.23 | 1.23 |
  | 5 | 0.10 | 0.10 | 0.14 | 0.14 (chosen) |
  | 8 | 0.00 | 0.00 | 0.02 | 0.02 |

  The rates are false steps a year, over 40 shuffles per farm. The run chose penalty 5. On the
  test part, its rates were 0.18, 0.73, and 0.34 false steps a year at farms A, B, and C. Bars 1,
  2, and 3 pass, with a test coverage of 0.933 at k = 2.0.
- **Minor 1.** The smoke test runs every fitted arm at 2 epochs and again at 1 epoch (variant
  `one_epoch`, phase `smoke`, writing under `identifiability/one_epoch/`). The paths do not
  collide, because each state file name carries `<arm>_one_epoch`.
  `smoke_rates` groups by the arm before the first underscore. It joins the 2-epoch and 1-epoch
  means on the same `train_rows`, takes their difference over the rows, and keeps only a positive
  difference. Otherwise it falls back to the largest total rate per row per epoch. On a crafted
  ledger, the rates came out as expected, and the fallback fired for a difference of zero. The
  `TA_margin_1` fit is the first fit of its process, so it is dropped, and `PM30_in_process` maps
  to `PM30`, which no projection reads. The identifiability fits train on two farms, so their
  `train_rows` differ from the smoke rows and they never join. `project` returns at once under
  `--smoke`, so the smoke test never runs `smoke_rates`. Minor 1 above applies.
- **Minor 2.** The `e00777_fit.py` docstring now says 64-bit, and `QUANTILE_CHUNK`'s docstring sits
  under `QUANTILE_CHUNK`.
- **Minor 3.** `e00777_ledger.main` calls `require_marker` for `fit_R2_TA`, `fit_F_E`, or `fit_D_C`,
  from the first arm. That arm's pair belongs to one phase in every call in `e00777_phases.sh`.
- **Minor 4.** The stamp now hashes the CAMS file, the PV site list, and the power store's version.
  This fix is the cause of N2.
- **Minor 5.** The table now reads 4.2 to 12.9 and 6.3 to 19.2, and the bolded lead reads 4.2 to
  12.9. These figures match 4.24, 12.92, 6.30, and 19.18, rounded.
- **Minor 6.** The module docstring says "10% per 3 years ... about 9.3% by the end of the 2.8-year
  test part", and `planted` follows that reading.

## Reuse

`git diff febde0ed4..HEAD` touches no reused file, no `pyproject.toml`, and no `uv.lock`. Their
SHA-256 values equal round 2's list. **`e00745_score.py` is still not imported and was not read.**
It must be read in full before `e00777_score.py` imports it.

## SHA-256 of every changed file

```text
d39645ac0b47f70a87986238dcceabcf29816c38560c611245aa1a8675d7dbc3  e00777_capacity.py
0c769ce67a396af5f6e4940e8011b5ae3c2adc8d0b18d1a191e3601c35073b02  e00777_capacity_known_answer.py
8c8ceec0bfb0c3d7bf12e54b2870f142f8499b4783925becf4b9d8bdd36474dc  e00777_fit.py
8b2ee94ac5573f4cb61e8cd4cc5b660f8fa8cb05411b840e057514baaa99e9c4  e00777_ledger.py
8825ef1e017c41515578229c851d799da6d86913177e4a135d192fc0899a7ab6  e00777_phases.sh
c8654458c36e0c0d0d53468145a057eb00d66fe436103afbdf5f85fd92137c32  e00777_quadrature.py
b5633c443cb3d33faefe99d5e732f01f1d5c23d62133b7943ae59cb8761d4cde  docs/ml-experiments/00777-*/result.md
```

The files this diff leaves alone keep round 2's hashes: `e00777_common.py`,
`e00777_identifiability.py`, and `e00777_predict_pb.py`.
