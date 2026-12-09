# Experiment 777: fourth Opus code re-check (commit 40edcfb91, diff from e40a0092f)

**Verdict: PASS. The diff fixes N2 and minor 1 of the third review (`code_review_opus_round3.md`)
and adds no blocker or major finding.** The re-check covered only `git diff e40a0092f..HEAD`, which
changes `e00777_capacity.py` and `e00777_common.py` and adds the round-3 review file.

The reviewer ran `ruff check`, `ruff format --check`, and `ty check` on the folder (all clean), and
a CPU reproduction of a re-run after a power-store version change. No fit ran.

## N2, re-verified

- **The saturation stamp no longer holds the Delta version.** `write_saturation` builds its stamp
  from the CAMS file's hash and `sites_token()`, the SHA-256 of the PV site list.
  `power_and_sites_token` is gone, and no caller of the old name remains.
- **The version goes into the sidecar for information only.** `stamp_outputs` now takes
  `extra: dict[str, object] | None` and passes it to `e745_paths.write_stamp(extra=)`, which merges
  the key `power_version` into the sidecar's JSON. The key cannot overwrite the `stamp` key.
- **A re-run after a version change skips without raising.** The reviewer wrote two dummy outputs
  in a temporary folder and stamped them with the real stamp and `power_version` = 698. The real
  store is at version 703. `claimed` then printed "exist with this stamp; the stage is skipped" and
  returned False. A stamp with one character changed still raised `RefuseOverwriteError`, so the
  refusal path still works.
- **No later comparison reads the `extra` field.** `e745_paths.claim` reads only `.get("stamp")`
  from a sidecar. No other `json.loads` in the folder reads a `.stamp.json` file. The other JSON
  readers load histories, `gates.json`, the summary, the labels, and the GPU running records.
  Nothing outside the folder reads `power_version`.

## No other stamp holds a moving-store version

The reviewer grepped every stamp and hash site in the folder:

- `e00777_capacity.stage_stamp`: the stages `gates`, `estimates`, and `deliverable` hash only this
  experiment's own parquet and JSON outputs.
- `e00777_capacity_known_answer.py`: the stamp hashes `update_days.parquet`.
- `e00777_identifiability.stage_stamp`: hashes this experiment's own fit outputs.
- `e00777_fit.py`: hashes experiment 745's per-farm solar input parquets, the frozen tolerances
  file, and, for arm F, `gates.json` and the refit rows. All are fixed files.
- `e00777_predict_pb.py`: hashes arm R2's table and network state.

The only `DeltaTable(...).version()` call left is `power_version()`, whose result goes only to
the sidecar.

## Minor 1, re-verified

`gpu_fit` writes `train_seconds` and `predict_seconds` with `:.3f`. `e00777_ledger.py` reads both
columns through `pl.read_csv` as floats, so a ledger that mixes rows at 0.1 s and 0.001 s parses
the same way.

## New minor (not blocking)

1. **`power_version()` now runs after the outputs are written and before their stamps.** If the
   Delta read failed at that moment, the outputs would sit without a stamp, and the next run would
   refuse them. The recorded version is also the version at write time, which can be newer than
   the version the stage read. Both effects are unlikely, because the stage has just read the same
   local store, and the version is informational. **Fix, if wanted:** read the version once at the
   start of `write_saturation` and pass that value to `stamp_outputs`.

Round-3 minor 2 (`e00777_phases.sh:25` over 100 characters) is untouched and cosmetic.

## Reuse

`git diff e40a0092f..HEAD` touches no reused file, no `pyproject.toml`, and no `uv.lock`. Their
SHA-256 values equal round 2's and round 3's list. **`e00745_score.py` is still not imported and
was not read.** It must be read in full before `e00777_score.py` imports it.

## SHA-256 of every changed file

```text
f5b15a7100caac108b1691dc3d7b811e03d7d40be32dded939539ca280f196a1  e00777_capacity.py
2af27e54ecc3fcf3a5ffa62b83ccd430e8d4658144bf10ecf1a07391f63af0e8  e00777_common.py
```

The other code files keep round 3's hashes.
