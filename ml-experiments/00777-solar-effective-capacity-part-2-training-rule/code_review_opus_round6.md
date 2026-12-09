# Experiment 777: sixth Opus code review (diff 9926c24e9..c516880fa)

**Verdict: PASS. No blocker or major finding; five minor findings, none of which changes a number
or lets a later arm fit after a stop in a full run.** The review covers the reproduce phase
(`e00777_reproduce.py`, new), exit code 7 in `e00777_phases.sh` and `e00777_common.py`, the stop
threshold and stamp additions in `e00777_tolerances.py`, and the plan edits in `result.md`.

## Checks run

- `ruff check`, `ruff format --check`, and `ty check` on the experiment folder: clean. `bash -n
  e00777_phases.sh`: clean.
- `e00777_tolerances.py --print-only` (CPU, 4 minutes): all-seeds daylight CRPS 3.103156, B
  6.7086%, sd_crps 0.005128, `reproduction_tolerance_crps` 0.029009, `reproduction_stop_crps`
  0.021756. The data folder held no new file and no failure record afterwards.
- In-process, on experiment 745's PM30 tables (read-only): `table_differences` gives 0.0 MW for a
  table against itself and 4.79 MW maximum, 0.103 MW mean between seeds 100 and 101; a pair from
  two different refits raises "rows differ". `decide` exits 7 when `stops` is true and returns
  otherwise.

## Findings against the brief

1. **The stop rule matches the plan.** `reproduction_stop_crps` is 3 sqrt(2) times the seed sd
   (0.0218); K5's label passes at |deviation| <= 4 sqrt(2) times the seed sd (0.0290); the script
   asserts stop < tolerance and stops on |deviation| > stop, so a deviation between 0.0218 and
   0.0290 stops although K5 would pass. In `e00777_phases.sh`, `step` passes the exit code to
   `finish`, which writes a `reproduction-stop` time-log line, logs "tell the manager", and runs
   `exit 7` before the estimates, fit_F_E, and fit_D_C blocks.
2. **The scoring rebuilds R2 exactly as PM30 was rebuilt.** `tol.build_cube` and `tol.scores` run
   on R2's 90 tables with equal seed weights, on the same 434,600 headline rows and 477 farm-days,
   and the deviation is taken from the frozen `all_seeds_crps` computed by the same code. R2's
   smoke tables have the same schema as PM30's (Int32 id, UTC microsecond datetimes). Every read of
   experiment 745's and 775's folders is a `read_parquet` or a hash; the only writes are
   `checks/reproduce.json` and its stamp in this experiment's data folder.
3. **A rerun reproduces the exit code.** The stamp hashes the code of five reused modules and the
   three 777 scripts, plus every R2 and PM30 table, both experiment 775 score tables, and the
   frozen tolerances. With the same stamp the script reads the stored JSON and calls the same
   `decide`. A half-written output (JSON without its stamp) raises `RefuseOverwriteError`, exit 3.
   `require_marker(phase="reproduce", data_files=(FROZEN_TOLERANCES,))` makes the marker hash
   `frozen_tolerances.json` too.
4. **Exit code 7 is distinct** from 3, 4, 5, 6, 8, and 9.
5. **Phase order and smoke.** The order is tolerances, saturation, known_answer, identifiability,
   fit_R2_TA, reproduce, estimates, fit_F_E, fit_D_C, predict_pb, deliverable. The reproduce block
   is guarded by `((!SMOKE))` and the script also returns early under `IS_SMOKE`, so the smoke run
   is unchanged apart from needing a fresh `smoke.ok`, because every marker must now list
   `e00777_reproduce.py`.
6. **No new look-ahead or leakage.** The phase scores stored forecasts on fixed rows and fits
   nothing; the stop threshold was frozen from PM30's seeds before any R2 score exists (no
   `frozen_tolerances.json`, no `fits/R2` in the real data folder yet).
7. **Plan prose.** The decision rule, the design note, the "R2 against PM30" verdict bullet, the
   controls paragraph, the reuse paragraph, and the file list now agree. No "stops nothing"
   statement remains; the triage row X3 is historical. One contradiction remains (minor 1 below).
8. **Reuse.** `pyproject.toml`, `uv.lock`, and every reused file of experiments 618, 666, 742, 745,
   and 775 are unchanged in git since 40edcfb91, and their SHA-256 equal those recorded in rounds 2
   to 5.

## Minor findings

1. `result.md`, the time-log paragraph ("The phases are: ..."), still lists the reproduction check
   after "fit D and C". The code and four other passages put it after R2 and TA and before arm F's
   estimates. Move it in the list.
2. `PHASES` in `e00777_common.py` lists `reproduce` after `fit_D_C`. Nothing reads the tuple except
   a docstring, but it should match `e00777_phases.sh`.
3. The exit-code distinctness assertion in `e00777_common.py` does not include
   `REPRODUCTION_STOP_EXIT_CODE`. The value is distinct today; add it to the set and change 6 to 7.
4. The halt relies on running the phases in sequence. `e00777_phases.sh estimates fit_F_E fit_D_C`
   selected explicitly after a stop would run, because no later phase reads
   `checks/reproduce.json`. Before the fit_F_E marker is written, add a check in the non-smoke
   estimates, fit_F_E, and fit_D_C blocks that `checks/reproduce.json` exists with `stops` false.
5. `table_differences` runs before `reproduce.json` is written. A row mismatch exits 3 without
   recording the CRPS deviation already computed. Both outcomes halt the run; write the deviation
   first, or compute the table differences before the cube.

## Changed-file SHA-256

```text
338762a642c854dce326451323a27e939de9462eef647d316976f339fde2fabd  e00777_reproduce.py
1dd0d671d48b85c5986f92cb264682543056a88c6dff6497a9f89f0ec9fc29e5  e00777_tolerances.py
5506610a56df5a5b74eda37e04260fc857ba38a909a310797960713153ba48ac  e00777_common.py
a851b5681da13ab81baea2cdb1350b21fe196b1234d02f36a1b7a7606d484fb8  e00777_phases.sh
40e8ed55978aa0e86c46b4c9e8c23ef5c0fec0f074dd462cee25070b930fe9c9  docs/ml-experiments/00777-*/result.md
```
