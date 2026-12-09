# Experiment 777: second Opus code review (commit febde0ed4)

**Verdict: FAIL, on one major finding that is a one-line fix.** The blocker B1 and the seven majors
of the first review (`code_review_opus.md`) are fixed, and each fix was re-verified here by a run,
not taken from the implementer's notes. One new defect remains: the known-answer test tunes the
change-point penalty on the mean false-step rate over farms, while bar 2 requires the rate at every
farm. On the synthetic farms that mismatch alone makes bar 2 fail. Fix N1 below before the
`known_answer` phase runs; a Sonnet re-check of that diff then suffices for a PASS.

The reviewer ran `ruff`, `ruff format --check`, and `ty` (all clean), the quadrature self-test (all
5 passes), the two-refit check on the CPU, an independent Monte Carlo check of the quantiles, a
CPU-against-GPU comparison of the quantiles (a few seconds of GPU time, no fit), the marker gate on
crafted markers, and a sensitivity run of the known-answer test's penalty tuning. No fit ran.

## Blocker

None.

## Major

**N1. The penalty tuning reads the mean over farms, but bar 2 reads every farm, so bar 2 fails by
construction.** `e00777_capacity_known_answer.py:420-428` sets `rates[penalty]` to the mean of the
per-farm false-step rates, then takes the smallest penalty whose mean is at most 1 a year. Bar 2
(`:463-476`) passes only when the rate is at most 1 a year at every tested farm. The tuning
therefore picks the penalty at which the noisiest farm is above the limit. The reviewer reran the
synthetic farms with 40 shuffles per farm and penalty:

| Penalty | Farm A tune / test | Farm B tune / test | Farm C tune / test | Mean of tune |
|---|---|---|---|---|
| 3 | 0.75 / 0.66 | 0.46 / 1.74 | 1.08 / 1.20 | 0.76 (chosen) |
| 5 | 0.09 / 0.13 | 0.05 / 0.74 | 0.17 / 0.29 | 0.10 |
| 8 | 0.00 / 0.00 | 0.00 / 0.14 | 0.01 / 0.03 | 0.00 |

The rates are false steps a year. The synthetic noise is independent and normal, so every step
found is false. At the chosen penalty of 3, farms B and C fail bar 2 (the implementer's run gave
1.67 and 1.22); at 5, every farm passes with room. **This is a code defect, and it needs a plan
clarification.** The plan's tuning sentence (`result.md:590-591`, "keeps false steps at or below 1
a year") does not say whether the limit applies pooled or per farm. Bar 2, which the tuning exists
to meet, says "at every tested farm". **Fix:** `rates[penalty] = max(per_farm)`, and set
`TUNE_SHUFFLES` to 40 to match bar 2. Record in the plan that the tuning limit holds at every tuned
farm. **The real run's tuning step must** print the per-farm, per-penalty rate table before the
test part is scored, choose the smallest penalty whose largest per-farm rate is at most 1, and
change nothing after bar 2 is seen. If the `known_answer` phase ran first, its outputs would be
stamped, and the corrected code would refuse to overwrite them.

## Minor

1. **The pair projection can over-project and refuse a pair that fits.** `e00777_ledger.py:33-53`
   takes each arm's training rate from a smoke fit of 50,978 rows (farm A, 2025-09-01) and 1
   epoch. Experiment 745's PM30 fits ran at about 1.2 µs a row-epoch (28 s for 1,203,317 rows and
   20 epochs), so a smoke epoch takes about 0.06 s. A fixed cost per fit of 0.1 s therefore triples
   the rate. The fixed cost includes building the tensors, the network, and the optimiser, and
   saving the state. At three times the high end, arms D and C alone project to about 20
   GPU-process-hours. Half the smoke rows sit in the stopping window, which costs only a forward
   pass, so the bias partly cancels. The error is fail-safe (exit 8, then the manager). **Fix:**
   run the smoke fits with `--epochs 2` and take the rate from the time difference between epochs.
   Otherwise, compare a refused projection with the plan's table before asking the manager.
2. **Two docstrings disagree with the code.** `e00777_fit.py:30-31` says the quantiles bisect in
   32-bit on the GPU; the code passes `torch.float64` (`:480`). `e00777_quadrature.py:74-76`
   places the docstring of `QUANTILE_CHUNK` under `NARROW_FACTOR`.
3. **`e00777_ledger.py` has no `require_marker`.** It runs only inside a phase that has passed its
   marker, so nothing runs unreviewed. A call would still make the script refuse on its own.
4. **The saturation stamp hashes only the CAMS file.** `e00777_capacity.py:588-591` leaves out the
   power store and `pv_sites`, which are read only. State this in the write-up.
5. **The compute table rounds two rows up.** From the plan's inputs, "every arm on 20 seeds" gives
   4.24 to 12.92 GPU-process-hours, where the table has 4.3 to 13.0. "Every arm on 30 seeds" gives
   6.30 to 19.18, where the table has 6.3 to 19.1. The planned row (4.72 to 13.87), the no-D row
   (3.73 to 10.46), and the 0.14 prediction hours an arm (562,830 rows × 20 seeds at 0.9 s per
   20,000 rows) match. No decision changes.
6. **The slow fall reaches about 9.3%, not 10%.** `planted` spreads 10% over 3 years
   (`e00777_capacity_known_answer.py:185-187`). The test part spans about 2.8 years, and the plan
   says "from the test part's first update day to its last". Record which reading the code
   follows.

## First-round findings, re-verified

- **B1.** `e00777_fit.start_location` returns 0 for arms C and F at every refit (`:540`). The
  two-refit check (`--check two-refits`) fitted arms C, D, E, and F on the CPU over refits
  2025-11-01 and 2026-02-01. Every arm passed, and arms D and E started refit 2 at their stored
  refit-1 location. The phases script runs this check in the smoke phase.
- **M1.** The self-test passes:
    - the zero-spread gap in 64-bit floats is 1.2e-6;
    - the grid has 2,730 points, with a largest relative error of 3.6e-9;
    - with the switch off, the quantiles match part 1's to 2.0e-12;
    - the Monte Carlo check's 228 cases have a largest CDF gap of 7.1e-4.

  The reviewer's own Monte Carlo run drew 4 million draws a case, with and without the atom at the
  cap, over these cases:
    - component standard deviations of 0.0005 to 0.0025;
    - centres from 0.3 to 1.02;
    - spreads from 1e-4 to 0.1;
    - locations of ±0.1.

  Over those cases, the largest CDF gap was 7.5e-4. Components of 0.8 to 1.25 times the switch
  width reached 9.6e-4. Weights near 0 (1e-6 and 1e-7) reached 4.1e-4, and negative centres
  6.4e-4. One bimodal case differed from the Monte Carlo quantile by 0.096 while its CDF gap was
  4e-4. The level falls where the CDF is flat between two components, so the quantile is not
  unique there, and the difference is not a defect.
- **M2.** The quantiles in 64-bit floats on the GPU equal the CPU's to 1.8e-12 (with the cap) and
  9.1e-13 (PD) on 20,000 random rows. They took 0.8 to 1.1 s on the GPU against 100 to 105 s on the
  CPU, with a peak of 0.45 GB of GPU memory.
- **M3.** The ledger now records training and prediction seconds separately and drops each
  process's first fit. Minor 1 above remains.
- **M4.** Bar 2 is per farm, and no stride remains. The start days need at least 15 update days
  after them (`arange(low, n - 15)`). Bar 4 runs to 2026-07-01. The slow fall starts at the first
  update day, the commissioning and outage at the first start day of each summer, and the winter
  hold reads a gap of at least 90 days.
- **M5.** `marker_refusal` refuses the following, as tested on crafted markers in a temporary
  folder:
    - an empty marker and a partial one;
    - a wrong hash;
    - a stray name;
    - a fit marker without `review_markers/frozen_tolerances.json`;
    - a listed tolerance file that is missing or changed.

  Every fit outside the smoke test passes that file as a required data file and hashes it into its
  stamp.
- **M6.** The following outputs are now claimed and stamped with the code and the hashes of their
  inputs:
    - saturation, known answer, gates, and estimates;
    - the deliverable;
    - both identifiability stages;
    - PA and PB.

  `claim_outputs` refuses an output that exists with another stamp or with none, and it refuses a
  partly written set. Arm F's fit stamp hashes `gates.json` and the `capacity/rows` tables. No
  path rewrites a stamped output.
- **M7.** The margin check runs `margin_fit` and `mw_table` at a margin of 1 against 745's
  `fit_and_predict`, and both fits enter the ledger. `check_cap` runs inside every R2 and TA fit,
  and again on PA and PB.
- **Minors 1 to 12.** These first-round minors are fixed:
    - 1: the anchor gate and bar 5 now use O = d - 3;
    - 2: the activity share counts part 1's headline rows, with no double count, because a refit's
      rows end at its quarter;
    - 4: `assert_anchor_reads` checks m_ref;
    - 5: PD and PE are written before the stamp;
    - 6: the phases script passes exits 5 and 8 through;
    - 9: the stale failure record is gone;
    - 10: `load_frame` checks the input stamps;
    - 11 and 12: the smoke phase adds the repeat fits, both identifiability stages, and the
      two-refit check.

  Minors 3, 7, and 8 are notes for the write-up.

## New code checked for defects

- **CUDA paths.** The tensors leave the GPU through `.cpu()` before NumPy:
  `capacity_quantiles`, `mixture_arrays`, `CapacityParameters.values`, and
  `mixture_quantiles`. `scaled_quantiles` runs on the device of `data["x"]`. Every name it calls
  exists, and the GPU run above exercised it. The two-refit check runs on the CPU only, because
  the phases script hides the GPU. Its CUDA path differs only in where the tensors live, and the
  smoke GPU fits run that path.
- **Seed pairing and determinism.** The order is `manual_seed`, then `MixtureHead`, then the
  parameters from fixed values. The batch order is drawn from a CPU `Generator` seeded alike, as in
  experiment 742's `fit_network_with_history`, line for line. Deterministic mode is on, with
  `CUBLAS_WORKSPACE_CONFIG` set.
- **Look-ahead.** The training cut-off and the run cut-off are asserted (`split_rows`). Arm F's
  origin rule is asserted when its rows are joined (`attach_f`) and when they are built
  (`write_estimates`). `capacity_before` reads power from before the refit only, and that is
  asserted. `headline_share_away` reads only how many headline rows each farm-day has, not their
  values.
- **Reuse.** The SHA-256 of every reused file, `pyproject.toml`, and `uv.lock` equals the first
  round's. **`e00745_score.py` is not imported at this commit and was not read.** It must be read
  in full before `e00777_score.py` imports it.

## SHA-256 of every file read

```text
8efc6b465fc7633309faba7c3de0c435c1162ae78ac3a9134318456f3084a37a  e00777_capacity.py
23dd592e4d3462f2ce4a3a0a9eb2662784c10f6d5831087c9f0f655af0637d7d  e00777_capacity_known_answer.py
2775a5c7f5e03b7f30aebf379a4120ea4c6fb5be2e7968305fa621ed47286a60  e00777_common.py
606033f3b9c005eec05799e02935ec73e58db5f2fe1aac5590abd38150dbc8de  e00777_fit.py
443916966958673b4b777b8960eb469cc94b3275b85ada43f686554c54335392  e00777_identifiability.py
e354bfb60f4b2d9739eff0c6bbf6d431396ee76a007eb549de3367e4bc1d494c  e00777_ledger.py
22c543430b7dd39cb5e0630f129c4de48c1f3effbf0696ffd164f1586a1773c1  e00777_predict_pb.py
2d48543c55e9719de041537110d27302626598f00f2dd39cb555ead9e3f25cb6  e00777_quadrature.py
d1e13ec7ae51724219c2289a3c5ce0f90b850e097eb53242ca5be5439beb2fcd  e00777_phases.sh
cb99212aa7782e2c2df9049d2e52d11723cd74d608cc3e779cd6c4939e58369b  code_review_opus.md
f93bbda49387357bd195208ace918c1b2dedf5eb5f9751917b48e4a0441151d8  docs/ml-experiments/00777-*/result.md
dd8a8015e36ca313d226d75789db7aaeba66017a3063f2cfd86b8a24f0a79c1c  .claude/skills/ml-experiment/SKILL.md
8be2888cd0207cb14a46419b720cc1e6c76063e081cc4721f94c10f3700c2262  .claude/skills/code-style/SKILL.md
d4d55bc2e2cfdcb4625ff4264213074788513aca3471e20ffd39e1bdb510ba17  e00745_common.py (unchanged)
5d37004963f5129254e53f64663babd7ed1088e2de2500ad9a2b0b52c4be1a09  e00745_fitting.py (unchanged)
2ce9f9fc3fd6a6f907f9a35d0be883c707912a554491b040a7d3e4bec110b802  e00745_solar_fit.py (unchanged)
e890aaaaf507e78678b83d121fec9a17f506210d0abdb68830eee41115b0c8ed  e00745_export.py (unchanged)
c2ed60f959efd1c8f26a540189a4423b629175e6dc4256aaf3f398236a9fee1b  e00742_solar_fit.py
4cba431e77fd4f55ebc8c586f1b2e8dbc27e9863935c1348f9be9e6cd0c67d35  e00666_network.py
0fc10f69d5d8ce740f2a77df9b78d2731231b20bf3105c6f7d6a380c532d9f3b  e00666_common.py
9e083f3142d8466f6864282dcce6bcb9bd1b2c0709dd0927edbafd7ea6bd1ab3  e00618_common.py
57d333750e082d8b27e42148e16f2254e678ccb329ca5e38ba2f9bd6e4d6e029  e00618_known_answer.py
d9ebeaf7d51a11801f88191a6ad65da3d91df96d640123b7fe2b5a53163a816a  e00775_predict.py
bade733ad7529f99bc153798c40e6c200f4c4c31ad4424e4ce4455585f272de7  e00775_common.py
bd5ef23915451af2fc0d973ce4a19b0ced68e46b117cd17fc2781c8c245cafb8  pyproject.toml
02b7e4e7c7b5d2de1527c206acfec5375ec40aef1975c0ab5bee7590ca9c1f94  uv.lock
```
