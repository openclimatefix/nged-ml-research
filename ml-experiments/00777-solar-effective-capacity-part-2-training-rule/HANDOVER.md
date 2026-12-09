# Experiment 777 handover

**State (2026-12-09): plan committed at `b8217a8ff`; the Fable plan review
(`plan_review_fable.md`) is triaged and applied to the plan in the working tree, not yet committed;
no code, no fit.** The plan is
`docs/ml-experiments/00777-solar-effective-capacity-part-2-training-rule/result.md` (status
`planned`), and its "Plan review triage" section holds the triage table. The theme plan row is
updated. The brief is `data/ml-experiments/briefs/exp775_part2_training_capacity_rule_brief_2026-12-09.md`;
the manager is `session_01VHhfgwtHaiuKdn6S1Zqnpp`.

**Aims, in order:** do not hurt the CRPS; make the forecast look more believable (fewer
clear-forecast days with the observed peak above the q99); optionally give NGED each farm's
effective capacity through time as a distribution, especially the capacity now.

**Arms.** Fitted: R2 (control refit, margin 1.0), TA (target divided by 1.025 times
`capacity_before`), C (learned spread), D (learned per-farm scale and spread; fits only if the
corrected synthetic check passes), E (learned per-farm scale; always fits, `inconclusive (location
not identified)` if the check fails), F (per-origin capacity from a causal change-point estimator,
anchored to the plateau that produced `capacity_before`, predictive spread). No fit: PA (R2 times
1.025), PB (R2's neural networks with the cap at 1.025, own verdict line), PD and PE (D's and E's
neural networks with the scale at 1).

**Verdicts.** 28 deciding intervals at 99.82% (TA, C, D, E: 5 each; PB, F: 4 each). The hypothesis
verdict is TA's; the harm guard now fails on a statistically significant CRPS rise or a farm
significantly worse by 0.05 points. A gain rests on part 1's farm-days, so a port needs
confirmation from 2026-07-01. TA and PB are equivalent if the 95% interval of TA minus PB is inside
±0.005 CRPS and ±1.5 B. Arm F: five estimator bars, an anchor gate, and an activity gate before the
harm line.

**Compute.** C to F on 20 seeds; R2 and TA on 30 if the projection allows. Planned row: 4.8 to
14.1 GPU-process-hours; all on 20: 4.4 to 13.2. Stop line 9.0, warn the manager at 7.0, tell the
manager before launch if the smoke-test projection exceeds 9.0. Shared GPU ledger across both fit
processes. CPU about 25 core-hours under a stop line of 30 (flagged).

**Reviews.** Full tier. One Opus code review (also reads experiment 745's five reused files in full
at `c6029ab36`), one read-only Opus reuse verdict file, and Sonnet re-checks of later diffs; no
other Opus review of code. Bases: part 1 `b99a7ebdb`, 745 `c6029ab36`, 742 `af88239e5`, 666
`eb01acf75`, 618 `2fadeb942`.

**Next steps, in order.**

1. Commit the triaged plan; tell the manager.
2. Run the saturation fits and update-day counts (CPU, no fit).
3. Opus sub-agent writes `e00777_*.py` and `e00777_phases.sh`; one Opus code review; Opus reuse
   verdict; write markers; tell the manager that experiment 745's page still says "review pending".
4. Smoke test into `.claude/scratch/777-smoke/`; quadrature grid test; arm F's bars and gates;
   synthetic and two-start checks; "fits starting" line; fits in pairs.
5. Score, chart, write up; Sonnet write-up check and prose review; CAMS extension and deliverable
   after scoring.

**Open questions for the maintainer.** Whether per-farm capacity step sizes and timings (Figures 7
and 8) may be published under the anonymous labels; whether the CAMS clear-sky test before
2024-04-01 (no ENS run stored) is acceptable, or the CAMS test should be used throughout; the CPU
stop line of 30.
