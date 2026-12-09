# Experiment 777 handover

**State (2026-12-09): plan revised with the maintainer's decisions of 2026-12-09, not committed, no
code, no fit.** The plan is
`docs/ml-experiments/00777-solar-effective-capacity-part-2-training-rule/result.md` (status
`planned`), and the theme plan page has a row for 777. The brief is
`data/ml-experiments/briefs/exp775_part2_training_capacity_rule_brief_2026-12-09.md`; the manager
is `session_01VHhfgwtHaiuKdn6S1Zqnpp`.

**Aims, in order:** do not hurt the CRPS; make the forecast look more believable (fewer
clear-forecast days with the observed peak above the q99); optionally give NGED each farm's
effective capacity through time as a distribution, especially the capacity now.

**Design in one paragraph.** Fitted arms: R2 (control refit of experiment 745's PM30 recipe at a
margin of 1.0), TA (training target divided by 1.025 times `capacity_before`), C (learned spread,
quadrature in the loss), D (learned location and spread; per refit, warm-started, bounded ±10%,
prior sd 0.05; fits only if a synthetic-farm identifiability check passes), E (learned location
only), and F (per-origin log-normal capacity from a causal change-point estimator that updates only
on forecast-clear days with 15-minute CAMS irradiance at least 1.15 times each farm's saturating
irradiance, data at least 3 days before the origin, entering training and forecast through arm C's
quadrature). All of C, D, E, and F are firm. Built without a fit: PA (R2 times 1.025) and PB (R2's
networks with the cap at 1.025). Twenty-four deciding intervals at 99.79% from 30,000 joint
seed-and-block resamples; the hypothesis verdict is arm TA's; C, D, and E get verdict lines by the
same mapping; F gets a no-harm line. F's capacity tables (`capacity/`) are the NGED deliverable,
calibrated by a known-answer test with planted steps.

**Compute.** R2 and TA 30 seeds; C, D, E, and F 30 or 20 seeds by the smoke test's times. All at
30 seeds: 5.5 to 11.6 GPU-process-hours; C to F at 20: 4.1 to 8.8. Stop line 6.0 kept; if the
20-seed projection exceeds 5.5, ask the maintainer before the last pair (raise to 9.0, or leave D
and C unfitted). Fit order: R2 with TA (seed by seed), then F with E, then D with C. CPU about 25
core-hours; CPU stop line raised from 16 to 30 (flagged).

**Review markers, found 2026-12-09.** Part 1: reviewed commit `b99a7ebdb` (markers). Experiment
745: no marker, no recorded review commit; PM30 fits ran at `c6029ab36`, and the reused files are
unchanged since; the plan has the Opus reuse reviewer read those five files in full at `c6029ab36`.
Experiment 742: `af88239e5`; 666: `eb01acf75`; 618: `2fadeb942` (none from markers). Dependency
upgrade `be4365120` (torch 2.15.0, CUDA 13.2) is reachable by every fit; R2's reproduction control
is the equivalence evidence.

**Next steps, in order.**

1. Fable plan review; triage; commit the plan as the first commit; tell the manager.
2. Opus sub-agent writes `e00777_*.py` and `e00777_phases.sh`; fresh Opus code review; Opus reuse
   verdict (`review_markers/reuse_verdict.txt`, ends PASS or FAIL); write markers.
3. Smoke test into `.claude/scratch/777-smoke/`; arm F's known-answer test and saturation fits;
   identifiability check; send the "fits starting" line; run the fits in pairs.
4. Score, chart, write up; Sonnet write-up check and prose review; PR with local checks green.

**Open questions for the manager.** Whether the maintainer raises the GPU stop line if the smoke
test projects above 5.5 at 20 seeds; whether the manager accepts the full read of experiment 745's
files in place of a review marker; whether the CPU stop line of 30 is accepted; and whether the
15-minute CAMS file should be extended past 2026-06-30 so that the NGED deliverable's "capacity now"
reaches the summer of 2026's end.
