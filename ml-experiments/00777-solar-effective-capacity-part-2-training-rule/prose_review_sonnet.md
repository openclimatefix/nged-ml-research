# Prose review of experiment 777 result.md (2026-12-09)

File: docs/ml-experiments/00777-solar-effective-capacity-part-2-training-rule/result.md (674 lines).
Scope: body from line 264 on, swept one rule at a time after Passes A to D and F. The front matter
(lines 1 to 263) is frozen pre-registration text and was read only for cross-checks. Pass E (fresh
first-stumble reader) was not run. Line numbers are lines of result.md as it stands. Nothing was
edited. Format: line | rule | quote | proposed fix.

Numbers cross-checked against the table (B and CRPS differences, 9.43, 6.71, -4.40, -4.19, 21 of 31
farm-days, the 0.0290 margin): all agree. Fixed-number closure is clean except findings 1 and 2.

## Structure and closure (Passes A to D, F)

- F1: L400, L403-431 | Pass C count closure | "Seven audit triggers were checked, and five fired in
   some form." | Triggers 1, 2, 3, and 5 fired; trigger 4 and 6 did not; trigger 7 "applies". Four
   fire, five only if 7 counts. Write "four fired and one applies", or say that 7 counts as fired.
- F2: L655 | Pass C count closure | "Figures 1 to 8" | The body describes Figures 1 to 6 (plus
   companion files fig2_tail_capacity and fig3_parameters). Change to the real count or describe
   Figures 7 and 8.
- F3: L420, L339, L202-ff | Pass A/F order, undefined label | "(K1-L)" used at L420 and "contrast K5"
   at L339; defined only at L522-523 | Define each label where first used, for example "the
   leave-one-block-out contrast (K1-L)"; the front-matter K labels are bare addresses.
- F4: L553-561 | Pass F, bare labels | "(1)", "(4, 5, 6)", "(7)", "(8)", "(11)", "(12)" | Each
   cross-reference to a numbered prediction carries no words. Add a few words per item, for example
   "R2 reproduces PM30 within tolerance (prediction 1)".
- F5: L400 | Pass D heading | "## Checks, triggers, and disclosures" | "Triggers" is defined only
   inside the section. Rename to "Audit checks and disclosures" (grep inbound anchor
   `checks-triggers-and-disclosures` first).
- F6: L264-282 | Pass B, paragraph with several conclusions | "We retrained the neural network for 6
   metered solar farms ... It ran by maintainer decision on 2026-12-09" | The opening paragraph
   carries the result, the terms, the method, and a deviation from part 1's rule. Split before "We
   retrained" (method) and before "It ran by maintainer decision" (deviation), and give each a
   bolded lead.
- F7: L315-316 | Pass B, two claims in one bullet | "- **Arms C, D, and E: `not supported`.** **Arm F:
   `inconclusive`:** its estimator failed" | Split into two bullets; also the colon inside the bold
   span of the Arm F lead is wrong, bold the whole lead.
- F8: L303-308 | Pass B, bullet is a paragraph | "- **Hypothesis (arm TA): `not supported`.** The
   believability gain is there ..." | Six sentences in one bullet; make it a paragraph with the same
   bolded lead.
- F9: L432-438 | Pass B, bullet is a paragraph | "- **Arms D and E learn a yield scale, not a
   capacity.** At one farm ..." | Seven lines of connected argument; make it a paragraph.
- F10: L293-296, L418-422, L497-498 | Pass F, same idea three times | "about three-quarters of the gain
    sits in one fortnight of spring" | Stated in the take-home paragraph, Trigger 4, and the Lessons
    (and the front matter). Keep Trigger 4 as the owner and link from the others.
- F11: L304-308, L407-411, L489-492 | Pass F, same idea three times | "a retrained arm would need a
    CRPS point estimate below about -0.003" | The harm-guard-versus-seed-noise argument appears in
    the verdict bullet, Trigger 2, and the first Lesson. Keep Trigger 2 and the Lesson; cut the
    verdict bullet to the one-line consequence.
- F12: L288-290, L313, L494-495, L534-536 | Pass F | "TA and PB are equivalent" with margins 0.029 and
    1.73 | Margins restated four times; give them once (Pre-registration) and link.

## Rule 1: deletable clauses

- F13: L281-282 | Rule 1 | "was not met, because part 1's verdict was `not supported`" | The
    parenthesis already states the rule and the verdict; delete ", because part 1's verdict was `not
    supported`".
- F14: L398-399 | Rule 1 | "so lifting the whole forecast helps the mean forecast and hurts the median"
    | Keep the numbers; this clause restates them. Delete or scope to this experiment (see 35).
- F15: L289-290 | Rule 1 | "so the retraining adds nothing detectable beyond the raised cap, within
    equivalence margins of 0.029 CRPS points and 1.73 B points" | The sentence before already says
    TA gives the same believability; delete the second clause's repetition of margins (stated at
    L534-536).

## Rule 2: two claims in a sentence

- F16: L264-266 | Rule 2 | "**The 2.5% higher cap cut ... from 6.5% to about 2%, retraining the neural
    network added nothing detectable to that cut, and the learned-capacity arms did not improve on
    it.**" | Split into two bolded sentences: the cap cut the share; retraining and the
    learned-capacity arms added nothing detectable.
- F17: L269-272 | Rule 2 | "The neural network forecasts output as a fraction of that figure, and the
    cap is the largest fraction it may forecast" | Full stop after "figure."; then "The cap is the
    largest fraction that the neural network may forecast (1.0 of `capacity_before`)."
- F18: L284-290 | Rule 2 | "...lowers the believability share B ..., from 6.5% to 2.3%, and it leaves
    the overall error unchanged (the change ... -0.0004 to +0.0006)" | Split at "and it"; also drop
    the "it" (see 24).
- F19: L418-421 | Rule 2 | "Leaving out each block keeps B negative, but one block ... holds 16 of R2's
    31 failing farm-days and none of TA's, so it holds 16 of the 21 farm-days that TA removes." |
    Split after "negative." and make a second sentence "One block (origins in the second half of
    April) holds ..."
- F20: L594-596 | R2 | "The fit script is a copy of experiment 745's `e00745_solar_fit.py` run at a
    margin of 1.0, and all fitted arms ran under one set of locked dependencies in one week." | Two
    claims; full stop after "1.0." The next sentence ("R2's per-seed tables are not bit for bit
    identical ... as predicted") then follows from the dependency claim; keep both adjacent.
- F21: L597-603 | Rule 2 | "The processes ran concurrently, so the four GPU phases took less wall time
    (10,292 seconds, 2.9 hours)." | Fine alone; but the paragraph carries timing and a review-gate
    incident. Move the "first run of the `predict_pb` phase did not start" incident into its own
    bullet (run history, see 56).
- F22: L619-627 | Rule 2 | "The loss is the negative log likelihood of y with S integrated out by
    21-node Gauss-Hermite quadrature. The quantiles come from ..." | The bullet strings six claims;
    split arm C, D, and E parameter descriptions into a three-item sub-list (parallel simple facts).

## Rule 3 and 4: front-loading

- F23: L574-580 | Rules 3, 4, 15 | "the member mean and standard deviation of shortwave radiation, air
    temperature, 10 m wind speed, the physics-lite power, and the Faiman cell temperature, the
    ensemble means of relative humidity, ..." | Three nested lists in one sentence; the commas
    collide. Replace with a three-item list: (a) member mean and standard deviation of five
    variables; (b) ensemble means of four variables; (c) sun elevation, sine and cosine of azimuth,
    and lead from the 00 UTC run.

## Rule 5: pronouns and demonstratives

- F24: L286 | Rule 5 | "and it leaves the overall error unchanged" | Two verbs share one subject;
    delete "it".
- F25: L388 | Rule 5 | "arm TA moves it by at most +0.035" | Name the quantity: "arm TA changes that
    difference by at most +0.035".
- F26: L418 | Rule 5 | "so it holds 16 of the 21 farm-days that TA removes" | "so that block holds ..."
    (two nouns precede).
- F27: L470 | Rule 5 | "This experiment's own quadrature module fixes that" | "fixes that error";
    better "fixes the mis-placement".
- F28: L496-498 | Rule 5 | "so it also needs a second spring" | "so the confirmation also needs a
    second spring"; "of it" earlier in the sentence ("about three-quarters of it") → "of the gain".
- F29: L500-501 | Rule 5 | "each farm's scale measures yield against it and binds at the limit at one
    farm" | "against the neural network"; also the subject of "binds" is the scale, which the
    sentence has just changed.
- F30: L365 | Rule 5 | "arm TA's loss sits about log(1.025) per row away from the others" | "from the
    losses of the other arms".
- F31: L601-603 | Rule 5 | "The review gate refused it, no number came from it" | "The review gate
    refused that run, so no number came from the run".
- F32: L631 | Rule 5 | "It was not trained." | The subject is arm F, but the nearest noun is
    "estimator" (which is not trained). "Arm F was not trained."
- F33: L412 | Rule 5/15 | "Independently, TA's B interval reaches +0.23." | "Independently of the noise
    argument," or "Separately,": "Independently" has no clear referent.

## Rule 6: singletons, superlatives, law-like claims

- F34: L398-399 | Rule 6 (scope) | "so lifting the whole forecast helps the mean forecast and hurts the
    median" | Law-like from one arm; "so in this experiment lifting every quantile of the control by
    2.5% lowered the error of the mean forecast and raised the error of the median".
- F35: L290-291, L494 | Rule 6 / commitment | "is the one to adopt in the production forecast", "Adopt
    the raised cap" | Commits the project to a change. "is the better candidate to adopt" and leave
    adoption to the roadmap; or state "TA and PB are equivalent in the evidence here".
- F36: L500-503 | Rule 6 (scope) | "Do not give the neural network a learned per-farm scale from the
    pooled loss." | Scope the imperative to the evidence: "In a neural network with no farm input, a
    learned per-farm scale measured yield, in both arms D and E."

## Rule 8: counting nouns and undefined terms

- F37: L400 | Rule 8 | "Seven audit triggers" | A trigger is never defined. Add "(audit triggers are
    conditions in the plan that require a note in the write-up)" or the true definition, once.
- F38: L446, L452, L459 | Rule 8 | "update days" | Never defined. Write "update days (the days on which
    the estimator re-estimates the capacity)" at first use (L446).
- F39: L452 | Rule 8 | "(93.9% in the winter hold)" | "winter hold" undefined; "(93.9% on the held-out
    winter update days)" if that is what it is.
- F40: L449 | Rule 8 | "The estimator made 0.07, and the bar passes." | Say what was counted: "0.07
    false steps a year".
- F41: L475 | Rule 8 | "Eleven farm-months qualify as real-loss months" | Define "real-loss month" or
    drop; the reader cannot tell what qualifies.
- F42: L463 | Rule 8 | "at least 20% of headline rows away from the fallback" | "Fallback" never
    introduced; say what the estimator falls back to (for example "the stored `capacity_before`").
- F43: L464, L215, L663 | Rule 8 | "The capacity deliverable for NGED (private)" | The deliverable is
    never described. Say "the per-farm daily capacity estimates with their 90% intervals".

## Rule 9: money metaphors

- F44: L290, L494 | Rule 9 | "The cheaper change, the raised cap" | "The simpler change"; the raised
    cap needs no refit (L511-512) but nothing here measures money.
- F45: L503 | Rule 9 | "so it is not worth adopting on this evidence" | "so this evidence does not
    support adopting it" (and name "it": arm C's spread).

## Rule 11: bare "networks"

- F46: L323 | Rule 11 | "R2's networks with the cap at 1.025" | "R2's neural networks with the cap at
    1.025".
- F47: L493 | Rule 11 | "Reuse the control's networks (as PB does)" | "Reuse the control's neural
    networks".

## Rule 12: numerals

- F48: L275 | Rule 12 | "for 6 metered solar farms" | "six metered solar farms" (a count with no unit
    and no adjacent numeral in the phrase).
- F49: L378 | Rule 12 | "pools the 7 farm-and-refit fits" | "pools the seven farm-and-refit fits".
- F50: L446, L448, L462, L463 | Rule 12 | "at 3 or more farms", "because 3 farms are needed", "at least
    3 active farms", "with 1 active farm" | Words: "three or more farms", "three farms are needed",
    "at least three active farms", "one active farm".
- F51: L520-521 | Rule 12 | "Twenty-four of the 28 intervals ran" | Opens with a spelled number beside
    a numeral; recast "Of the 28 intervals, 24 ran".

## Rule 14: acronyms

- F52: L320 | Rule 14 | "solar neural network PLP" | "PLP" is expanded only at L570 (physics-lite
    power); expand at first use (L320) or at L267.
- F53: L318 | Rule 14 | "MAE of the median" in the table header | "MAE" is expanded at L336, after the
    table; expand in the first body mention at L286 or in the table lead.
- F54: L476 | Rule 14 | "CAMS extension" | "CAMS" is never expanded as an acronym (L629 gives the full
    name only); write "Copernicus Atmosphere Monitoring Service (CAMS)" at L476 and drop the later
    expansion.
- F55: L464, L663 | Rule 14 | "NGED" | Never expanded in the body; "National Grid Electricity
    Distribution (NGED)" at first use (L464 or earlier).
- F56: L507 | Rule 14 | "PV system" | Expand to "photovoltaic (PV)" or write "solar panels".
- F57: L578 | Rule 14 | "GELU units" | Gloss once (Gaussian error linear unit).

## Rule 15: sentences readable two ways

- F58: L412-413 | Rule 15 | "differ through retraining noise and a 0.31-point margin on one interval
    end" | Say what the margin is: "and by 0.31 points between TA's B upper end (+0.23) and PB's
    (-0.08)".
- F59: L434-435 | Rule 15 | "E's B (10.48%) is higher than R2's, within noise" | "higher than R2's, by
    an amount within noise".
- F60: L476-477 | Rule 15 | "the stored capacity tables end 3 days after the 15-minute file's last day,
    which shows that the extension past the file was not run" | Cannot be parsed cold. Name the file
    and the extension: "the stored capacity tables extend 3 days beyond the last day of the
    15-minute CAMS file, so the planned extension did not run".
- F61: L494-496 | Rule 15 | "PB needs one number per farm and refit" | "number" hides the cap; "PB
    needs one cap value per farm and refit".
- F62: L308 | Rule 15 | "Arms C, D, and E fail the same way." | L543 shows D and E also fail the T
    condition; "Arms C, D, and E fail the CRPS condition too (D and E also fail the T condition)."

## Rule 16: announcing

- F63: L292 | Rule 16 | "The confirmation matters, because the 477 farm-days ..." | State the content:
    "Confirm on forecast target times from 2026-07-01, because the 477 farm-days ..."

## Other (present tense, history)

- F64: L467-469, L601-603 | Write about the present | "the first scoring run crashed on its fit-history
    file patterns", "The first run of the `predict_pb` phase did not start" | Run history;
    acceptable in a record, but move both to a single "Run history" bullet in Disclosures or cut the
    `predict_pb` incident (no number came from it).
- F65: L401-402 | Rule 15 | "found no wrong contrast" | "found no contrast that disagreed with the
    stored per-seed tables" (what was wrong?).

Rules with no findings: 7 ("thing", "something", "metadata", "anything" do not occur), 10 (no intent
attributed to code), 13 (serial commas are present throughout the body; none found missing).
