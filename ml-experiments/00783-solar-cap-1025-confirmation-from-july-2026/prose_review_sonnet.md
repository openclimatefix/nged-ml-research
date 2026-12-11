# Prose review of result.md (Sonnet), experiment 783

Format: location (line numbers in docs/ml-experiments/00783-.../result.md) | quoted text | rule |
proposed fix.
Reviewer saw only the files. Passes were run one rule at a time, in the order of the prose-review
skill.

## Part 1. First-stumble reader on the opening paragraph (lines 150 to 163)

1. L150 | "clear-forecast days" | undefined term | Say "days on which the weather forecast predicts
   a clear sky (ensemble-mean clear-sky index at least 0.75)". The definition sits at L305.
2. L150 | "a farm beats the forecast's top limit" | undefined term, and wording inconsistent with
   later "99% limit" and "q99" | Use one phrase: "a farm's observed daily peak exceeds the largest
   99% quantile the forecast gave for that day".
3. L151 | "3 farm-days of 248" | "farm-day" undefined until L302 | Define at first use: "a farm-day
   is one farm on one forecast day". The reader also cannot link "3 of 248" to the 3.2% to 2.0%
   change (8 to 5 of 248). Write "(8 farm-days fell to 5, of 248)".
4. L151 | "no change in the overall error" | undefined metric | CRPS (continuous ranked probability
   score) and "points of capacity" are never introduced. Write "the continuous ranked probability
   score (CRPS) changed by 0.0001 points of capacity, where a point is 1% of the farm's effective
   capacity".
5. L152 | "the interval includes zero" | which interval, at what level | Write "the 97.5% interval
   for the change, -2.92 to +0.13 points, includes zero".
6. L152 | "the pre-registered verdict is `partly supported`" | undefined verdict scale | Say the
   scale (`supported`, `partly supported`, `not supported`, `refuted`, `inconclusive`) and that it
   was fixed before the results.
7. L153 | "experiment 777's arm PB" | "arm PB" undefined | Say "the change tested in experiment 777
   (solar effective capacity, part 2), called arm PB there: the cap raised from 1.0 to 1.025 times
   `capacity_before`".
8. L154 | "forecast target times that no earlier experiment used to choose the margin" | "forecast
   target times", "margin" undefined; packed noun phrase | "dates the forecasts are valid for (from
   2026-07-01); the margin is the 1.025 factor on the cap, which experiments 775 and 777 chose on
   earlier dates".
9. L155 | "The cap is the largest output the forecast may give, set from the farm's earlier power."
   | vague; "earlier power" hides the definition | "The cap is the largest power, in megawatts, that
   any forecast quantile may reach: 1.025 times `capacity_before`" and then define `capacity_before`
   before the sentence that uses it.
10. L156 to L160 | "the stored solar neural networks ... once with the cap at 1.0 and once at 1.025
    times `capacity_before` (the 99.9th percentile ... 730 days before each refit)" | "stored",
    "refit" undefined; two claims in one sentence | Split into "We ran" and "`capacity_before` is
    ...". Say a refit is a retraining date (2026-05-01, 2026-08-01) and that "stored" means trained
    earlier by experiment 745.
11. L157 | "the same weather forecasts" | ambiguous "forecast" (weather or solar power) | "the same
    ensemble weather forecasts (ECMWF, 00 UTC runs)".
12. L159 | "The believability share B" | defined after "B" is used in the headline and lead | Define
    B before first use, and say what "q99" means ("the forecast's 99% quantile, the power it expects
    to be exceeded 1% of the time").
13. L160 | "day-ahead" | undefined | "forecasts for 12 to 36 hours ahead".
14. L161 | "This confirms arm PB of experiment 777, whose 477 farm-days were the ones on which
    experiment 775 chose the margin." | sentence opens with bare "This"; "ones" standing for a noun;
    "477 farm-days" unit; "chose the margin" | "This experiment repeats arm PB of experiment 777 on
    later dates. Experiment 775 chose the 1.025 margin on the 477 farm-days that experiment 777
    scored."
15. L150 to L163 | whole paragraph | Pass B: one bolded lead over about 210 words and four
    conclusions (result, verdict, design, relation to 777) | Split after "`partly supported`." with
    new lead "**The experiment runs experiment 777's cap change again on later dates.**" for "We
    asked ...", and a third paragraph starting "The believability share B is ..." with a lead such
    as "**B counts clear-forecast farm-days on which the observed peak beats the forecast.**"

Numbers in the opening paragraph a cold reader cannot place: 2.5% versus 1.0 to 1.025 (say the 2.5%
is the 0.025); 3.2% and 2.0% versus the 3.23% and 2.02% of the table (use one rounding); 3 of 248
versus 8 to 5 of 248; 730 days; 477; 97.5% (explain it is a Bonferroni level for two intervals).

## Part 2. Structural passes

16\. A, L165 | "**Take-home message.**" | bolded lead is a label, not a conclusion, and the page
    states the same conclusion at L150, L165, and L171 | Cut the Take-home paragraph, or merge it
    into the first lead and replace the label by its content: "**The cap change moved B in the
    predicted direction by less than experiment 777 found; 3 farm-days of 248 are too few to prove a
    gain.**"
17. A, L207 | "**Where the gain sits (post hoc).** Tables from `e00783_report.py`, farms by shuffled
    labels." | label lead and a sentence fragment | "**The whole gain sits in July, under the refit
    of 2026-05-01.** The tables are post hoc, from `e00783_report.py`, and farm letters are
    shuffled."
18. A, Method bullets and Checks bullets | labels as leads ("Architecture, both arms.") | Convention
    across the Method and Checks lists, so not a finding. Recorded because the skill asks to count
    first.
19. B, L218 to L222 | paragraph with two claims (calendar-month breakdown; leave-one-out block) |
    Split at "Leaving out the 14-day block ..." with lead "**Dropping the block with the most
    failing farm-days leaves the gain at -1.40 points.**"
20. C, L113, L116, L136, L205 versus L211 | "73 of 74 clear farm-days" (headline, lessons, advice)
    versus table "Refit of 2026-05-01 (July) | 79 | 3 | 0 | 78" | count does not close: the table
    gives 78 of 79 where the prose gives 73 of 74 | Reconcile with the printed report, then use one
    pair of numbers everywhere. (The table's 79 + 169 = 248 and its farm rows close, so the prose is
    the likelier error.)
21. C, L105 (headline) | "The 5 farm-days that still fail are mostly at one farm" | table L214 shows
    all 5 PB failures at Solar farm C | "all at one farm". The take_home_message (L123) repeats
    "mostly at one farm" about days whose forecast peak is below the cap, so say which set is meant.
22. C, L239 | "9 blocks of origins hold the farm-days, and 5 of them hold a farm-day that R0 fails"
    | "the farm-days" is the 248, not the failing ones, and "5 of them" has two candidate referents
    | "The 248 farm-days fall in 9 blocks of origins, and 5 of the blocks hold a farm-day that R0
    fails."
23. C, L223 versus L248 and L262 | the amendment is described twice (Review disclosures bullet,
    Amendment section) | Pass F redundancy | Keep the Amendment section and replace the bullet at
    L245 to L251 by one sentence linking to it.
24. D | "## Checks, triggers, and disclosures" | "triggers" is a term of the production audit
    process, unparseable cold | "Checks, audit triggers, and disclosures" with the audit named, or
    "Checks and disclosures". A heading rename changes its anchor; grep for inbound links first.
25. D | "## Amendment before the first scored run" | "scored run" jargon | "Change to the harm guard
    made before the full scoring". Same anchor caveat.
26. Order, L171 versus L314 | "The harm guard passed on every clause" is used at L171, defined only
    in Method at L314 and in the front matter | State the guard's four clauses in one sentence where
    first used, or link to the Method bullet.
27. Cross-reference, advice items 1, 2, 3, 4, 5 | "(K-B and K-CRPS)", "(the verdict mapping)", "(the
    by-refit table)", "(the by-farm table)", "(the pre-registered rule)" | bare labels and pointers;
    no table is called "by-refit" or "by-farm" | Write what is at the other end and link it: "(the
    table of refits under 'Where the gain sits')". Define or drop "K-B and K-CRPS".

## Part 3. Sentence sweep, one rule at a time

Rule 1, deletable clauses
28. L257 | "(the schedule of experiment 782 is the monthly refit cadence)" | parenthetical that
    explains nothing about the second spring | Delete, or say "experiment 782 tests monthly refits"
    in its own sentence.
29. L263 | "which no tolerance of the plan supports" | adds nothing after "a significant rise of
    0.00004 points" | Delete the clause.
30. L234 | "the result agrees with its predictions" | repeats L174 to L176 | Delete.

Rule 2, sentences carrying two claims
31. L98 to L107 (headline), sentence 1 | "turned 3 farm-days ... B fell ... at a CRPS change of ..."
    | 60 words, three claims | Split before "B fell" and put the CRPS change in its own sentence.
32. L104 to L105 (headline) | "All 3 farm-days sit in July, under the refit of 2026-05-01, where the
    cap binds on 73 of 74 clear farm-days; under the refit of 2026-08-01 the cap binds on 34 of 169
    and no farm-day changed." | semicolon joins two claims | Split at the semicolon.
33. L156 to L160 | see item 10.
34. L287 to L294 | "`capacity_before` is read from ... from power before the refit." | two claims |
    Split: "`capacity_before` is read from the `new_mw` column of experiment 745's stored table for
    the same refit and seed. It is computed from power before the refit."
35. L284 to L286 | "R0 clamps every quantile to 1.0 times `capacity_before`, and PB clamps to 1.025
    times it" | two claims | Split; also see rule 5.
36. L121 to L122 (take_home_message) | "The change is safe to port as one constant, and 3 days is
    too few to prove a gain." | two claims | Split.
37. L242 to L244 | "q01 and q05 coverage (0.0134 and 0.0269 of rows below) is dawn and dusk
    calibration, which the plan treats as unimportant to NGED." | two claims, unclear grammar | "The
    q01 and q05 quantiles fall below the observation on 1.34% and 2.69% of rows. These tails matter
    at dawn and dusk, which the plan treats as unimportant to NGED."

Rule 3, long subject, short predicate
38. L242 | "q01 and q05 coverage (0.0134 and 0.0269 of rows below) is dawn and dusk calibration" |
    heavy subject before a thin verb | See item 37.
No other finding. Checked the openings of all sentences over 25 words.

Rule 4, packed noun phrases
39. L154 | "forecast target times that no earlier experiment used to choose the margin" | the fact
    (which experiments chose the margin) is packed into a relative clause before the reader has it |
    State first that experiments 775 and 777 chose the margin on earlier dates, then say this
    experiment uses later dates.
40. L172 | "below the -1.0 floor" | "floor" not introduced | "below the threshold of -1.0 points
    that the decision rule sets for a size worth porting".

Rule 5, pronouns
41. L161 | "This confirms" | bare "This" opens a sentence | see item 14.
42. L161 | "were the ones on which" | "ones" | see item 14.
43. L168 | "It cannot reach the failing farm-days" | opens with "It"; two candidate referents (the
    cap, the change) | "The cap change cannot reach ...".
44. L122 to L123 (take_home_message) | "which it did in July and rarely after the refit of August" |
    "it" has two candidates (the change, the cap) | "which the cap did in July and rarely after the
    refit of 2026-08-01".
45. L111 to L112 (lessons) | "when it sat at the cap on 34 of 169" | "it" could be the cap or the
    q99 | "when the q99 sat at the cap on 34 of 169".
46. L105 (headline) | "to 'inside it'" | "it" | "to 'inside the largest q99'".
47. L106 (headline) | "The direction held, as it must" | "it" | "The direction held, as it must by
    construction (a higher cap can only raise quantiles)".
48. L285 | "clamps to 1.025 times it" | "it" | "times `capacity_before`".
49. L299 to L300 | "because it trains on power from the block" | "it" | "because the refit of
    2026-12-01 trains on power from the block".
50. L306 | "It is forecast-clear when ... and eligible when ..." | sentence opens with "It" | "A
    farm-day is forecast-clear when ..., and eligible when ...".
51. L307 | "the 248 such farm-days" | "such" | "the 248 eligible forecast-clear day-ahead
    farm-days".
52. L239 | "5 of them hold" | see item 22.
53. L258 | "This experiment does not test it." | "it" | "This experiment does not test a second
    spring."
54. L241 | "the resamples can only remove whole farm-days" | fine, noun repeated; no finding.
55. L233 | "its predictions" | "its" refers to the result | "the predictions made before the run".

Rule 6, unscoped absence or superlative claims
56. L154 | "no earlier experiment used to choose the margin" | absence claim with no search stated |
    "that experiments 775 and 777 did not use to choose the margin". Same wording at L30
    (hypothesis) and the title.
57. L219 | "the only kind the cap change can fix" | absolute | Fine by construction (a higher cap
    changes only quantiles at the cap); add "by construction" to say why.
58. L111 to L116 (lessons) | "The cap helps only while it binds" | law-like | "In this block the cap
    helped only while it bound".
59. L116 (lessons) | "Raising the cap does no measurable harm" | overclaims: the T interval
    [+0.0001, +0.0034] excludes zero, and the CRPS interval touches +0.0000 | "Raising the cap
    raised CRPS by 0.0001 points and T by 0.3%, both inside the pre-set limits".

Rule 7, umbrella nouns
60. No "thing", "something", "anything", or "metadata" found. Searched the whole body and front
    matter.
61. L224 | "Checks, triggers, and disclosures" | umbrella nouns in a heading | see item 24.

Rule 8, counting nouns
62. L189 | "268,711 rows" | unit not stated | "268,711 half-hourly rows (a farm, a run, and a valid
    time each)".
63. L324 | "writes the 60 tables" | 30 seeds times 2 refits is 60, but the Files list also names
    `fits/R0/` and `fits/PB/` | Say "60 tables per arm" or "60 tables holding both arms", whichever
    is true.
64. L239 | "9 blocks of origins" | say "14-day blocks of forecast origin dates".
65. L161 | "477 farm-days" | see item 14.

Rule 9, money metaphors
66. L298 | "The cost of this experiment was no GPU time" | "cost" for compute | "The experiment used
    no GPU time".
67. L113 | "little left to cut" | a cut in B is not money; acceptable, no finding.

Rule 10, intent attributed to code, plans, tools
68. L242 | "which the plan treats as unimportant to NGED" | a document does not treat | "which the
    plan describes as unimportant to NGED".
69. L237 | "The pre-registered rule therefore judges the size of the change." | a rule judges | "The
    pre-registered rule therefore turns on the size of the change."

Rule 11, bare "network" or "model"
70. L283 | "the network has no farm input" | bare "network" | "the neural network".
71. L168, L110 to L111, L161 | "the networks' refit", "the stored networks' q99", "the stored
    networks" | bare "networks" | "the stored neural networks".
72. No bare "model" found.

Rule 12, numerals
73. L239 | "9 blocks of origins hold" | sentence opens with a numeral | see item 22.
74. L254 | "(nine blocks)" versus L239 "9 blocks" | inconsistent | Use numerals in both, because a
    unit ("14-day blocks") sits beside the count.
75. L281 | "two hidden layers of 64 GELU units" | a word beside a numeral in one phrase | "2 hidden
    layers of 64 GELU units".
76. L151 and L152 | "3.2% to 2.0%" versus "3.23% to 2.02%" | two roundings of one figure | Use one.

Rule 13, serial commas
77. Checked every list of three or more (L226 to L229, L276 to L283, L296 to L298, L321 to L337,
    front matter lists). All carry the serial comma. No finding.

Rule 14, acronyms
78. L175, L181 and elsewhere | "CRPS" | never expanded in the body or front matter | "continuous
    ranked probability score (CRPS)" at first use (L102 front matter headline, L175 body).
79. L182 | "MAE" | never expanded | "mean absolute error (MAE)".
80. L242 | "NGED" | never expanded | "National Grid Electricity Distribution (NGED)".
81. L281 | "GELU" | never expanded | "Gaussian error linear unit (GELU)".
82. L296 | "ENS runs" | never expanded | "ensemble (ENS) runs of the European Centre for
    Medium-Range Weather Forecasts". The ECMWF is expanded only at L288, after "ENS" is wanted.
83. L274 | "Faiman cell temperature" | undefined | "the cell temperature from the Faiman model".
84. L245 and following | "Opus" | undefined | "Claude Opus (a large language model)".
85. L248 | "smoke run" | jargon | "trial run of one seed".
86. L172 | "T" first used in the table and in lessons before its definition at L183 and L309 |
    Define T where first used.

Rule 15, readable two ways, noun piles
87. L218 | "July 3 (all removed), August 1, September 1, and October 3" | reads as dates | "3 in
    July (all removed), 1 in August, 1 in September, and 3 in October".
88. L199 | "chosen on R0 alone, by hour of the day" | "by hour of the day" attaches to "chosen" or
    to the chart | "plotted against hour of the day; chosen on R0 alone".
89. L123 | "mostly at one farm" | attaches to "cap" or to "days" | see item 21.
90. L184 | "-0.0001 (share)" in a column whose rows are percentages | 0.996% to 0.981% is -0.015
    points | "-0.015 points" or "-0.00015 as a share".
91. L182 | "-0.0000" | negative zero | "0.0000".
92. L302 | "A farm-day is a farm, a run, and a valid date at day-ahead leads of 12 to 36 hours." |
    "a farm, a run, and a valid date" reads as a list of three things | "A farm-day is one farm's
    forecast from one run for one valid date, at day-ahead leads of 12 to 36 hours".

Rule 16, announcing sentences
93. L207 | "Tables from `e00783_report.py`, farms by shuffled labels." | announces instead of
    stating | see item 17.
94. Grep for "it is worth", "important to note", "let us", "we now turn", "several reasons why",
    "raises the question" returned nothing.

## Part 4. Front matter fields

95\. take_home_message L117 | "did what experiment 777 predicted" | experiment 777 measured a gain;
    this experiment made the prediction | "repeated the direction that experiment 777 measured
    (solar effective capacity, part 2)".
96. take_home_message L120 | "3 days out of 248" | "days" for "farm-days" | "3 farm-days out of
    248".
97. take_home_message L123 | "after the refit of August" | ambiguous | "after the refit of
    2026-08-01".
98. take_home_message L124 | "A second spring is still unchecked." | which spring and why it matters
    is unsaid | "The cap is untested on spring (target times 2027-03-15 to 2027-05-01), where
    experiment 777 found most of its gain."
99. take_home_message L121 | "safe to port" | "port" jargon; "safe" is broader than the evidence (6
    farms, 4 months) | "adopting the 1.025 constant in production did no measured harm on these six
    farms".
100. headline L98 to L107 | whole field | about 130 words | Trim to the finding and the one reason;
     drop the "4 of R0's 8" and "April-type" clauses (repeated in lessons). Also "B" and "q99" used
     undefined.
101. headline L107 | "The block holds no April-type spring." | "April-type" undefined | "The block
     holds no spring months, which gave experiment 777 most of its gain."
102. lessons L113 | "one fortnight" | the text elsewhere says "14-day block"; "fortnight" is not
     introduced | "one 14-day block".
103. lessons L115 | "0.996% to 0.981%" | unit omitted | "0.996% to 0.981% of rows".
104. advice 1 L127 | "as a bundle constant" | "bundle" undefined | "as the `quantile_cap` constant
     in the model bundle manifest".
105. advice 1 L128 | "(K-B and K-CRPS)" | see item 27.
106. advice 5 L144 | "Define B's power before a confirmation" | "power" undefined | "State before
     the run how many farm-days B needs to detect a change".
107. advice 3 L136 | "73 of 74" | see item 20.
108. advice 2 L133 to L134 | "three-quarters of its gain" | check: 0.95 of 4.19 points is 23%, so
     77% elsewhere; fine, but say "about three-quarters (-3.24 of -4.19 points)".

## Part 5. Items checked and left alone

- Method bullet leads are topic labels throughout the section, so the missing conclusion leads are a
  convention.
- "No leakage from the forecast origin." is a conclusion-style lead and is kept.
- "Check against 4.6e-06" versus tolerance 1e-4: consistent.
- The counts 79 + 169 = 248, 54 + 50 + 53 + 91 = 248, R0 fails 3 + 5 = 8 = 1 + 5 + 2 + 0, PB fails 0
    - 5 = 5: all close. The 18 inputs count closes (10 + 4 + 1 + 2 + 1).
- R0 3.23% versus 6.50%: "half" holds (0.497).

## Triage by the worker

- Accepted: the opening split into three paragraphs with B, farm-day, clear-forecast, the cap,
  `capacity_before`, refit, CRPS, and the verdict scale defined (items 1 to 15); the take-home
  paragraph shortened (16); the heading renames, with no inbound links to the old anchors (24, 25);
  the count mismatch, now 78 of 79 under the refit of 2026-05-01 (20); "all at one farm" (21); the
  farm-day, block, and "such" wording (22, 51, 92); the Amendment duplication (23); the overclaim
  "no measurable harm" (59); the misattribution in `take_home_message` (95); expanded acronyms (78
  to 83); "cost", "plan treats", "rule judges" (66, 68, 69); "neural network" for bare "network"
  (70, 71); the month list that read as dates (87); the unit and negative-zero fixes (90, 91); the
  "268,711 rows" figure, removed because no printed report shows it (62).
- Rejected: item 84 (naming Opus a large language model) and item 85 (smoke run), because the page
  names the review tier in the `ml-experiment` skill's own words and the smoke run is described in
  plain words; item 18 (no finding); item 27's bare labels were replaced by pointers to named
  sections, not links, because the sections have no stable anchor.
