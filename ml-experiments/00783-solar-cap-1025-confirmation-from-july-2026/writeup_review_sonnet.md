# Write-up review of result.md against the printed reports (Sonnet)

Checked: front matter and body against scores/score_report.txt, verdict.json, report_tables.txt,
report_stdout.txt, checks/ logs and reproduction.json, and the text of the three SVG figures.

## Findings

- Headline says the cap binds on "73 of 74 clear farm-days" under the refit of 2026-05-01. The
  page's own table and report_tables.txt (by refit) give 78 of 79 for that refit. 73 of 74 is the
  July calendar month (by-month table). The headline mixes the two groupings. (The lessons and
  advice use "73 of 74 in July", which is correct for the month.)
- Take-home message and headline: "The 5 farm-days that still fail are mostly at one farm". Printed
  by-farm table: all 5 of PB's failing farm-days are at the one farm (Solar farm C: 5 R0, 5 PB).
  "Mostly" understates it. Minor.
- "268,711 rows" in the page is not in any printed report or log (score_report.txt,
  report_tables.txt, report_stdout.txt, checks/). It could not be checked.
- The leave-out block is "block 6" in verdict.json (counted from 0) and block 7 in the by-block
  table (counted from 1; 33 farm-days, 3 failing, none removed). The page's description (the block
  with the most failing farm-days, 3, none removed) and its -1.40 [-3.23, +0.15] match (3 of 215 =
  1.395). Not an error, but the page never says which index.
- Note: the failures/ folder holds one facet error from an earlier run of e00783_report.py. The
  figures exist and carry no error, so this is not a page fault.

## Everything else matched

- B: 3.23% to 2.02% (8 to 5 of 248), -1.21 [-2.92, +0.13] at 97.5%; upper end +0.13 equal at 95%.
  8/248 = 3.226%, 5/248 = 2.016%. Three farm-days removed.
- CRPS 3.4181 / 3.4182, +0.0001 [+0.0000, +0.0002]. MAE 13.2158 both, -0.0000. T 0.4471 / 0.4486,
  +0.0015 [+0.0001, +0.0034], 0.3% of R0's T. Share above q99 0.996% to 0.981%, -0.0001. Coverage of
  q95 and q99 for R0 and PB. q01 and q05 below-shares 0.0134 and 0.0269.
- Median minus mean per farm, R0 and PB: all twelve values match, and each moves by under 0.01.
- Refit table: 79/3/0/78 and 169/5/5/34. By month: July 3 to 0, August 1, September 1, October 3,
  all unchanged after July. By farm: B 54/1/0/26, C 50/5/5/25, E 53/2/0/24, A+D+F 91/0/0/37. 4 of
  R0's 8 failing farm-days bind at the cap, so 4 have a q99 peak below it.
- Power paragraph: 9 blocks, 5 hold an R0-failing farm-day (blocks 1, 2, 3, 7, 9).
- R0 reproduction 4.6e-06 (4.59e-06 and 4.11e-06 in the two logs), under 1e-4.
- Predictions: R0's B 3.23% is in 3 to 8%; B contrast -1.21 is in -3 to -0.5; CRPS +0.0001 is inside
  +-0.002; verdict `partly supported` is allowed.
- Decision rule, clause by clause. (a) Controls pass: reproduction under 1e-4, at least 4 blocks
  changed or failing (5), R0's B 3.23% is at least 3.0%. (b) Fails to fire: CRPS lower end +0.0000
  is not above +0.02. Harm guard, all five clauses True in verdict.json: CRPS upper +0.0002 is below
  0.02, CRPS lower is not above 0.005, T upper +0.0034 is below 5% of 0.4471 (0.0224), share above
  q99 0.98% is at least 0.5%, and no farm harmed (all farm CRPS contrasts about 0.0001). (c) Fails:
  the B upper end +0.13 is not below zero. (d) Holds: guard passes, B point -1.21 is below zero.
  Verdict `partly supported` follows. Leave-out B -1.40 is below zero and the point is below -1.0,
  as the page says.
- Figures: no dates, no farm names, and no farm labels in any SVG (only hour-of-day, days since
  origin, "Farm-day N"). The page names farms only by the shuffled labels A to F.

## Verdict

The headline has one grouping error (73 of 74 attributed to the refit instead of the month), and one
count ("268,711") is unverifiable from the printed reports. No other number is wrong, and the
verdict follows the rule.

FAIL
