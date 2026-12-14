# Experiment 803: triage of the first Opus plan review

Every finding is accepted unless a reason is given.

## Blocking

- **B1 (no gradient into stage 1 in `H3`):** accepted. Stage 2 reads the mixture's mean, standard
  deviation, and skewness per group, in closed form, not quantiles. The moments are also
  independent of the order of the three components, which differs between networks (a second
  fault the review did not name). `test_e00803_code.py` checks a non-zero gradient on stage 1 in
  `H3a`.
- **B2 (`H3` start network and the trap):** accepted, with one departure. `H3` starts from the
  all-rows stage 1 network, because it is the network that forecasts the test month; a fine-tuned
  out-of-fold network would not be. The page states that the joint training reads in-sample
  forecasts, names learning rates, epochs, and patience, early-stops on 799's held weeks (which the
  all-rows network never trained on), and keeps `H1`'s weights when the held-out loss does not
  improve. The manager can overrule the choice of start network.
- **B3 (knot leak):** accepted. The held block reads the last knot before it, the page prints
  out-of-fold against test-month errors per fold and by year, the futility gate prints them, and the
  bias direction is no longer predicted. The clamp does not remove the leak, and the page says so.
- **B4 (raw Elexon series):** accepted. The group panels stay private; only the national panel and
  the group statistics are published.

## Should fix

- **S1 (power):** accepted: 62 to 100 MW, and "supported" needs roughly 10%.
- **S2 (route versus training rows):** accepted: screen-only control `H1-all15`, and the wording that
  C1 cannot attribute a difference to the route.
- **S3 (cost and budget):** accepted: the sums are in the Compute section (7.6 hours centrally, 16.5
  at the upper figure), the budget is the manager's own 20-hour line with a stop line per stage,
  and `H1-P` is outside the line.
- **S4 (`K1-P`):** accepted: descriptive and outside the family, with a prediction, and the full run
  goes ahead on plain K1 if D1 has not reported by 2026-12-19.
- **S5 (stage 2 recipe and columns):** accepted: held rows, learning rate, epochs, patience, flat
  weights, no knots, and every national-row column that K1 reads.
- **S6 (step 2 and the standardiser):** accepted: step 2 stays in the out-of-fold networks, quality
  is printed by year, and the fold's standardiser and target scale are reused with the reason.
- **S7 (embargo):** accepted: 3 days kept, with the argument that held targets are lag inputs and not
  labels, and that the knot rule and the diagnostic address the level channel.
- **S8 (14,000 hours):** accepted: the arithmetic gives about 16,800 hours before the embargo, the
  page prints the exact count, and `H1-held` is exempt from the 10,000-hour rule.
- **S9 (licence text):** accepted, with the suggested wording and the other sources.
- **S10 (futility gate):** accepted: `H1`'s 3-seed mean against K1's 3-seed mean.

## Nits

- N1 (chain count): recounted to about 1,350. N2: stated. N3: the SF settlement run is named.
  N4: `test_e00803_code.py` is in the Files section. N5: "trusts" is now "weights". N6: rewrapped.
