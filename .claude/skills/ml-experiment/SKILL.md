---
name: ml-experiment
description: >-
  How to run a small, focused ML experiment that tests one hypothesis about improving the
  Flexpectation production forecast, and keep its result where a later experiment can find it, as
  a `result.md` of about a screen plus its Method and Files sections, and an immutable set of
  predictions. Load before planning, running, or writing up an experiment under `ml-experiments/`,
  before adopting a change into a family's research default, and before an overnight session. A
  question that needs a long report, several scientific questions, or a new dataset as its main
  subject is a study; use the `study` skill for it.
---

# Running an ml-experiment

An ml-experiment tests **one hypothesis**, such as "adding ERA5 pre-training lowers the PV
forecast's CRPS", and ends in a verdict: supported, refuted, or inconclusive. The write-up is about
a screen long, plus a Method section and a Files section. An experiment is free to use its own
metric or its own probabilistic output, so it often cannot post to the leaderboard. A **study** is
the other kind of work: a long report that answers several scientific questions, often on a new
dataset, run with the `study` skill.

**"Experiment" means only an ml-experiment.** A pass of the production pipeline over the
cross-validation folds is a cross-validation run, which the production repository
([nged-substation-forecast](https://github.com/openclimatefix/nged-substation-forecast)) runs and
documents at <https://openclimatefix.github.io/nged-substation-forecast/cross-validation/>. Adding
an improvement to the production pipeline after an experiment supports it is updating the pipeline,
and the cross-validation run that follows checks the update. That run is not a second experiment.

**Work autonomously by default.** Plan, run, review, and write up without waiting for the
maintainer. When the maintainer asks to review the plan first, push the plan, say so, and wait for
a reply. Two decisions always belong to the maintainer: **spending money** (a download or compute
that would cost more than £30, whatever the mode), and **accepting a data licence** in someone's
name.

## Step 0: write the hypothesis, then size the experiment

**State the hypothesis before any result exists.** It has three parts, written into the front
matter of `result.md`: the claim, a prediction that could fail (a direction and a size of effect),
and the decision rule (which interval, against which benchmark, would count as support).

**State the smallest gain worth the cost of porting the change, and set it by that cost.** A change
that costs nothing in production, such as a different column, training start, or loss, is worth
porting at any gain whose interval excludes zero, so its threshold is zero. A change that adds a
model, a data source, or a pipeline step needs a threshold that pays for the added complexity. Write
the threshold into the decision rule, with the reason. Do not copy a threshold from an earlier
experiment, because a paired contrast on the same rows often resolves gains much finer than the
whole-sample figures a theme's Research plan page quotes.

**Size the experiment, and write one line for each question:** what gets stored, whether more than
one design would defensibly test the hypothesis, and whether the experiment spans code whose callers
you could not name without searching. This repository holds no production serving path or
degradation rule, so an experiment never touches either.

- **Every size follows this order, and the code review comes before the first run.** Sonnet writes
  the plan and the code. A fresh Sonnet agent that did not write the code reviews it before the
  first fit or scoring run that produces numbers you will quote (leakage, the fit stopping at the
  fold's `train_end`, the scoring, and a match with any recipe the code copies), and you fix the
  problems. If the first review flagged many problems, a second fresh Sonnet agent reviews the fixed
  code. Then run the code, review the results, write up, and review the write-up. A free re-score of
  stored forecasts follows the same order.
- **Simple** is a permutation of settings the pipeline already has (input-feature sets, a
  hyperparameter, a loss), with no new data and no new method. It gets the order above with one
  Sonnet code review, one Sonnet reviewer who checks the write-up against the printed report, and
  one Sonnet reviewer who runs the prose review that "The write-up" describes.
- **Anything else** adds a Sonnet review of the plan, and the maintainer reviews the plan only if
  asked. It gets the same Sonnet code review before the first run, a Sonnet review of the write-up
  against the printed report, and a second Sonnet reviewer who runs the prose review.
- **Reviews default to Sonnet, except where the manager's brief names Opus.** A manager assigns Opus
  to the review of a plan, of risky code, or of a result that decides what happens next. With no
  manager, use Opus only when the experiment is very complex or the result is very surprising,
  because two Opus reviews per experiment use too much quota.

**After the code review and before the first fit whose numbers you will quote, run a
real-environment smoke test.** A code review is not a substitute for the smoke test. The unit tests
and the review read code that has never run on the real device or the real files. In experiment
732, two bugs failed every fit within seconds. Both sat on the `cuda` branch that every CPU test
skipped: a call to a function that does not exist, and a CUDA tensor passed to `.numpy()`. The
smoke test has three parts, and the synthetic-data check on the data files in "Standing practices
for every new experiment" is one more smoke check of the same kind.

- **Run one epoch (or one boosting round) of every arm on the real device and the real input
  files.** Read the input files from `DATA_PATH_INTERNAL`, and write every output to a scratch
  folder such as `.claude/scratch/`, not to the experiment's data folder. Take each arm through its
  checks on the fitted model, its prediction step, and a read of its stored predictions by the
  scoring code.
- **Run every later stage once on validation rows only** (score, report, figures). Validation rows
  are the rows that the plan names for early stopping and selection, and the smoke test never reads
  the fold's test months.
- **Keep three cheap guards in the code.** Add a test that every attribute taken from an imported
  module exists. Make the failure record store the exception message and the traceback. Make a
  failed chain exit with a non-zero code that differs from the exit code of the launcher that
  refuses to start a job while the GPU is busy.

Either size then runs the triggers in "Audit before merge", below, and gets an audit if one fires.

Work in a worktree, and run the CI steps listed in "Merging", below, before each push. Make one
commit per review, and triage each review's findings: verify each finding, and record each rejected
one with its reason. An experiment merges on its own under "Merging", below, so it does not stop for
human review.

**A download follows the `data-download` and `data-validation` skills.**

## Where the pieces live

- **The id and the slug.** Call `studies.experiment_store.reserve_experiment(slug=...)`. It returns
  the next id, written as five digits, and creates `data/ml-experiments/<id>-<slug>/`. Make the slug
  descriptive. Export `DATA_PATH_INTERNAL` as this repository's `CLAUDE.md` says before calling
  `reserve_experiment`. Without it the id comes from the research checkout's own `data/` folder,
  which holds few ids, and collides with an id another session has taken.
- **The write-up:** `docs/ml-experiments/<id>-<slug>/result.md`, with its figures beside it. The
  page is not in the navigation, because the generated Experiments table of its theme links to it,
  so do not edit `mkdocs.yml`.
- **The themes:** every experiment belongs to one theme, a folder under
  `docs/ml-experiments/themes/` with a Summary (`index.md`), an Experiments page, and a Research
  plan page (`plan.md`). The Experiments table and the planned-experiments table are generated from
  the `result.md` front matter when the documentation is built, so the experiment's front matter is
  the only entry to write.
- **The code:** `ml-experiments/<id>-<slug>/`. Name every script with the id in a valid module form,
  such as `e00012_fit.py` and `e00012_report.py`, because no two scripts under `studies/` or
  `ml-experiments/` may share a basename. A script may import its own folder, the folder of an
  earlier experiment or study, `studies.*`, and the other reviewed packages, and nothing in `src/`
  or any other package imports it. Run a script that imports from another folder with that folder
  on `PYTHONPATH`, because only the script's own folder is on `sys.path` otherwise. An example is
  `PYTHONPATH=ml-experiments/<earlier-folder> .venv/bin/python <script>`. Run every Python command
  inside a memory-capped `systemd-run` scope, as the `ml-experiment-manager` skill's "Compute
  slots" section describes. An experiment has
  no tests of its own scripts; the machinery it calls is tested in `src/studies/`.
  **Commit every script that wrote a stored file or produced a number the page publishes.** That
  includes the code that built a cached input table which a later experiment reads, and the
  `result.md` names the table's lineage. A script that exists only in a worktree, a scratch folder,
  or `data/` cannot be audited or rerun. **Do not rerun a published script unless the manager
  assigned you the rerun**, because all worktrees share one data folder and a rerun overwrites the
  evidence that other worktrees' pages cite.
- **Reuse of an earlier experiment's code:** when a script imports another experiment's module,
  name that experiment's folder in the `result.md` bullets. Never edit an earlier experiment's
  script after its PR merged, except to fix a bug, and record that fix in the later experiment's PR
  and `result.md`. The earlier result is immutable, so a fix that would change its numbers is
  made only together with a correction to the earlier `result.md`; otherwise copy the code into the
  new folder.
- **The predictions:** `data/ml-experiments/<id>-<slug>/predictions/<name>/`, written with
  `experiment_store.write_predictions`. The folder is private and never committed.

**`result.md` is the plan first and the write-up second.** Commit it with status `planned` before
the code runs, so the commit order proves the hypothesis came first. Push that commit to the
experiment's own branch, and do not open a pull request for it. Its front matter holds the
`id`, `slug`, `theme`, `also_relevant_to`, `status`, `size`, `hypothesis`, `prediction`,
`decision_rule`, `benchmark`, `row_set_id`, and `metric`, and, when finished, the `verdict`
(`supported`, `partly supported`, `small gain`, `not supported`, `refuted`, `inconclusive`,
`invalid`, or `failed`), `best_arm` with its headline number, `headline`, `lessons`,
`take_home_message`, and `advice` (below). A finished experiment also has `production_status`
(`candidate`, `adopted`, `superseded`, or `not-for-production`) and `adopted_in` (the model release
number, or `none`). `kind` is `change` (the experiment asks whether a research default plus x
beats the research default) or `other`, and it is required from id 320 up. `promoted_to` is always
optional, needs `kind: change`, and names the version of the research default that the
experiment created, such as "Primary demand research default 2". Every result has the same front
matter, so a later session finds results with `grep` over `docs/ml-experiments/*/result.md`.

**`theme` names exactly one theme folder under `docs/ml-experiments/themes/`, and `also_relevant_to`
lists the other themes the result bears on (an empty list if none).** The experiment appears in the
Experiments table of its own theme as "primary" and of each listed theme as "also relevant". An
experiment that fits no existing theme takes the closest theme. A new theme should cover several
related experiments, and is a folder under `themes/` with `index.md`, `experiments.md`, and
`plan.md`, plus an entry in the `mkdocs.yml` navigation.

**`take_home_message` is two or three plain sentences saying what the result means for the forecast,
and it is required for every experiment with an id of 103 or more.** Write it for a reader who has
not opened the page, with no jargon, and put the effect on the forecast first. It is shown in the
Experiments table of each theme. `uv run python scripts/mkdocs_hooks/experiment_tables.py --check`
validates the whole front matter, and `... --theme <theme>` prints a theme's Experiments table.

**`advice` is a YAML list of one-line imperatives for future experiments, and a result is not
finished without it.** Each item says what to do and where it applies, and ends with a pointer to
the evidence, such as a planned contrast (C1) or a section of the write-up. For example: "Put recent
power in the stage 2 calibrator, not in stage 1b, for Primary substations (C1)." Write each item as
a folded YAML scalar (`- >-`), wrapped at 100 characters, so that it makes sense without the page
around it. Write the items from the write-up's lessons and headline contrasts, and drop any item
that no number or statement in the write-up supports. The field is separate from the `lessons`
summary and the page's lessons section, which explain the reasoning, and from `production_status`,
which says whether the winner is ready for production. Before planning a new experiment, read the
earlier advice with `awk '/^advice:/{f=1; print FILENAME} /^[a-z_]+:/&&!/^advice:/{f=0} f'
docs/ml-experiments/*/result.md`, which prints a whole list however long it is, and say in the plan
which items the plan follows and which it departs from. The overview's "What the experiments taught
us so far" section is the curated roll-up of the `advice` lists.

A plan also begins by reading `docs/ml-experiments/background/index.md`, and then
`docs/ml-experiments/data-processing.md`, which lists the processing that the data needs before a
model trains or scores on it.

## How to score

**Pre-register the planned contrasts, and score them with the existing machinery.**

- **Benchmark.** To beat an earlier experiment, read its predictions with
  `experiment_store.read_predictions(experiment_id=..., name=..., row_set_id=...)`. The function
  raises when the set covers a different row set, because scores on different rows are not
  comparable. `fold_a_tuesdays_v1` is the stage 1 pilot's row set (53 runs, all on Tuesdays, and
  the 9 generator series), and the family's evaluation protocol names the current row set.
  State a different `row_set_id` in the plan, with the reason, when the experiment needs different
  rows. No experiment scores a valid time on or after
  2026-07-01, which is kept for a finalist.
- **Interval.** Build the loss frame with `experiment_store.losses_for_bootstrap`, which pairs rows
  on the run and the valid time together and refuses arms with different seeds. Read each planned
  contrast through `studies.bootstrap.bootstrap_difference_at_level`, at the level a Bonferroni
  correction sets across the experiment's planned contrasts, with `n_resamples` raised so that each
  tail holds enough draws. A contrast counts as a gain by the `study` skill's rule: the interval
  over repeated seeds excludes zero.
- **A climatology row.** Include a month-by-half-hour climatology from
  `baseline_forecasters.climatology.ClimatologyForecaster` (local month, half-hour, and weekend
  flag, smoothed over neighbouring cells), trained on the fold's training window. The climatology
  has no seed, so repeat its rows once per seed of the arms it is compared with.
- **No calendar memorisation.** A model must not be able to memorise the calendar position. The
  stage 1 pilot found a control whose error changed by 1.1 to 3.4 points when its hour and
  day-of-year columns were removed. Use no calendar columns, or include a control without them.
  Group any inner early-stopping or cross-validation split by valid time, because repeated ensemble
  runs of one valid time would otherwise sit on both sides of the split.
- **The leaderboard.** An experiment whose output has `PowerForecast`'s columns and covers the
  reference experiment's row keys may post to the leaderboard, as the `study` skill describes.
  The scoring script lives in the production repository, so a session here prepares the file and
  leaves the posting to a session there.
- **Always report the normalised MAE of the median forecast.** Every metric table of every
  experiment includes the mean absolute error of the median forecast, normalised as the family's
  evaluation protocol defines, beside the experiment's own metrics.
- **Report four scenarios for any experiment related to load-shift events.** This covers every
  experiment that involves load-shifts even loosely, whatever the testing period. Score each arm
  and each baseline separately on four sets of rows: all rows; rows outside events and at least 7
  days after one; rows inside events; and the 7 days after an event ends. Give the performance
  metrics for each scenario, and show an example time series of each scenario, from 14 days before
  to at least 7 days after a real event where one exists. The plots follow the "Method" and
  "Files" rules of the write-up, and anonymise any generator.

**A pre-registered gate stays pre-registered.** When a reading chosen after the scores were seen
changes the verdict, report the pre-registered result first, label the later number as post hoc, and
say plainly that the experiment does not pass the gate. Write the verdict mapping (which result
gives which verdict) before the run, and label every number that comes before the final scoring as
interim.

**An experiment that finds leakage is `invalid`.** Change the verdict, say so in the first line of
`result.md`, and leave the predictions, because another experiment may have read them.

## Standing practices for every new experiment

**These practices come from the maintainer and apply unless the experiment's question is about the
practice itself.** State in the plan which of them the experiment follows.

- **New experiment code passes `ty check` without a `# ty: ignore`.** The existing suppressions
  belong to old experiments, which `ty check --add-ignore` marked when `ty` 1.3.0 reported new
  errors on them. Where a suppression is unavoidable, such as the Altair chain-type bug in the
  `ty-workarounds` skill, name the one rule that `ty` printed and add a comment saying why. Old code
  copied into a new experiment does not carry its old suppressions over: fix the copied code
  instead.
- **A file covered by a source-hash gate stays byte-identical.** Several experiments fingerprint
  their own source (experiments 710, 740, 746, 754, 759, 770, and the scripts that check a shipped
  bundle), so a comment edit or a `# ty: ignore` in a covered file voids a gate or refits finished
  work. Silence `ty` for such a file with a per-file override in `pyproject.toml`, naming the
  rules. Before editing a script of an earlier experiment, grep for the gates that hash it.
- **Refit monthly in research and development.** Weekly refits belong to the cadence question and to
  a gate that reproduces a stored weekly result.
- **Use cleaned data everywhere.** Training rows, lag inputs, inference inputs, and scoring actuals
  all drop the half-hours that the `substation_zero` rule flags. Report how many were dropped per
  fold.
- **Cut the noisy start of a short-history Primary.** Drop every D15 and D18 row before 2025-03-01,
  in training, lags, inference inputs, and scoring actuals. The cut lowered CRPS at both Primaries
  by 1% to 2%, and no longer cut helped at both Primaries.
- **Save every fitted model** (an XGBoost booster as `.ubj`, a neural network as its state file) in
  the experiment's data folder, never in git, so a later experiment can run prediction-only checks.
- **Reuse stored predictions** as controls and references before fitting anything, and say which
  experiment's rows they are.
- **Screen on a few folds first.** Rank a new intervention on four test months (one per season,
  24-month training window), pre-register the advance rule, and label every screen number interim.
  Only the full scored year can support a claim of benefit.
- **Report the tails and the cost.** Show q01, q05, q95, and q99 coverage and pinball loss, cold
  winter nights, and the avoidable-curtailment cost beside CRPS.
- **Plot examples of the forecasts.** Every write-up that scores forecasts includes a day-ahead
  forecast and the full 14-day horizon of one forecast, each against what happened, so the reader
  sees whether the bands widen with horizon.
- **Plot the load-shift events.** An experiment that scores performance during or after load-shift
  events includes at least 6 time series plots, across both metering groups, that mark when each
  event starts and ends and show how each forecast responds. State the unlogged-event caveat: NGED's
  logs may miss events, so the clean-lag rows may hold events no label covers, the harm table is
  optimistic, and the real-event slices undercount.
- **Plot the training and validation losses, where appropriate.** An experiment that fits a neural
  network, or any model that stops early on a validation set, includes a plot of the training loss
  and the validation loss against the epoch (or boosting round) for each arm, with the epoch of the
  stored model marked. Show one fold and one seed per arm where the full set would crowd the plot,
  and say which fold and seed. The plot lets the reader see overfitting, a validation loss that
  still falls when training stops, and an arm whose losses behave differently from the others.
  Save each fit's loss history in the experiment's data folder beside the model, so that the plot
  needs no refit. Leave the plot out, and say so in one line, when the experiment fits no model,
  reuses stored models for prediction only, or fits a closed-form model with no iterations.
- **Open every pull request as a draft.** "Merging" says when the pull request becomes ready.
- **Show that every input with a valid time carries only what was known at the forecast origin.**
  Show it for weather, capacity factors, and every other such input, in the plan and by a test. A
  score whose weather input looks ahead is voided. State any other look-ahead on the page, with the
  series and folds it affects.
- **Stream scoring one fold or one seed at a time, and state the expected peak memory in the plan.**
  A scorer that loads every seed at once scales with the seed count. Estimate the peak from column
  widths and row counts, run it under a memory-capped scope, and record the measured peak.
- **Send the manager a "fits starting" line** with the fit count, the projected GPU-process-hours,
  the memory caps, and the cores.
- **Write a per-phase time log** with each job's device (CPU or GPU), start time, and end time. Sum
  it into GPU-process-hours after each phase, and stop at the GPU-hours line the plan sets and ask
  the manager (or the maintainer, when no manager runs).
- **Never let a script run a stage past its review gate.** A phases script checks that the review
  marker for the next phase exists before it starts that phase. A run, an edit, or a calculation
  that came before its review is a breach: disclose it in `result.md` and the PR body, and treat its
  outputs as unreviewed until the review passes.
- **Record the new hash of every edited reviewed script, and get a re-check limited to the diff
  before the script runs again.** A change to a loader also gets a read-only equivalence check
  before the edit.
- **A review marker hashes the files the experiment adds or edits, not the files it only imports.**
  Keep the gate for new fit code. A phase refuses to run without a marker, and the marker records
  the hash of every file the experiment adds or edits, in its own folder or elsewhere. The
  experiment's own scripts, such as its driver, its configuration, its seeds, and its training
  windows, still get the normal phase review.
- **A refit that reuses an earlier experiment's reviewed code without editing it does not hash the
  earlier experiment's import closure.** Instead, the reviewed commit is the commit named in the
  earlier experiment's own review marker. A read-only Opus reviewer runs `git diff <reviewed
  commit>..HEAD` over the reused files, over `pyproject.toml`, and over `uv.lock`, and writes a
  verdict file in the new experiment's folder. The verdict file records that command, so the
  worker's own list of changed files is never the evidence. A change to a pinned package counts as
  a changed line. The verdict file gives, for each changed line, either the evidence that no entry
  point of the experiment reaches the line or the evidence that the line computes the same values:
  a comment, a type hint, a renamed local variable, a `# ty: ignore`, or an equivalence test run on
  stored inputs. When in doubt, treat a line as reachable. The verdict file ends with a line that
  reads `PASS` or `FAIL`. After a `PASS`, the worker writes the new experiment's own marker, which
  cites the verdict file and the review of the experiment's own scripts. After a `FAIL`, the worker
  stops and tells the manager.
- **The review gate has two tiers, set by the plan's GPU-process-hours and by whether the fit code
  is new.** The tiers differ in markers and not in reviews: a marker records that a review happened,
  and the review is what catches mistakes. The plan names the tier before any run, and the manager
  confirms the tier in the brief (the maintainer confirms it where no manager runs). Where both
  tiers could apply, the full tier wins. The smoke test of the "Standing practices" section runs in
  both tiers.
    - **Light tier: a verdict file and no markers.** The tier overrides the marker steps of the
      three bullets above. It covers two cases. One is a refit that reuses reviewed fit code
      without editing it, whose plan puts all the refits of that code in one brief or series under
      about 1 GPU-process-hour. The other is CPU-only scoring and analysis that fit no model of any
      kind. The read-only Opus reviewer of the reuse bullet writes the verdict file, ending in
      `PASS` or `FAIL`, and for scoring and analysis that reviewer reads the new scorer and driver
      code. The verdict file states the tier, the plan's GPU-process-hour estimate, and the commit
      or the file hashes it reviewed. The scripts need no marker check, and a worker starts the run
      after a `PASS`.
    - **Full tier: every marker.** The tier covers any new or edited fit code, and any run whose
      plan puts it above about 1 GPU-process-hour. The scripts check each phase's marker as the
      "Never let a script run a stage past its review gate" bullet says, and the Opus code review
      of new fit code stays.
    - **A light-tier run has a hard cap.** The launcher sets the cap at about 1 GPU-process-hour,
      for example with `systemd-run`'s `RuntimeMaxSec=`, so a wrong estimate ends the run. Outputs
      produced past the cap are unreviewed. An edit after the `PASS` voids the verdict. In both
      cases the worker stops, tells the manager, and does not restart until the full tier's
      reviews and markers exist.
- **Test a harness at mid-day onsets, and check its output against an oracle.** A unit test that
  places an event at midnight can hide a divisor that starts the day at midnight instead of at the
  event's first half-hour, and a divisor that started the day at midnight inflated one earlier
  experiment's follow share (the share of an injected load shift that the forecast copies) by 3% to
  9%. For any measure of how a forecast follows an event, include a test with a mid-day onset and an
  oracle check of the share.
- **Show a "synthetic world gallery" in every plan and write-up of an experiment that simulates
  data.** Simulated data includes a dispatchable generator, solar output, steps in bulk supply point
  demand, and real days with simulated events added. The gallery is plenty of plots of each
  simulated component's own output in a variety of scenarios, each component shown separately,
  beside real-data aggregates where publishing is allowed (never a metered generator's real series).
  Show the gallery in the plan before the first fit, and again in the write-up. Also run a smoke
  check on the data files the fits read: each simulated component must be nonzero in the rows where
  that component should produce output. One run had silently zero solar output in 37.5% of its test
  rows, because a threshold in its cloud-cover rule could never be met, and no unit test, gate, or
  leakage check caught it.
- **Check anonymisation before the PR leaves draft.** Published numbers for NGED's metered
  generators are aggregates only, with no generator name, identifier, size, dates, or register
  values.
- **Keep working through a large context.** Claude Code compacts the session's context
  automatically as it nears 400,000 tokens, so a session does not stop or hand over because its
  context is large. Keep a short `HANDOVER.md` in the experiment folder, updated after each phase,
  each fit launch, and each review, and read it after a compaction. The manager starts a successor
  session only for a strong reason.

## Use the compute the slot gives you

**Run independent work in parallel, up to the slot's budget of cores and GPU memory.** Series,
seeds, arms, folds, and refits that do not read each other's output can run side by side. A job that
fits many small models, such as one per series or one tiny update per day, cannot keep a GPU or many
cores busy one model at a time.

- **Check utilisation in the first minutes of a long run.** Look at `uptime`, `nvidia-smi`, and the
  job's own CPU use. If the job uses well under its quota and will run for more than about 30
  minutes, split it into parallel workers before letting it run on.
- **Stay inside the slot.** The worker count times the threads per worker stays at or below the
  slot's cores, and the workers' GPU memory adds up to no more than the slot's share. Set each fit's
  memory cap from its measured peak, and run no more concurrent fits than the slot's cores and free
  memory allow. Ask the manager before exceeding any of the three.
- **Keep the results independent of the schedule.** Fix the seed of each job, write each job's
  output to its own file, and write it atomically, so that a run in parallel gives the numbers a run
  in series would, and a crashed worker is rerun without touching the others.

## Keep the theme's Research plan page current

**Update the owning theme's Research plan page (`docs/ml-experiments/themes/<theme>/plan.md`) in the
first commit that adds the `planned` `result.md`, and again in the pull request that adds the
finished write-up.** An experiment opens one pull request, when its result is ready, and the plan
commit is the first commit in that pull request's history. No pull request is opened at plan time
unless the manager's brief asks for a draft plan PR, which then becomes the experiment's one pull
request with the plan commit first in its history. A change to `src/studies/` that the experiment
needs is the exception: open its pull request as soon as the module is ready for review, because the
module needs its own review. The planning commit updates the experiment's row in the priority table
at the top of the page with its id, the question in one line, the priority, what it waits for, and
the state, and commits the `result.md` with `status: planned`, which the page's generated
planned-experiments table then lists. The finished commit deletes that row and the experiment's
proposal section from the page, sets the final `status`, `verdict`, and `production_status` in the
front matter, and writes `take_home_message`. Nothing else is edited: the Experiments table of the
theme, and the candidates table on the overview, are generated from the front matter. An idea the
maintainer has agreed to run but that has no folder yet goes in the priority table marked
"Proposed". An experiment that ends `invalid` or `failed` keeps its `result.md`, and its
`take_home_message` says why.

**Name every experiment in a series with the same topic words in its slug, so a reader can find the
series by eye.** Write the slug as a few words naming the topic and the part, such as
`switching-event-detector-part-1`.

## Exploratory series

**When the question is exploratory, run a series of small experiments, each designed from the
result of the one before.** A question is exploratory when no single hypothesis yet states what to
test, such as "can switching events be found in the telemetry at all?" or "can embedded solar be
separated from substation demand?". A series replaces one large pre-registered experiment, which
would spend its whole budget before anything is learned. Every experiment in the series still has
its own `result.md`, hypothesis, prediction, decision rule, and stop rule, and the series shares one
topic in the slugs of its experiments.

The loop has two steps, repeated:

1. **Opus plans one experiment, chosen to learn as much as possible about how to proceed.** Make the
   first experiment fast to run. It may be data analysis with no model training, for example a look
   at whether the events in a log are visible in the telemetry at all. It produces plenty of plots
   of the data (load the `dataviz` skill, and show the raw data before any model output). A first
   Sonnet agent implements the code, a second Sonnet agent reviews the code, a third Sonnet agent
   runs the experiment, and a fourth Sonnet agent gathers the results into the write-up. Each agent
   works from the files and never starts a sub-agent of its own.
2. **Opus reads the results and decides what comes next.** The decision rule depends on how many
   experiments the series has run and on what they found:
    - **The results are positive.** Opus designs the next experiment, which builds on the finding,
      and the loop repeats.
    - **The results are inconclusive or negative, and the series has run only one experiment.** Do
      not stop yet. Opus designs a second experiment that attacks the problem from a different
      angle, such as a different signal, a different data source, or a different way of scoring.
    - **The results are still negative after at least two experiments.** Stop the series. The last
      write-up says what was tried, what the data showed, and what would have to change for another
      attempt to be worth running.

Each write-up in a series ends with a short "what the next experiment should answer" paragraph,
written after Opus has read the results. The experiment's own session does not start that next
experiment. The maintainer decides when each step runs, and may stop the series at any step.

**When a series of more than three experiments finishes or pauses, write one summary report that
tells the whole story.** A series is a set of experiments sharing a topic in their slugs. The report
is the Summary page of the series' theme, `docs/ml-experiments/themes/<theme>/index.md`. The report
refits nothing: it collates figures and numbers from the existing write-ups into one page. Its three
parts, in this order:

- **What the data looks like.** Plots of the raw data and of the labelled examples, with one plain
  sentence each, taken from the series' first experiments.
- **What worked.** The findings that changed the best guess or the next step, each with its headline
  number, interval, and the figure that shows it, and the one-line take-home first.
- **What was tried.** A table of every experiment in the series with its id, the question in one
  line, the verdict, and the headline number, so a reader can see the refuted ideas without opening
  them.

Keep the report short, link every experiment to its `result.md`, and use the figures already
committed. A Sonnet agent writes it from the write-ups and one Sonnet agent reviews it against them.

## Adopting a change into the research default

**Each target family has a research default, and a change to it is adopted one change at a time.**
`docs/ml-experiments/research-default.md` defines the families and the cadence. The family's
evaluation protocol (`docs/ml-experiments/evaluation-protocol-<family>.md`) defines the headline
metric, the folds, the tolerances, the minimum gain by tier, and the adoption conditions. Every
`change` experiment records `protocol: <family>-v<N>` in its front matter, and
`docs/ml-experiments/research-default-log.md` lists each family's versions. Read the rule page
before planning any experiment that could improve a family's forecast. Do not write a metric, a
tolerance, or a minimum gain into the plan for a `change` experiment, because the family's protocol
owns them.

**Naming checklist for a `change` experiment.**

- Set `kind: change` in the front matter, and `kind: other` for a diagnostic, an audit, a data
  check, or a detection or decision study.
- Cite the version by its full name in the plan, in every `result.md`, and in the pull-request body,
  for example "default plus x versus Primary demand research default 1". Never write "default 3" or
  "v3" alone.
- Name the two arms "default" and "default plus x", and report the research default's absolute score
  against BG2, `manual_heuristic`, and `climatology`.
- Say whether the change is tier 1 (acts on stored forecasts) or tier 2 (acts inside a fitted stage,
  with the default's code imported from the folder of the experiment that holds it), and which
  complexity tier sets the minimum gain.
- State the family's lead range in the headline caveat. NGED care about the 1 day to 10 day horizon,
  so a shorter range, such as 12 to 36 hours for metered solar farms, is a limit on the result.
- If the experiment evaluates a blend, report each constituent model family alone beside the blend.
  The single-family table comes first, and the page states the blend's added value over the best
  single family, with an interval.
- If the adoption conditions of the family's evaluation protocol hold, set `promoted_to` to the new
  version's name, and add a row to the log in the same pull request. If they do not, the verdict
  stays and the result is a candidate.

**`small gain` is the verdict for an interval that excludes zero in the predicted direction but
falls under the stated threshold.** It is not `inconclusive`, because the direction is established.
The write-up says how large the gain is and what the change costs, and the experiment is flagged
`candidate`. A change that wins on the gain condition but is not adopted is also a "candidate" in
the research-default rule's sense, which is separate from `production_status: candidate` and from
`production_status: adopted`, which mean production. The rule's rebase section says how a candidate
is retested against the current research default, and a candidate is not stacked with other
candidates in a combination experiment.

## When a winner reaches production

**Flag each finished experiment for the next model release.** Set `production_status` in
`result.md` to `candidate` when the verdict is `supported`, `small gain`, or `partly supported` and
the result is worth considering for the next model release, and to `not-for-production` for a
diagnostic, a refuted idea, or a stage that failed its test. The overview's "Candidates for the
next release" table is the agenda for the maintainer's release review.

**The pull request that cuts a model release records which experiments it adopted.** In that pull
request, set `production_status` to `adopted` and `adopted_in` to the model release number in each
incorporated experiment's `result.md`, and add a row to the model-releases log in the production
repository listing the experiments the release incorporates. The pull requests that port the winners
earlier do not set `adopted_in`, because the release number does not exist until the release is cut.
A later experiment that overturns an adopted result sets `production_status` to `superseded` on the
old experiment and names the new one in its `take_home_message`. The production repository owns the
release routine (its `release-model` skill) and the release log
(`docs/live_service/model-releases.md`, published at
<https://openclimatefix.github.io/nged-substation-forecast/live_service/model-releases/>). A session
here sets the two front-matter fields and leaves the release log to that repository.

## The write-up

**Lead with the single most useful take-home message of the experiment, in plain language, in the
write-up and in every report to the maintainer.** The take-home message says what the experiment
taught us, and it matters most when the hypothesis failed. A bare verdict word such as "refuted"
tells the reader what did not work and nothing about what to do next. State what the result rules
out, what it narrows the search to, and what the next experiment should therefore try. For example,
write "A second weather forecast adds almost nothing to the solar forecast, so the limit is the
quality of the sunshine forecast itself, and a source of a different kind is the next thing to try",
and give the verdict word after that sentence. A refuted hypothesis still shrinks the space of ideas
worth testing, and the take-home message is where the experiment says by how much. Keep the message
honest: do not turn an inconclusive result into a finding, and say plainly when the experiment could
not tell.

**Open `result.md` with a few plain sentences that say what question the experiment asked, how it
went about answering the question, and what it concluded.** Write them for a reader who has not seen
the experiment or the plan. The opening uses no jargon: it names what was tested
in ordinary words, says what each number is a number of, and leaves the arm names, the check names,
the abbreviations, and the decision rule to later sections. Test every phrase by asking "what is
this a share of?", "what was put into what?", and "what does this label stand for?". A sentence such
as "injected solar-farm output is recovered to within 25%, but the real series pass the four checks
at 6 of 8 Primaries" fails all three: it does not say what the output was injected into, what the
25% is a share of, or what the four checks test. Write the same finding as, for example: "We asked
whether the power a substation draws can be split into ordinary demand and the output of rooftop
solar panels. We added the recorded output of a real solar farm to a substation's demand, and
checked how much of it a fitting method could find again. The method found about 77% to 85% of it.
At 2 of the 8 substations, other checks suggested the answer could not be trusted." The verdict word
and its numbers follow in the next paragraph, with each term defined where it first appears.

**Give `result.md` a concise but thorough "Method" section, written as three groups of bullets:
the architecture, the training regime, and how performance was measured.** A reader who wants to
judge, reproduce, or build on the result should find every design choice in the Method section,
without opening the code. Bullets are right in the section because each item is a simple,
independent fact. Each bullet is one full sentence, names the
actual component, number, or product, and says what each number counts.

- **Architecture:** the inputs each encoder takes (weather, date-time, lag, neighbours), the layers
  and widths, the outputs (for example quantiles, a signed depth, a survival probability), which
  parts are frozen or reused from an earlier experiment, and how the forecast is kept from using
  information after the forecast origin.
- **Training regime:** the training data (which series, which years, which weather and solar
  products, and whether the weather is ensemble forecasts or estimates of past weather), any
  synthetic data and how it is generated, the loss, the optimiser, epochs, seeds, folds, the refit
  schedule, and the GPU hours spent.
- **Measurement:** the scoring months or folds, which rows are scored and why, the metrics and the
  truth each is scored against, the baselines, how the intervals are computed, the decision rule and
  vetoes, the leads covered, and the audit checks (the results of the audit checks go in the
  "Checks" list).

Write the Method bullets for the arm that carries the headline, then list only the differences for
the other arms. The order of a `result.md` is: the opening sentences, the verdict, the figures, the
"Checks" list, the "Method" section, and the "Files" section last.

**A page may say that it reuses an earlier experiment's architecture, training regime, or
measurement, but it must still describe each one in full.** For example, "this experiment uses the
same architecture as [experiment 650](../00650-slug/result.md)" is allowed only when the sentence
links the write-up of that experiment and the Method section then lists the architecture, in the
same bullets as any other architecture (replace `00650-slug` with the real folder name). Each page
has to be readable on its own, so a link alone never replaces the description. The same holds for
the training regime and the measurement.

**End every `result.md` with a "Files" section that describes the Python files and the data files
the experiment used.** Write the Files section as bullets, one per file or folder. For each Python
file, say what it does and which step of the experiment it runs. For each data file or folder, say
what it holds (the columns or the arrays that matter), whether the experiment read it or wrote it,
and where it lives. Name files that an earlier experiment produced and link that experiment's
write-up. Write the paths of files under `data/` as paths, not as links, because the data folder is
never committed.

**Cite the work an experiment builds on, generously, in the plan and in `result.md`.** Whenever an
arm, a method, a metric, or a design choice comes from someone else's paper, software, or
published result, name the authors and link the work where it is first used, following the
citation rule in `CLAUDE.md`. Credit colleagues inside the project the same way: link the earlier
experiment, study, or docs page whose idea the experiment takes forward. An experiment that
re-implements a published method, such as a Kalman filter on the coefficients of a fitted additive
model, says so in its opening sentences, so a reader never mistakes the idea for ours. When in
doubt, cite.

**Keep the rest of `result.md`, apart from the "Method" and "Files" sections, to about a screen:**
the verdict in one sentence, the winner with its interval, each arm's absolute score, 2 to 4 figures
(load the `dataviz` skill), the failures, and the lessons for later experiments, which also become
`advice`. **A published page never names a generator, gives its identifier, or shows its time series
beside either.** Use the anonymised labels the `study` skill describes. Print every number the page
quotes from a committed script, as the `study` skill requires. Never call a stored file stale or
current without checking its modification time and its hash against the file that should have
produced it. An experiment that plots feature importance follows the recipe in the `study` skill's
"Design rules that keep a comparison fair".

## Running a night's experiments

When several experiment sessions run at once, the `ml-experiment-manager` skill covers the queue,
the compute slots, and the merging.

The maintainer and Claude agree the next night's experiments by day, each as a committed `result.md`
with status `planned`. The overnight session:

- **Runs the planned experiments in order.** It may add unplanned experiments up to the budget the
  agreed plan sets (for example, one that combines the night's winners), and labels each post hoc.
- **Records a failed fit** in that experiment's `result.md` with verdict `failed` and the exception
  text, and continues with the next experiment.
- **Stops between experiments, never mid-fit,** when the night's budget (hours or experiments) is
  spent.
- **Ends with a morning report as its final message:** one line per experiment that opens with its
  take-home message, then its verdict and link, what failed, and the hypotheses it proposes for the
  next plan.

**Add or fix at most five bullets in `docs/ml-experiments/background/` in the same PR as the
write-up.** The [background index](../../../docs/ml-experiments/background/index.md#update-rule)
owns the full rule, including the evidence tag every bullet carries.

**Record every new finding about data processing in `docs/ml-experiments/data-processing.md`, in the
same PR as the write-up, and read the page before scoring a detector on injected truth.** A finding
about data processing is a step that the data needs before a model trains or scores on it: a period
to cut or mask, a series to exclude, a unit, sign, or timestamp convention, a product that cannot be
mixed with another, or a check that failed silently. Write it as an instruction with a bold lead,
followed by where it applies (experiments, production, or both), the evidence with a link to the
experiment, the series and period it covers, and the confidence. Update an existing entry instead of
adding a second one, and mark the entry provisional until the experiment has had its reviews. A
result that contradicts an entry changes the entry in the same PR. Keep a rule about how to run an
experiment, such as a control arm or a scoring rule, in this skill and not on that page.

## Audit before merge

**A review that checks the printed numbers against the stored predictions cannot catch a method that
is wrong, so a result that looks wrong in any of the ways below gets an audit before it merges.**

**An audit is triggered when any of these holds:**

1. **A control fails:** a positive control, a known-answer test, or a placebo.
2. **A result contradicts its own prediction or an earlier experiment's finding,** and the
   experiment's session has not tested an explanation and recorded it in the write-up.
3. **The quantile-score contrast and the same contrast on the error of the mean or median forecast
   point in different directions.**
4. **Leaving one site out flips the sign or the verdict of a planned contrast.** A site scoring
   more than twice the median across sites is a prompt to run the leave-one-out check, not a
   trigger.
5. **A nested arm beats the arm that contains it,** such as an arm with the same model given less
   input, **or a control that should change nothing moves the score by more than its own paired
   interval's half-width.**
6. **A headline interval is more than twice as wide, or less than half as wide,** as the same
   contrast's interval in a sister experiment on the same rows.
7. **A later experiment's design depends on this result's headline number or sign, and the result
   has not been replicated.** The ordinary "what the next experiment should answer" handoff of an
   exploratory series does not count on its own.

**Who runs it, and when.** The manager, or the experiment's own session when no manager is running,
starts a fresh Sonnet agent with the audit brief, or an Opus agent when the experiment is very
complex or the result very surprising. The agent that wrote the experiment never audits it. The
audit runs after the code and write-up reviews and before the prose review. An audit is worth its
cost even when credits are short, because a wrong method poisons every experiment built on it. The
audit brief differs from a review brief: the agent re-derives the headline contrasts from the raw
stored predictions, by its own code, and tries to break them. It checks each method's assumptions,
such as how quantiles are built, how a base margin enters, and how a held value is extrapolated. It
does not re-check the printed arithmetic. The audit report goes in the private
`data/ml-experiments/briefs/` folder, and the PR triages each finding.

**A shared method is audited once, where it lives.** A method reused from `src/studies/`, such
as a spread model or a base-margin helper, counts as checked only once its own tests or an audit
cover the property in question. An experiment that is first to depend on an unchecked property
audits it there. The fix lands in its own reviewed PR to `src/studies/` first, as "Merging"
requires. The experiment either waits for that PR or records the unchecked property as a caveat.

**Every write-up carries a short "Checks" list of bullets after its figures, triggered or not:**

- **the median forecast minus the mean forecast, per site,** which exposes a spread that shifts the
  forecast;
- **the error of the mean or median forecast beside every quantile-score contrast,** which exposes
  trigger 3;
- **which triggers fired,** with a link to the audit's findings and how each was triaged.

## Merging

**An experiment's PR may be merged without waiting for the maintainer when all four hold:** the diff
touches only `ml-experiments/` and `docs/ml-experiments/` (plus the `[[tool.ty.overrides]]` lines
for `torch` in `pyproject.toml`, disclosed in the PR body); the experiment has had the reviews its
size calls for, with the findings triaged, and its front matter passes `experiment_tables.py
--check`; any audit a trigger in "Audit before merge" calls for has run, with its findings triaged
in the PR; and the checks pass (`ci` green, no closing keyword in the PR body or commit messages, no
`data/` or `.env` file, the branch contains `main` or everything that landed on `main` since the
branch was cut sits under `docs/` or `ml-experiments/` and touches no file the PR changes, a merge
commit and not a squash).

**Tidy up when the PR has merged.** Remove four kinds of leftover, each only if you created it and
none of it is under `data/`: scratch files and directories (in `~/`, `~/dev/`, `.claude/scratch/`,
and `.claude/worktrees/`); screenshot and render folders; downloaded files you no longer need; and
the worktrees and local branches you created. Remove a worktree with `git worktree remove` from the
main checkout, never with `-f` over uncommitted work, and delete its branch with `git branch -d`,
never `-D`, after checking that nothing is unpushed. First check that no process has the worktree as
its working directory, and keep any file that a committed file refers to. Do not delete remote
branches, because GitHub deletes the head branch when the PR merges. Do this before you report the
experiment as finished, so the maintainer never has to sweep up after the session.

**Run every CI step locally before each push,** including the `pre-commit` hooks on every changed
file (the SVG end-of-file hook needs `svgo --final-newline`), `ty check`, `pydoclint`, and
`experiment_tables.py --check`. A failure found by CI costs a rerun of about 6 minutes. The
recurring failures are line length in docstrings and markdown (MD013), `pydoclint` DOC201 (a missing
`Returns:` section), and an SVG without a final newline.

**Open the pull request as a draft, and mark it ready only when you are ready to merge.** CI does
not run on a draft pull request, so pushes to a draft cost no CI minutes. Open the pull request with
`gh pr create --draft`. When the local checks pass and the reviews are triaged, run `gh pr ready N`,
which starts CI once. A session working under a manager leaves the pull request as a draft and
reports its head sha. The manager marks the pull request ready and merges it. If the auto-mode
classifier denies `gh pr ready`, treat the denial as a permission denial: report it to the
maintainer and do not work around it. Without a manager, wait for the `ci` check to pass
before you merge. Every later push to a ready pull request runs CI again, so batch the fixes into
one commit. If `ci` shows "skipping" after the ready-for-review click, the draft-time run has
cancelled the ready-time run through the concurrency group, and a skipped check does not block the
merge. Push one more commit, and merge only after a real green run on
the final head.

**Before any merge, a fresh Sonnet agent reviews the prose of `result.md` and its
`take_home_message`.** The agent receives the files and no account of the reasoning behind them,
loads the `prose-review` skill, and reads the opening paragraph first. It reports every term,
abbreviation, and number in the opening that a reader who has not seen the experiment could not
parse, and then checks the rest of the page against the prose rules in `CLAUDE.md`. The experiment's
session triages the findings, applies the valid ones, and records each rejected one with its reason.
A change to `src/studies/` merges only after the agentic review that `CLAUDE.md` describes.
