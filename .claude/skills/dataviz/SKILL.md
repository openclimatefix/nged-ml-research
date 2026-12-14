---
name: dataviz
description: >-
  This project's own charting rules, on top of the bundled `dataviz` skill's general method, for any
  chart drawn in this repository — a study page, a dashboard, a notebook, or anywhere else: the
  OCF-brand palette (`plotting.ocf_theme`), colour before shape, sizing a chart to a docs page's text
  column, hour-of-day axes, exporting and optimising SVG, and the extra care an NGED metered
  generator's time series needs so it cannot be re-identified. Load before drawing any chart in
  this repository, whether or not the chart is for a study. Load the bundled `dataviz` skill too:
  this skill supplements it and does not repeat its form heuristic, its six accessibility checks,
  its palette-validation script, or its interaction rules.
---

# Charting in this repository

Every chart drawn in this repository follows the rules below, on top of the bundled `dataviz`
skill's general method. Load the bundled skill too, for choosing a chart's form, the six
accessibility checks, `validate_palette.py`/`.js`, and its interaction rules. This skill gives this
project's own answers to the questions the bundled skill leaves brand-neutral. The `study` skill adds
a further layer of rules that apply only to a study page's charts, on top of both.

## Colours

**Take colours from `plotting.ocf_theme`, which encodes OCF's brand guidelines.** On a published
chart use only the guidelines' main data colours: Brand Orange `#FF4901`, Data Blue `#306BFF`, Data
Sky `#10C5F7`, Data Purple `#B701FF`, and Data Green `#17E58F`, with their light shades for a second
condition of the same series. The guidelines mark the additional data colours, such as the dark teal
`#009C75` and the amber `#FC9700`, for internal use only. `PALETTE`'s default order includes both of
those, so set every colour explicitly rather than relying on the default order.

**The maintainer can approve an additional data colour on a published chart when a chart's series
count genuinely needs one.** The ENS-horizons page's leaderboard colours nine series — three ENS
ways, four no-weather baselines, and two reference rows — each its own colour rather than sharing a
colour within a group, so it uses Data Amber and Data Magenta alongside the five main colours. The
two reference rows first shared Data Burnt Orange, which the maintainer later asked to swap for Data
Magenta because it clashed with Data Amber. Ask before reaching for an internal-use colour — a
maintainer request to use one, as here, is itself that ask — but don't treat this precedent as
blanket permission to reach for one unasked.

**Distinguish series by colour first; add a point shape or line style only as a backup, never as the
only thing distinguishing two series.** A chart that relies on shape or style alone loses its meaning
in grayscale or under colour blindness; a chart that adds shape on top of colour survives both.

**Validate every colour set with the bundled `dataviz` skill's `validate_palette.py`/`.js`.** One
colour per product can still fail the check: Data Purple and Data Blue sit 2.0 ΔE apart under
deuteranopia. Where a chart holds too many products for the check to pass one colour per product,
colour a group of products instead and put every product's name on the axis.

## Sizing and rendering

**Size a chart to the page's text column, so the chart shows at about 1:1 scale in the built site.**
Stack panels vertically rather than side by side, let the plot area fill the column's width, put
every key above the plot, and keep subtitles short in total words. `studies.charts` draws every figure
`CONTENT_WIDTH_PX` (`src/studies/charts.py`) wide for this reason, the width of
`docs/`'s text column; match that width for a chart outside `docs/studies/` too, and check that the
text is legible in the built site, not only in the SVG.

**Wrap the title and subtitle lines to the plot area's width.** Vertical space is the scarce
resource on a docs page, so every row of the figure should go to the plot rather than to text. A
figure whose subtitle lines run past the plot area's right edge, or whose plot area covers only the
left half of the width, leaves the right half blank. That layout also forces the text onto many
short lines above the plot. Wrap each title and subtitle line to the plot area's width, so that
the text takes as few lines as possible. In Altair, pass the text as a list of lines split at the
character count that fits the plot area, rather than one line per sentence. Fewer, longer lines
give each panel more height for its marks. Check the render for two faults: blank space to the
right of any plot area, and text that is wider or narrower than the plot area beneath.

**Write SVG, then optimise it, and check the render before committing.** `CLAUDE.md`'s "Chart
images" section has the full rule: run the export through `npx svgo@4 --multipass --precision=1
--final-newline`, and look at every chart rendered to PNG before committing it.

## Stacked panels

**When panels repeat one kind of chart for different subjects, give the same mark the same colour
in every panel, and name the subject in the panel's title.** If each panel is one forecast, one
arm, or one farm, a colour for each subject names the subject twice: once by the panel's position
and title, and once by colour. A colour for each subject also sends the reader to the legend to
decode a colour in a panel whose title already names the subject. Draw the median in one colour and
its band in a lighter shade of that colour in every panel, and keep the observations in a second
colour that is also constant. Where one panel holds several subjects together, such as the median
forecasts of the arms being compared, colour by subject as "Distinguish series by colour first"
says. Then keep each subject's colour the same in every panel. Every mark still gets its legend
entry ("Median forecast", "80% band", "Observed"), drawn once in a single key above the top panel
and not repeated in each panel, as "Legends" below describes.

**Set each panel's title in bold, and leave clear white space between a panel's x-axis and the
title of the panel below.** A title that sits close to the axis above reads as that axis's label.
Make the gap above a title about twice the gap between the title and its own plot, so that the
title visibly belongs to the panel below it. In Altair, give each panel
`title=alt.TitleParams(text, fontWeight="bold", anchor="start", fontSize=..., offset=4)`, which
overrides `plotting.ocf_theme`'s normal weight for panel titles only. Set `fontSize` at or below the
figure title's size, so that the figure title still reads as the title of the whole figure.
`offset` is the gap in pixels between a panel's title and its own plot. The `spacing` of
`alt.vconcat` is the gap from the bottom of one panel's x-axis title to the top of the next panel's
title. Raise `spacing` until it is about twice `offset` plus the axis title's descent, and check the
render. This advice covers `alt.vconcat`. A chart built with `.facet(row=...)` takes its panel
titles from `alt.Header(labelFontWeight="bold", labelAnchor="start", labelOrient="top")`, and its
gap from the facet's `spacing`.

## Axes

**Label an hour-of-day axis at human divisions: 0, 6, 12, 18, and 24, or 6, 12, and 18.** A reader
finds 6, 12, and 18 o'clock at once, and cannot find 5, 10, and 15. In Altair, set
`axis=alt.Axis(values=[6, 12, 18])` on the `x` encoding, because Vega-Lite's automatic ticks pick
steps of 2, 5, or 10 and `tickCount` is only a hint. The same holds for any other cyclic unit with a
familiar rhythm, such as months labelled at the quarter starts.

**Clip an hour-of-day axis to the hours that hold data.** A chart of solar output or irradiance has
no data at night, and the empty hours squeeze the plotted series into the middle of the panel. Round
the range of the plotted data out to human divisions, such as 6 to 18 for a few chosen days, or 4 to
20 for a chart that must hold midsummer, labelled at 4, 8, 12, 16, and 20. Do not leave the axis at
0 to 24. Give the domain explicitly with `scale=alt.Scale(domain=[6, 18])`, set `clip=True` on the
mark so nothing is drawn outside it, and say in the subtitle that daylight hours only are drawn.

**Draw no more than 4 lines in one panel, unless the lines are clearly separated.** A panel with
5 or more overlapping lines cannot be read, and a reader cannot follow which line is which. Where a
chart needs more series, split them across panels that share an axis, or drop the series that the
conclusion does not need. Group the lines of each panel by meaning: put the forecasts that answer
one question together, for example the median forecasts of the arms being compared, and the
observations with the one forecast they are judged against. For a time series, show about 7 days
per panel, so that each day's shape is visible.

## Comparing several systems across slices of the data

**Compare up to about five systems over many slices with staggered dots on striped rows.** A slice
is a subset of the scored rows, such as a lead-time band or a weather condition. A table of scores by
slice needs one row per slice and one column per metric. Draw each system as a dot in its own
colour. Where two systems score alike, the dots in one row hide each other. Give each system its own
height within the row, which the chart calls a lane, and space the lanes about 4 pixels apart so
that dots overlap a little but never completely. Rows then need about 40 pixels each. Shade every
second row light grey (`#EDEDED`) so that the eye can tell which dots belong to one row. Put the
number of scored half-hours in a last column, and run the same stripes behind that column.

**Copy the function `dot_chart` for a first version.** It lives in
`ml-experiments/00700-timing-run-gam-and-xgboost-14-day-monthly-refit/e00700_plots.py`. The function
draws the chart for five forecasting systems, and `lanes=True` gives the 40-pixel rows and the lanes.

**Place rows and lanes on a numeric axis, not on a nominal one.** In Altair, a nominal `y` with a
`yOffset` encoding gives lanes, but a stripe layer on the same nominal axis comes out the wrong
height and hides the row labels. Give every row an integer `i`. Plot each dot at `i + lane offset` on
a quantitative `y` scale with the domain `[n - 0.5, -0.5]`, where `n` is the number of rows and the
reversed order puts row 0 at the top. Draw each stripe as a `mark_rect` from `i - 0.5` to `i + 0.5`.

**Write the row names with `labelExpr`, and give the stripe layer the same axis as the dots.** A
layer with `axis=None` removes the row labels of the whole panel.

## Self-contained charts

**Put the basics in the chart's own text, because many readers see the chart and nothing else.** A
reader landing on a chart must be able to answer every one of these questions from its title,
subtitle, axis titles, and legend alone:

- what is plotted, and in what unit;
- which direction is better, in words: "Mean absolute error (% of capacity; smaller is better)", or
  "Mean absolute error minus ERA5's (points of capacity; more negative is better)";
- what zero means, on a labelled reference rule ("same as ERA5");
- what a dot, a line, and a shade mean, each as its own legend entry (see "Legends" below), with the
  zero line also labelled on the plot;
- the scope: which generators, which region, and which period.

## Legends

**Explain every informative mark in the legend, with a glyph that looks like the mark.** A reader
must never have to guess what a grey circle, a dashed line, or a shaded band stands for. Gridlines,
alternating row stripes, and axes need no entry. Everything else the reader is meant to
read does, and the glyph in the legend is a short sample of that mark:

- a dashed or dotted line gets a short line with the same colour, dash pattern, and width;
- a dot or another point shape gets that shape at the same colour and size;
- a shaded band, a highlighted period, or a shaded background gets a swatch of the same shade;
- a reference rule gets a short line of the same style, labelled with what it marks;
- an interval bar or whisker gets a short bar with caps;
- a size or opacity encoding gets a short ladder of its steps, and a continuous colour scale gets
  a gradient bar.

**A sentence in the subtitle or a label on the mark does not replace the legend entry.** Add a
subtitle sentence as well when the legend entry needs a longer explanation. A label placed on a
reference rule is still needed to say what zero or the bar means, and the legend entry then names
the rule's style.

**In Altair, encode every channel that sets the mark apart, because the legend draws only encoded
channels.** A dash set as a mark property (`mark_rule(strokeDash=[5, 4])`) is left out of the legend
glyph, so the glyph comes out as a solid line. Give each mark a constant field, with the same title
and an explicit scale `domain` and `range`, on every channel that distinguishes it: colour and dash
for a dashed line, colour and shape for a point. Vega-Lite then merges the channels into one entry.
Set the legend's `symbolDash`, `symbolStrokeWidth`, `symbolSize`, `symbolType`, and `symbolOpacity`
to match the mark where the default glyph differs: the default point glyph is a circle of fixed
size, so a band needs `symbolType="square"` with the band's opacity. These settings apply to a whole
legend, so a figure that mixes a band, a dashed line, and points needs one legend for each kind of
mark, placed together above the plot.

**Where even one legend for each kind of mark cannot draw every mark, build the key as a short
chart of its own above the panels.** The legend symbol settings apply to a whole legend, so a
figure that mixes a dashed line, a circle, a diamond, a vertical tick, and a shaded swatch cannot
show all five in one row of Vega-Lite legends at the width of the plot. Lay the glyphs and their
labels out in rows, and draw each glyph from the same module-level colour, dash, opacity, stroke
width, and size constants as the mark it explains, so that a change to a mark changes its key.
`key_row` in `ml-experiments/00775-solar-effective-capacity-part-1/e00775_charts.py` is a working
version: it takes a list of rows, each a list of `Glyph` entries (`dot`, `diamond`, `line`,
`vline`, `dotline`, `swatch`, or `text`), and returns a layered chart that `alt.vconcat` stacks
above the panels. `key_row` estimates each label's width from `KEY_CHAR_PX`, a character width
measured from a render at `KEY_FONT_PX`, so re-measure `KEY_CHAR_PX` after changing the font or its
size.

**Render the chart and check each legend glyph against its mark before the chart is finished.** A
chart that leaves a mark unexplained is not finished.

**Say in the legend which line is the training loss and which is the validation loss, in every
plot of a learning curve.** A reader cannot tell a training curve from a validation curve by looking
at it. Draw the training loss as a solid line and the validation loss as a dashed line, give each
its own legend entry ("Training loss" and "Validation loss"), and say in the legend entry or the
subtitle what the validation set is, for example "the held-out weeks". Say too which loss each curve
is: a weighted or unweighted negative log-likelihood, a mean absolute error, or another. Where one
colour stands for each arm, the line style alone separates training from validation. Where the plot
marks the epoch that was stored, give that mark its own legend entry as well.

## Anonymising an NGED metered generator's time series

**The rules in this section cover NGED's private generators only.** A chart of public data, such as
the settled output of the Balancing Mechanism Units in Elexon's published data, may name each unit
and show megawatts on calendar dates.

**Put no calendar dates on the axis of an NGED metered generator's time series.** Even a handful of
generators can be matched against publicly available generation data once an hourly series sits on
known dates, which identifies the generator behind its anonymised label. Count the days of the week
on the axis (days 1 to 7), and give each plotted period's month and year in the surrounding text,
never the day. Turn off per-point accessibility text (`aria=False` on the mark), because Vega
otherwise writes each point's date and value into the SVG's ARIA labels. `CLAUDE.md` has the full
anonymisation rule this follows from, and the `study` skill's "Anonymisation" section has the rest of
the labelling workflow for a study.
