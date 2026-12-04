# Undervisited Radar: Roblox Breakout Forecaster

Reads one snapshot of Roblox games and writes a ranked list of at most 10
game ids most likely to pass 100,000 total visits within the 30 days after
the snapshot. Only games under 25,000 visits at the snapshot are eligible.

## How it works

Two linear regressions, fitted on the 12 public practice snapshots with
their published 30 day outcomes, predict log future 30 day visits. One
regression covers older games with at least 5 nonzero days of history and
the other covers young launches with at most 4 nonzero days, because a
growth slope measured over two or three days is not the same signal as one
measured over fourteen.

Features, all derived from the snapshot alone: the median daily level over
the last 7 days and over the last 3 days, log linear growth slopes over the
full window and the last 7 days, favorite share with a shrinkage prior,
average session length, age, the share of visits still needed to reach
100,000, spike size, and the last day relative to the recent level. Daily
counts are winsorized at 2.5 times the nonzero median so a single spike day
cannot inflate the level or the slope.

Each game is ranked by a z score: predicted log future visits minus the log
visits still needed, divided by the regression residual spread. Games with
a recent level under 20 visits a day rank last.

The week type is read from the established games (25,000 visits or more):
their median log slope is near +0.026 in a viral week, near 0 in a normal
week, near -0.01 in a quiet week and near -0.023 in a week where nothing
broke out. A week at -0.016 or below answers with an empty list. Otherwise
the list length follows the week: 10 in a viral week, 5 in a normal week,
3 in a quiet week, since a short list of the surest picks scores better
than a long list when only a few games break out.

## Running it

Node.js 22 or later, standard library only, no dependencies, no network.
It reads the snapshot from `/input/<id>.in`, or from the directory in
`MAKEFUN_INPUT_DIR` when set, and writes `{"ranked": [...]}` to
`<id>.out` in `MAKEFUN_OUTPUT_DIR` when set, else `/output`. The program is
fully deterministic: the same input always produces byte identical output.

## How it was built

The model was fitted on the kit's 12 public practice snapshots using
their published outcomes as ground truth, with a separate fitting script
that was deleted before submission. Only the fitted numbers are baked into
`main.ts` as constants. The program was checked against all 13 public
examples with the kit checker, run twice per example to confirm
deterministic output, and timed well inside the 2 second cap.
