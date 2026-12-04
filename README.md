# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox games and ranks the eligible
games (under 25,000 total visits) most likely to pass 100,000 visits within
the 30 days after the snapshot.

## Run

```
node main.ts
```

The program reads the single `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`, fallback `./input`) and writes `<id>.out` into
`MAKEFUN_OUTPUT_DIR` (default `./out`). It needs no network, no dependencies
beyond the Node standard library, and no build step. It is deterministic:
two runs over the same input write identical bytes.

## Model

A logistic regression over 43 per-game features, fitted on the 12 public
practice snapshots. The features are built from the 14 daily visit counts
(robust level and growth from a trailing 3-day rolling median, log-linear
slopes over the last 7 and all 14 days, growth consistency across the two
halves of the window, spike versus sustained growth, peak recency, favorites
share, session length, age, and how far the game's current level is from the
visits it still needs), plus week-level signals from the established games
(platform drift and the share of established games that are growing).

List construction:

- A week-type gate outputs an empty list when the established games are
  shrinking on at least two of three signals (share growing, median slope,
  platform slope). On the practice data this fires on all three no-breakout
  weeks and on no breakout week.
- On a viral week (many credible growers and most established games rising,
  or a very large platform drift) the list is filled to 10 picks, because
  more than 10 games break out and the score denominator is capped at 10.
- Otherwise the list length is chosen to maximise the expected checker
  score, modelling the number of breakouts with a Poisson-binomial over the
  per-game probabilities.

## Practice results

Scored with the kit checker (`node examples/reference/checker/pack/main.ts`),
bar 0.4 on the practice snapshots, bar 1 on the brief example. 11 of 13
pass. Runtime is about 0.2 to 0.5 seconds per case, far under the 2 second
cap, and every case run twice writes byte-identical output.

| case | kind | score | result |
| ---- | ---- | ----- | ------ |
| ex1  | brief example | 1.0000 | pass |
| p01  | quiet | 0.1952 | fail |
| p02  | quiet | 0.2463 | fail |
| p03  | quiet | 0.7654 | pass |
| p04  | normal | 0.5087 | pass |
| p05  | normal | 0.7537 | pass |
| p06  | normal | 0.5546 | pass |
| p07  | viral | 0.7314 | pass |
| p08  | viral | 0.9364 | pass |
| p09  | viral | 0.6937 | pass |
| p10  | no-breakout | 1.0000 | pass |
| p11  | no-breakout | 1.0000 | pass |
| p12  | no-breakout | 1.0000 | pass |

Leave-one-snapshot-out validation (fit on 11 snapshots, test on the held
out one) passes 10 of 12, so the in-sample numbers above are not the whole
story: the two quiet-week misses are the weak spot, where only 2 to 3 games
break out and a single ranking slip costs the test.

## Files

- `main.ts`: the whole program, including the fitted weights.
- `package.json`: marks the entry as an ES module so Node runs it directly.
- `LICENSE`: MIT.
