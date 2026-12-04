# Undervisited Radar — Rank the Next Roblox Breakout

`main.py` reads one snapshot of Roblox game records from
`/input/<id>.in` and writes a ranked shortlist of the games under
25,000 total visits most likely to pass 100,000 visits within the
next 30 days to `/output/<id>.out` as `{"ranked": [...]}`.

## Method

A logistic regression scores every eligible game. It was fitted on
the 12 public practice snapshots (2,325 eligible games, 68
breakouts) with an L2 ridge of 0.1; the fitted weights are hard-coded
in `main.py` (standard library only, no network, deterministic).

Features, all computed from the snapshot itself:

- **Trend shape of the 14 daily counts** (log scale): the slope over
  the last 4 days, the last 7 days, and the whole window; the R² of
  the log-linear fit; the residual noise around the trend; and the
  last day's residual against the trend. Together these separate
  *smooth sustained growth* from *one-day spikes that fade* — the
  single most important distinction in the practice data. A spiker
  has a high whole-window slope but a negative recent slope and high
  noise; a genuine grower has a positive recent slope, a tight fit,
  and its last day sitting on or above trend.
- **Current level**: the mean of the last 3 days, with a last day
  more than 2.5× the recent median replaced by the trend level, so a
  spike day cannot inflate the level.
- **Staying power**: the share of visits that became favorites, and
  the average session length.
- **Age**: a bump centred on 30 days since release (games 20–39 days
  old break out most among established growers), and an indicator
  for very new launches (≤3 non-zero days).
- **Distance to the goal**: log of (100,000 − visits), and log of
  total visits.
- **Growth multiple**: last-3-days mean over first-3-days mean of
  the non-zero daily counts.

## Decision rules

- Rank by predicted breakout probability; include only games with
  P ≥ 0.20, at most 10. A weak week therefore lists few games —
  extra picks only dilute the score.
- **Empty list for a dead week**: if the median recent slope over
  eligible games is below −0.005, the whole platform is drifting
  down and nothing is expected to break out, so the answer is `[]`.
  On the practice set this rule empties exactly the three no-breakout
  weeks (and one quiet week whose breakouts were marginal anyway).

## Validation (leave-one-snapshot-out, honest)

| snapshot | kind | score |
| --- | --- | --- |
| p01 | quiet | 0.00 (emptied by the drift rule) |
| p02 | quiet | 0.39 |
| p03 | quiet | 0.47 |
| p04 | normal | 0.51 |
| p05 | normal | 0.55 |
| p06 | normal | 0.66 |
| p07 | viral | 0.55 |
| p08 | viral | 0.80 |
| p09 | viral | 0.43 |
| p10–p12 | none | 1.00 (empty list, correct) |

At the practice bar of 0.4 that is 10 of 12 snapshots passed
(80/96 points): 7 of 9 breakout weeks plus all 3 no-breakout weeks.
The brief's example (`ex1`) is answered with exactly `["g114"]`,
score 1.0.

## Known weaknesses

- Games that are flat at the snapshot and only start rising in the
  following 30 days are unpredictable by construction; the model
  accepts missing them.
- Quiet weeks (2–4 breakouts) are the hardest: their breakouts are
  often marginal (final visits just over 100,000) or new launches
  with a couple of declining days.
- The dead-week rule rests on a thin margin (kept weeks sit at a
  median recent slope of −0.004, emptied ones at −0.007 or lower),
  so a hidden quiet week with an unusually weak platform drift can
  be emptied by mistake.
- The model was selected on 12 practice snapshots; the hidden weeks
  come from the same simulator, but a different draw of weeks will
  move the per-week scores around.

## Running

```sh
python3 main.py        # reads /input/*.in, writes /output/*.out
```

Runs in well under the 2-second per-case cap on a single CPU.
