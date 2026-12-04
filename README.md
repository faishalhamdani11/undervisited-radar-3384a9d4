# Undervisited Radar — Rank the Next Roblox Breakout

![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/faishalhamdani11/undervisited-radar-3384a9d4/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/faishalhamdani11/undervisited-radar-3384a9d4/reward.svg)

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

An offline Node.js program (`main.ts`, stdlib only) that reads one snapshot of
Roblox game records from `/input/<id>.in` and writes a ranked shortlist of at
most 10 eligible game ids (visits < 25,000) to `/output/<id>.out`: the games
most likely to pass 100,000 visits within the 30 days after the snapshot.

## How it works

- **Model:** logistic regression fitted offline on the 12 public practice
  snapshots shipped in the starter kit (2,326 eligible games with known
  outcomes). Features per game: the 14-day daily-visits curve (recent level,
  log-linear growth slope over 5/7/14 days, fit quality, spike vs sustained
  growth), exponential 30-day projections (flat, damped, and staying-power
  damped), favorites share and average session length (staying power),
  age, and within-snapshot percentiles of the strongest signals.
- **Week kind:** the median recent growth of established games
  (>= 25,000 visits) estimates the platform drift. Viral weeks get 10 picks,
  normal weeks 5, quiet weeks 3, and a week where the platform drifts down
  strongly gets an empty list.
- **Validation:** leave-one-snapshot-out average score 0.644 on the practice
  set under the competition's scoring formula; passes 11 of 13 public
  examples with the kit checker (the two misses are quiet weeks with only
  two breakouts, scoring 0.23/0.30 against a 0.4 bar). Deterministic:
  two runs write identical bytes. Runs all 13 examples in ~0.4 s total.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

Reads every `*.in` file in the input directory and writes the matching
`*.out` file (`{"ranked":[...]}`) for each.
