# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Faldyreza/makefun-undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Faldyreza/makefun-undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python forecaster for the [make.fun "Undervisited Radar" bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): given one snapshot of Roblox games, it ranks the under-25,000-visit games most likely to pass 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, stdlib only, no network, deterministic) reads a snapshot from `/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 game ids — to `/output/<id>.out`.

The ranking is a small logistic model fitted on the bouty's 12 public practice snapshots:

- **Spike cleaning first.** A day that jumps to more than 3× the previous day and is not sustained the next day is a one-day spike that fades — it is replaced by the previous day's value so it cannot inflate the growth slope.
- **Sustained growth, not last-day level.** A log-linear growth slope over the active days since release, shrunk toward zero when only a few days of history exist (a 2-day slope is mostly noise), plus the recent daily level, the headroom to 100k, the favorites share, session length, game age, a big-jump flag and consistency features.
- **Adaptive thresholds by week type.** The platform drift (median recent-week / prior-week ratio over all games) tells quiet weeks from normal and viral ones: up to 10 picks in viral weeks, 6 in normal weeks, 3 in quiet weeks. When drift falls below 0.905 the week is slower and weaker than any quiet practice week, so the answer is the empty list — the only way to pass a no-breakout week.

## Run it

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
```

For local testing, point it elsewhere without touching the defaults:

```sh
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

## Dev results (kit checker, 13 public examples)

| example | score | bar | |
| --- | --- | --- | --- |
| ex1 (brief) | 1.0000 | 1.0 | pass |
| p01 (quiet) | 0.2346 | 0.4 | fail |
| p02 (quiet) | 0.7039 | 0.4 | pass |
| p03 (quiet) | 0.7654 | 0.4 | pass |
| p04 (normal) | 0.4539 | 0.4 | pass |
| p05 (normal) | 0.4539 | 0.4 | pass |
| p06 (normal) | 0.6286 | 0.4 | pass |
| p07 (viral) | 0.5716 | 0.4 | pass |
| p08 (viral) | 0.9364 | 0.4 | pass |
| p09 (viral) | 0.7606 | 0.4 | pass |
| p10 (no breakout) | 1.0000 | 0.4 | pass |
| p11 (no breakout) | 1.0000 | 0.4 | pass |
| p12 (no breakout) | 1.0000 | 0.4 | pass |

12 of 13 dev examples pass. Deterministic (two runs byte-identical) and fast: 0.05–0.12 s per snapshot against the 2 s cap. p01 is the known weak spot: a quiet week with only 2 breakouts, one of them a 3-day-old launch whose daily visits were already declining at the snapshot — no usable signal in the data for it.

## License

MIT
