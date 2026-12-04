# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 USDC, escrow funded). `main.py` reads one Roblox game snapshot from
`/input/<id>.in` and writes a ranked shortlist (max 10 ids) of games under
25,000 visits most likely to pass 100,000 visits within 30 days to
`/output/<id>.out`.

## Approach

A small logistic regression fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts). Per-game features:

- **Spike-cleaned log-linear growth slope** over the days since release,
  shrunk by active-day count and capped at ±0.14/day. A day that jumps
  >3× over the previous day and then fades is replaced by the previous
  day's value; a jump from zero is a launch, not a spike. Capping matters:
  uncapped launch slopes (0→huge in a few days) otherwise drown the
  signal, and no breakout in practice ever had a single-day jump >3×.
- **Recent level** (log mean of the last 3 cleaned daily counts) and
  **log runway** to 100k visits at the current rate.
- **Favorites share, session length, game age**, a jump>3 flag,
  sustained share (fraction of the game's active days in the last 7 at
  ≥ half the week's max), and a young-launch flag. Sustained share is
  measured over active days only, so pre-launch zeros do not count as
  unsustained days; the old count-over-raw-last-7 version let a 4-day
  launch with a fading burst outrank smooth multi-week growers. The
  day-to-day consistency feature was dropped in the same fix — it added
  no signal once sustained share was measured correctly
  (leave-one-snapshot-out CV rose from 8.30 to 8.57).

The **platform drift** (median recent-7/prior-7 growth across the whole
snapshot) sets the week-type band, since breakout counts and the right
list length depend on it: drift < 0.905 → output `[]` (no-breakout week);
≥ 1.12 → viral, up to 10 picks at p ≥ 0.05; ≥ 0.98 → normal, up to 6 at
p ≥ 0.10; otherwise quiet, up to 3 at p ≥ 0.15. Short lists beat long
noisy ones: a wrong pick pushes true breakouts down and inflates the
score denominator when the list outruns the breakout count.

Leave-one-snapshot-out cross-validation on the practice set: 8.57/12.

## Dev scores (official kit checker)

| Example | Score | Bar | Result |
| --- | --- | --- | --- |
| ex1 (brief) | 1.0000 | 1.0 | pass |
| p01 (quiet) | 0.2346 | 0.4 | fail |
| p02 (quiet) | 0.7654 | 0.4 | pass |
| p03 (quiet) | 0.7654 | 0.4 | pass |
| p04 (normal) | 0.4197 | 0.4 | pass |
| p05 (normal) | 0.4539 | 0.4 | pass |
| p06 (normal) | 0.6526 | 0.4 | pass |
| p07 (viral) | 0.7105 | 0.4 | pass |
| p08 (viral) | 0.9337 | 0.4 | pass |
| p09 (viral) | 0.7453 | 0.4 | pass |
| p10 (no breakout) | 1.0000 | 0.4 | pass |
| p11 (no breakout) | 1.0000 | 0.4 | pass |
| p12 (no breakout) | 1.0000 | 0.4 | pass |

**Total: 9.68 / 13 — 12 of 13 pass.**

p01 is the known structural miss: a quiet week with only 2 breakouts, one
a 3-day-old launch already declining at snapshot time (no usable signal).
All three no-breakout weeks return `[]` exactly as required.

## Verification

- Determinism: 2 runs byte-identical on all 13 examples.
- Timing: 0.04–0.05 s per snapshot (cap 2 s, including interpreter start);
  a synthetic 340-game snapshot takes 0.004 s.
- Edge cases: a game at exactly 25,000 visits is never picked (24,999 is);
  all-zero daily history and 1-day-old launches are handled; output is
  always ≤ 10 unique eligible ids; the brief example (7 daily counts, no
  creator) returns `["g114"]`.
- `/output` is never deleted by the program; it only writes files into it.

Python 3.13, stdlib only, no network, no randomness.
