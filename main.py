#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot per file from the input directory (default /input) and
writes a ranked shortlist per file to the output directory (default /output).
Each input file is one JSON object {"snapshot_date": ..., "games": [...]};
each output file is {"ranked": [game ids]} with at most 10 ids, all of
eligible games (visits < 25,000), or an empty list when no game looks
strong enough to break out.

How it works
-------------
A game breaks out when its visits reach 100,000 within 30 days of the
snapshot. The signal is sustained, multi-day growth, not a single-day
spike: the daily series is first cleaned of one-day spikes (a day more
than 3x the previous day that the next day does not sustain is replaced
by the previous day's value), then a log-linear growth slope is estimated
over the active days since release, shrunk toward zero when only a few
days of history exist (a 2-day slope is mostly noise). The slope, the
recent daily level, the headroom to 100k, the favorites share, the
session length, the game age, a big-jump flag and a few consistency
features feed a small logistic model whose weights were fitted on the
12 public practice snapshots shipped with the bounty kit. The model
scores each eligible game's probability of breaking out.

The week type is inferred from the platform drift -- the median
recent-week / prior-week daily-visits ratio over all games in the
snapshot. In viral weeks the whole platform drifts up and 11-18 games
break out, so up to 10 picks are taken; in normal weeks up to 6; in
quiet weeks only the 3 most convincing; in a week whose drift is below
0.905 the platform is slower and weaker than any quiet practice week,
so the answer is the empty list (the only way to pass a no-breakout
week).

Deterministic, stdlib only, no network, no randomness. Runs in well
under a second per snapshot.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------------------
# Fitted model (logistic regression on the 12 public practice snapshots).
# Features are standardised with the means / sds below, then combined with
# the weights; the intercept is the log-odds of the practice base rate.
# ---------------------------------------------------------------------------
INTERCEPT = -5.226402418718327
WEIGHTS = {
    "r": 1.0125139006364323,
    "r7": -0.22269228802682925,
    "log_level": 0.7087828210028735,
    "log_req": -0.7060472332270324,
    "fav": 0.39433207713867297,
    "sess": 0.25804776074384833,
    "log_age": 0.0915694768468055,
    "jump3": -1.144599078609591,
    "sustained": -0.3668793182670116,
    "cons": 0.1058799335278397,
    "young": -0.07509457193818209,
}
MEANS = {
    "r": 0.011006397994605104,
    "r7": 0.009832811397503787,
    "log_level": 4.606807768411647,
    "log_req": 3.438977007002177,
    "fav": 0.052467210006016916,
    "sess": 13.879956989247326,
    "log_age": 3.6516849955654798,
    "jump3": 0.10365591397849462,
    "sustained": 5.661505376344086,
    "cons": 0.46686514441353133,
    "young": 0.09548387096774194,
}
SDS = {
    "r": 0.050997587130659335,
    "r7": 0.055152685963716315,
    "log_level": 1.5307552069204458,
    "log_req": 1.5612642601563937,
    "fav": 0.029846974926636672,
    "sess": 7.675151527226806,
    "log_age": 1.480906495544965,
    "jump3": 0.3048136569705744,
    "sustained": 1.8933505297397184,
    "cons": 0.18132223579582005,
    "young": 0.29388212152623383,
}

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
FORECAST_DAYS = 30

# Week-type bands by platform drift (median recent7 / prior7 over all games).
DRIFT_NO_BREAKOUT = 0.905  # below this: answer []
DRIFT_VIRAL = 1.12          # at/above: viral band
DRIFT_NORMAL = 0.98         # at/above: normal band, below: quiet band
# (probability threshold, max picks) per band.
BAND_VIRAL = (0.05, 10)
BAND_NORMAL = (0.10, 6)
BAND_QUIET = (0.15, 3)


def clean_series(daily, age):
    """Active daily visits with one-day spikes removed.

    Only the days since release carry signal (earlier days are 0). A day
    that jumps to more than 3x the previous day and is not sustained the
    next day is a spike that fades within days, so it is replaced by the
    previous day's value instead of inflating the growth slope.
    """
    n = len(daily)
    act = daily[-min(age, n):] if age < n else list(daily)
    out = list(act)
    for i in range(1, len(out)):
        prev = out[i - 1] if out[i - 1] > 0 else None
        if prev and out[i] > 3.0 * prev:
            nxt = act[i + 1] if i + 1 < len(act) else None
            if nxt is None or nxt < 0.6 * out[i]:
                out[i] = prev
    return act, out


def log_slope(series):
    """Slope of log(daily visits) against day index; (slope, n_points)."""
    pts = [(i, math.log(x)) for i, x in enumerate(series) if x > 0]
    if len(pts) < 2:
        return 0.0, len(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, len(pts)
    return sum((x - mx) * (y - my) for x, y in pts) / den, len(pts)


def shrink_slope(slope, n_points):
    """Shrink a slope toward zero when few points support it, then clamp."""
    shrunk = slope * n_points / (n_points + 5.0)
    return max(min(shrunk, 0.25), -0.05)


def game_features(game):
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release", len(daily))
    visits = game.get("visits", 0)
    act, clean = clean_series(daily, age)
    active_n = sum(1 for x in act if x > 0)

    level = sum(clean[-3:]) / 3.0
    r, n_pts = log_slope(clean)
    r = shrink_slope(r, n_pts)
    r7, n7 = log_slope(clean[-7:])
    r7 = shrink_slope(r7, n7)

    jump = 0.0
    for i in range(1, len(act)):
        if act[i - 1] > 0:
            jump = max(jump, act[i] / act[i - 1])

    req = (BREAKOUT_VISITS - visits) / max(FORECAST_DAYS * level, 1.0)

    last7 = clean[-7:]
    max7 = max(last7) if last7 else 0
    sustained = sum(1 for x in last7 if x >= 0.5 * max7) if max7 else 0

    pairs = [(act[i], act[i + 1]) for i in range(len(act) - 1)
             if act[i] > 0 and act[i + 1] > 0]
    cons = (sum(1 for a, b in pairs if b > a) / len(pairs)) if pairs else 0.5

    return {
        "r": r,
        "r7": r7,
        "log_level": math.log(max(level, 1.0)),
        "log_req": math.log(max(req, 0.05)),
        "fav": min(game.get("favorites", 0) / max(visits, 1), 0.25),
        "sess": min(game.get("avg_session_min", 0.0), 40.0),
        "log_age": math.log(age + 1),
        "jump3": 1.0 if jump > 3.0 else 0.0,
        "sustained": float(sustained),
        "cons": cons,
        "young": 1.0 if active_n <= 3 else 0.0,
    }


def breakout_probability(game):
    feats = game_features(game)
    z = INTERCEPT
    for name, w in WEIGHTS.items():
        z += w * (feats[name] - MEANS[name]) / SDS[name]
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Median recent-7-days / prior-7-days ratio over all games."""
    ratios = []
    for g in games:
        d = g.get("daily_visits") or []
        recent = sum(d[-7:])
        prior = sum(d[:-7]) if len(d) > 7 else 0
        if prior > 0:
            ratios.append(recent / prior)
    return statistics.median(ratios) if ratios else 1.0


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < DRIFT_NO_BREAKOUT:
        return []
    if drift >= DRIFT_VIRAL:
        threshold, max_picks = BAND_VIRAL
    elif drift >= DRIFT_NORMAL:
        threshold, max_picks = BAND_NORMAL
    else:
        threshold, max_picks = BAND_QUIET
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        scored.append((breakout_probability(g), str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= threshold][:max_picks]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(in_dir):
        sys.stderr.write("input directory not found: %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
