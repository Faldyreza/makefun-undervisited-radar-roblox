#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
<input>/<id>.in and writes {"ranked": [...]} to <output>/<id>.out.

Model: a small logistic regression fitted on the 12 public practice
snapshots (2,325 eligible games, 68 breakouts). Features per game:

  * spike-cleaned log-linear growth slope over the days since release,
    shrunk by active-day count and capped at +/-0.14/day. Cleaning
    replaces a day that jumps >3x over the previous day and then
    fades (next day < 70% of the spike) with the previous day's value;
    a jump from a zero previous day is a launch, not a spike.
  * recent level: log1p of the mean of the last 3 cleaned daily counts.
  * log runway: log1p((100_000 - visits) / recent daily level).
  * favorites share, log session length, log game age.
  * jump>3 flag: any raw day more than 3x the previous (nonzero) day.
  * sustained share: fraction of the game's ACTIVE days in the last 7
    at >= half the week's max (pre-launch zeros do not count as
    unsustained days; a fraction, not a count, so it is not confounded
    with how many days the game has been alive).
  * young flag: released within the last 4 days.

The platform drift (median recent7/prior7 growth over all games in the
snapshot) picks the week-type band, because the number of breakouts
and the right list length depend on it:

  * drift < 0.905  -> no-breakout week: output [].
  * drift >= 1.12  -> viral week: up to 10 picks, p >= 0.05.
  * drift >= 0.98  -> normal week: up to 6 picks, p >= 0.10.
  * otherwise      -> quiet week: up to 3 picks, p >= 0.15.

A short list beats a long noisy one: a wrong pick pushes true
breakouts down and, when the list is longer than the breakout count,
inflates the score denominator.

Stdlib only, no network, no randomness, deterministic, O(n log n).
"""

import json
import math
import os
import sys

# Logistic weights fitted on the 12 practice snapshots (see README).
# Feature order: slope, level, log_runway, fav_share, log_session,
# log_age, jump_flag, sustained_share, young_flag.
WEIGHTS = (
    1.1900352243376007,
    0.8850045282160782,
    -0.9014598956424198,
    0.3415696099943866,
    0.5265236187952079,
    -0.07068416292249902,
    -2.03294333392727,
    -0.2979793102685184,
    0.062477160817033535,
)
BIAS = -6.043329228154809
MEANS = (
    0.009561862914927239,
    4.694252092348978,
    6.786307811321226,
    0.052467210006016916,
    2.4598924767869943,
    3.5727746340272803,
    0.10365591397849462,
    0.8624393241167446,
    0.12731182795698925,
)
STDS = (
    0.05717624055614836,
    1.5233163064242616,
    1.5957801842786723,
    0.029846974926636672,
    0.620091331437786,
    1.5817431155028097,
    0.3048136569705744,
    0.25295411061177114,
    0.33332195610135823,
)

SLOPE_CAP = 0.14
SHRINK_K = 4.0
ELIGIBLE_VISITS = 25000
BREAKOUT_TARGET = 100000


def clean_daily(daily):
    """Remove one-day spikes that fade: a day >3x the previous day
    whose next day falls below 70% of it is replaced by the previous
    day's value. A jump from zero is a launch, not a spike."""
    cleaned = list(daily)
    for i in range(1, len(daily)):
        prev = daily[i - 1]
        if prev > 0 and daily[i] > 3 * prev:
            persists = i == len(daily) - 1 or daily[i + 1] >= 0.7 * daily[i]
            if not persists:
                cleaned[i] = prev
    return cleaned


def game_features(game):
    """Return the 9 model features for one game, or None if the
    game carries no usable daily history."""
    daily = game.get("daily_visits") or []
    if not daily:
        return None
    n = len(daily)
    age = max(int(game.get("days_since_release") or 1), 1)
    active = min(n, age)
    cleaned = clean_daily(daily)

    # Log-linear slope over the days since release, shrunk by the
    # number of active days and capped (launch spikes otherwise
    # dominate the slope scale).
    idx = range(n - active, n)
    ys = [math.log1p(cleaned[i]) for i in idx]
    mean_x = sum(idx) / active
    mean_y = sum(ys) / active
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(idx, ys))
    den = sum((x - mean_x) ** 2 for x in idx)
    slope = num / den if den else 0.0
    slope *= active / (active + SHRINK_K)
    slope = max(-SLOPE_CAP, min(SLOPE_CAP, slope))

    last3 = sum(cleaned[-3:]) / 3.0
    level = math.log1p(last3)

    visits = int(game.get("visits") or 0)
    headroom = max(0.0, BREAKOUT_TARGET - visits)
    runway = headroom / max(last3, 1.0)
    log_runway = math.log1p(runway)

    fav_share = (game.get("favorites") or 0) / max(visits, 1)
    log_session = math.log(max(float(game.get("avg_session_min") or 0.1), 0.1))
    log_age = math.log(age)

    jump = 0.0
    for i in range(1, n):
        if daily[i - 1] > 0 and daily[i] > 3 * daily[i - 1]:
            jump = 1.0
            break

    # Sustained share: fraction of the game's ACTIVE days in the last 7
    # at >= half the week's max. Measured over active days only, so a
    # young launch is not scored as "unsustained" for days before it
    # existed (pre-launch zeros are not unsustained days); as a fraction
    # it is not confounded with how many days the game has been alive.
    # The old count-over-raw-last-7 version let a 4-day launch with a
    # fading burst (p03 g70381) outrank smooth multi-week growers,
    # because the fitted negative weight rewarded its low count.
    window = cleaned[-min(7, active):]
    week_max = max(window) if window else 0
    sustained = (
        sum(1 for v in window if v >= 0.5 * max(week_max, 1)) / len(window)
        if week_max > 0 and window
        else 0.0
    )

    young = 1.0 if age <= 4 else 0.0

    return (
        slope,
        level,
        log_runway,
        fav_share,
        log_session,
        log_age,
        jump,
        sustained,
        young,
    )


def breakout_probability(features):
    z = BIAS
    for value, weight, mean, std in zip(features, WEIGHTS, MEANS, STDS):
        z += weight * (value - mean) / std
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def platform_drift(games):
    """Median week-over-week growth over all games in the snapshot;
    separates no-breakout / quiet / normal / viral weeks."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 14:
            continue
        prior = sum(daily[:7])
        recent = sum(daily[7:])
        if prior > 0:
            ratios.append(recent / prior)
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < 0.905:
        return []

    if drift >= 1.12:
        max_picks, min_prob = 10, 0.05
    elif drift >= 0.98:
        max_picks, min_prob = 6, 0.10
    else:
        max_picks, min_prob = 3, 0.15

    scored = []
    for game in games:
        visits = int(game.get("visits") or 0)
        if visits >= ELIGIBLE_VISITS:
            continue
        features = game_features(game)
        if features is None:
            continue
        prob = breakout_probability(features)
        if prob >= min_prob:
            scored.append((-prob, game["id"]))
    scored.sort()
    return [game_id for _, game_id in scored[:max_picks]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[: -len(".in")]
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(output_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
