#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
visits within 30 days after the snapshot.

Method (fitted on the 12 public practice snapshots):
  A logistic regression scores every eligible game (visits < 25,000).
  The score uses the shape of the 14-day daily-visits series -- the
  recent slope, the whole-window log-linear slope and fit, the noise
  around the trend, and whether the last day sits above the trend --
  plus staying-power signals (favorites share, session length), age,
  and level.  The key discrimination is smooth sustained growth:
  a one-day spike that fades scores low (high noise, negative recent
  slope), while a steady grower scores high even at a modest level.
  Games are ranked by predicted breakout probability; only games with
  P >= 0.20 are listed (at most 10), so a weak week lists few.
  A week-level rule empties the list when the platform itself is
  drifting down: the median recent slope over eligible games is below
  -0.005, which marks a week where nothing breaks out.

Reads every /input/<id>.in snapshot and writes /output/<id>.out as
{"ranked": [...]}.  Standard library only, no network, deterministic.
"""

import glob
import json
import math
import os
import statistics

# Logistic-regression weights, fitted (ridge 0.1) on the 12 practice
# snapshots (2,325 eligible games, 68 breakouts).  Feature order:
# const, loglevel, sl4, sl7, sl14, r2, fav, sess, logvisits, isnew,
# logneed, accel, sl4_r2, noise, last_resid, log_growth_mult, age_mid.
WEIGHTS = [
    -0.5803413707215269, 0.6826250462234287, -2.2280076599295167,
    -1.9813048345114255, 9.354868544598268, 1.8604805398637798,
    3.966265724942067, 0.055809237495201454, 0.18664386827934268,
    4.206509761851032, -0.9873738370977043, -0.2467028254212979,
    0.9923152901362191, -1.9682562287699008, 1.9670766925743133,
    0.48965550838376426, 0.9159696836966483,
]

T_INC = 0.20        # include a game only if P(breakout) >= 0.20
EMPTY_MED_SL4 = -0.005  # median recent slope below this -> empty list
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def _slope(vals):
    """Slope of log(v+1) against day index for a short series."""
    ys = [math.log(v + 1.0) for v in vals]
    xs = list(range(len(vals)))
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(game):
    d = game["daily_visits"]
    n = len(d)
    nz = sum(1 for v in d if v > 0)

    ys = [math.log(v + 1.0) for v in d]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    a = my - b * mx
    pred = [a + b * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    if nz < 4:
        r2 = -1.0
    noise = math.sqrt(ss_res / max(1, n - 2))
    trend_level = math.exp(a + b * (n - 1)) - 1.0
    last_resid = ys[-1] - pred[-1]

    sl4 = _slope(d[-4:])
    sl7 = _slope(d[-7:])

    # Spike-adjusted current level: mean of the last 3 days, with a
    # last day far above the recent median replaced by the trend level.
    prev = d[-5:-1] if n >= 2 else []
    base = statistics.median(prev) if prev else max(1.0, trend_level)
    last_adj = d[-1]
    if d[-1] > 2.5 * max(1.0, base):
        last_adj = max(1.0, trend_level)
    level3 = (d[-3] + d[-2] + last_adj) / 3.0 if n >= 3 else float(d[-1])
    level = max(level3, 1.0)

    nz_vals = [v for v in d if v > 0]
    if len(nz_vals) >= 3:
        growth_mult = (sum(nz_vals[-3:]) / 3.0) / max(
            1.0, sum(nz_vals[:3]) / 3.0)
    else:
        growth_mult = 1.0

    visits = game["visits"]
    days = game["days_since_release"]
    return {
        "id": game["id"],
        "visits": visits,
        "level": level,
        "sl4": sl4,
        "sl7": sl7,
        "sl14": b,
        "r2": r2,
        "fav": game["favorites"] / max(1, visits),
        "sess": game["avg_session_min"],
        "isnew": 1.0 if nz <= 3 else 0.0,
        "logneed": math.log(BREAKOUT_VISITS - visits),
        "accel": sl4 - sl7,
        "sl4_r2": sl4 * max(0.0, r2),
        "noise": noise,
        "last_resid": last_resid,
        "log_growth_mult": math.log(growth_mult),
        "age_mid": math.exp(-((days - 30.0) / 15.0) ** 2),
    }


def _prob(feat):
    x = [
        1.0,
        math.log(feat["level"]),
        feat["sl4"],
        feat["sl7"],
        feat["sl14"],
        feat["r2"] if feat["r2"] >= 0 else 0.5,
        feat["fav"],
        feat["sess"],
        math.log(feat["visits"] + 1),
        feat["isnew"],
        feat["logneed"],
        feat["accel"],
        feat["sl4_r2"],
        feat["noise"],
        feat["last_resid"],
        feat["log_growth_mult"],
        feat["age_mid"],
    ]
    z = sum(w * v for w, v in zip(WEIGHTS, x))
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    games = snapshot["games"]
    feats = []
    for g in games:
        if g["visits"] < ELIGIBLE_VISITS:
            feats.append(_features(g))
    if not feats:
        return []
    med_sl4 = statistics.median([f["sl4"] for f in feats])
    if med_sl4 < EMPTY_MED_SL4:
        return []
    scored = [(f["id"], _prob(f)) for f in feats]
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, p in scored if p >= T_INC][:MAX_PICKS]


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for in_path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        case_id = os.path.splitext(os.path.basename(in_path))[0]
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(out_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
