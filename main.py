"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
within 30 days of the snapshot.

Entry for make.fun bounty u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.

How it works (plain words)
--------------------------
For every game under 25,000 total visits we estimate the probability that it
breaks out (reaches 100,000 visits within 30 days) and rank the games by that
probability, most likely first.

Two independent probability estimates are averaged:
  1. A logistic regression on snapshot features (fitted on the kit's 12 public
     practice snapshots; 68 breakouts among 2,325 eligible games).
  2. A "growth" model: a linear regression predicts log(gain over the next
     30 days) from the same features; the breakout probability is the chance
     that the predicted gain clears the visits still needed to reach 100,000,
     under the fitted residual noise (a normal tail probability).

Features per game (all robust to the single-day spikes the simulation plants):
  - sustained recent level: the 2nd-smallest of the last up-to-5 active daily
    counts (a one-day spike cannot inflate it; a genuine launch stays high);
  - robust growth slope: log ratio of the recent level to the early level
    over the game's active days, plus acceleration and day-over-day
    consistency;
  - headroom: log of (visits still needed per day) / (recent level);
  - quality: favorites share and average session length (staying power);
  - age: days since release and number of active days (breakouts are young);
  - spike-ness: the biggest daily count over the recent median;
  - week context (same for every game in a snapshot): the platform drift
    (established games' second-half vs first-half daily visits), the median
    growth slope across eligible games, and the share of eligible games that
    are growing. In a week where the whole platform is shrinking and almost
    nothing grows, nothing breaks out, so the program answers with an empty
    list instead of guessing (a no-breakout week is passed only by []).

Selection: games are listed while their averaged probability is at least
0.15, at most 10, best first. If the week looks like a no-breakout week
(median slope below -0.005, fewer than 6% of games growing, platform drift
below 0.02) the answer is the empty list.

Harness contract (program/v1): the program reads every *.in file in
MAKEFUN_INPUT_DIR (default /input) and writes the matching *.out file in
MAKEFUN_OUTPUT_DIR (default /output) as {"ranked": [...]}. It never crashes:
any unreadable or malformed input yields an empty ranked list for that file.
It is fully deterministic (no randomness, no time, no dict-order dependence):
two runs on the same input write identical bytes.

Pure standard library, no network, no files besides the input/output dirs.
"""

import json
import math
import os
import statistics

# ---------------------------------------------------------------------------
# Fitted weights (fitted offline on the kit's 12 public practice snapshots;
# see VERIFICATION.md for the fit and the leave-one-case-out evaluation).
# The logistic model standardises each feature with MU/SD, then applies W
# (W[0] is the intercept). The gain model does the same with its own MU/SD/W
# and residual noise SIGMA.
# ---------------------------------------------------------------------------

LOGIT_MU = [4.553311, 0.010995, 8.060291, 3.572775, 0.052467, 13.89871, 3.526679, 0.568514, 2.353294, 0.085661, 0.095484, 1.709294, 0.06327, 0.236141, 0.003669, 0.104516, 0.466865, 0.020771, 4.699264, 0.839476]
LOGIT_SD = [1.492318, 0.068582, 1.31499, 1.581743, 0.029847, 7.748136, 1.569637, 0.614275, 0.62198, 0.160719, 0.293882, 3.74993, 0.365058, 0.212167, 0.012798, 0.076904, 0.181322, 0.41911, 1.531144, 2.087067]
LOGIT_W = [-6.243881, 0.545464, -0.417133, 0.003577, -0.052459, 0.511287, 0.265233, -0.50791, -1.067849, -0.184127, -0.11759, -0.24974, 0.162921, 1.046484, -0.061105, 0.311227, 0.741818, 0.414123, 0.155954, 0.42734, 0.136214]
GAIN_MU = [4.553311, 0.010995, 8.060291, 3.572775, 0.052467, 13.89871, 3.526679, 0.568514, 2.353294, 0.085661, 0.095484, 1.709294, 0.06327, 0.236141, 0.003669, 0.104516, 0.466865, 0.020771, 4.699264, 0.839476]
GAIN_SD = [1.492318, 0.068582, 1.31499, 1.581743, 0.029847, 7.748136, 1.569637, 0.614275, 0.62198, 0.160719, 0.293882, 3.74993, 0.365058, 0.212167, 0.012798, 0.076904, 0.181322, 0.41911, 1.531144, 2.087067]
GAIN_W = [8.008203, 0.126626, 0.169857, -0.076969, -0.108339, 0.075922, 0.058595, -1.299093, -0.168929, 0.081141, 0.068618, 0.027203, 0.188031, 0.037777, -0.065792, 0.048526, 0.076683, 0.248776, 0.075311, 0.033108, -0.088811]
GAIN_SIGMA = 0.676424

THRESHOLD = 0.15
LOGIT_WEIGHT = 0.6  # ensemble: 0.6 * logistic + 0.4 * gain model


def _q2(values):
    """Second-smallest value (robust low level); the smallest alone is noisy."""
    s = sorted(values)
    if not s:
        return 0.0
    if len(s) == 1:
        return float(s[0])
    return float(s[1])


def _median(values):
    return float(statistics.median(values)) if values else 0.0


def _slope(active):
    """Robust log growth slope per day over the game's active days."""
    m = len(active)
    if m <= 5:
        return 0.0
    recent = _q2(active[-5:])
    early = _q2(active[:5])
    if early <= 0 or recent <= 0:
        return 0.0
    return math.log(recent / early) / max(1, m - 5)


def week_features(games):
    """Week-level context shared by every game in one snapshot."""
    established = [g for g in games
                   if isinstance(g, dict) and (g.get("visits") or 0) >= 25000
                   and g.get("daily_visits")]
    drift = 0.0
    if established:
        first = 0.0
        last = 0.0
        for g in established:
            d = g["daily_visits"]
            half = max(1, len(d) // 2)
            first += sum(d[:half])
            last += sum(d[half:])
        drift = (last / first - 1.0) if first > 0 else 0.0
    drift_all = 0.0
    first = 0.0
    last = 0.0
    for g in games:
        d = g.get("daily_visits") if isinstance(g, dict) else None
        if d:
            half = max(1, len(d) // 2)
            first += sum(d[:half])
            last += sum(d[half:])
    if first > 0:
        drift_all = last / first - 1.0
    eligible = [g for g in games
                if isinstance(g, dict)
                and isinstance(g.get("visits"), (int, float))
                and g["visits"] < 25000]
    slopes = []
    for g in eligible:
        d = g.get("daily_visits") or []
        m = min(len(d), max(1, g.get("days_since_release") or 1))
        slopes.append(_slope(d[-m:]) if m else 0.0)
    slopes.sort()
    med_slope = slopes[len(slopes) // 2] if slopes else 0.0
    frac_grow = (sum(1 for s in slopes if s > 0.10) / len(slopes)) if slopes else 0.0
    return drift, drift_all, med_slope, frac_grow, eligible


def features(game, wf):
    """The 20 features, in the exact order the fitted weights expect."""
    drift, drift_all, med_slope, frac_grow, _elig = wf
    d = game.get("daily_visits") or []
    days = game.get("days_since_release") or 1
    visits = game.get("visits") or 0
    m = min(len(d), max(1, days))
    a = d[-m:] if m else []
    recent = _q2(a[-5:]) if a else 0.0
    med3 = _median(a[-3:]) if a else 0.0
    slope = _slope(a)
    slope = max(-0.1, min(0.35, slope))
    fav = (game.get("favorites") or 0) / max(1, visits)
    sess = game.get("avg_session_min") or 0
    need = (100000 - visits) / 30.0
    need_ratio = need / max(1.0, recent)
    spike = (max(d) / max(1.0, _median(a[-5:]) if a else 1.0)) if d else 1.0
    last_ratio = (d[-1] / max(1.0, recent)) if d else 1.0
    inc = 0
    tot = 0
    for i in range(1, len(a)):
        if a[i - 1] > 0 and a[i] > 0:
            tot += 1
            if a[i] > a[i - 1]:
                inc += 1
    cons = inc / tot if tot else 0.5
    if m >= 6:
        accel = math.log(max(1.0, _median(a[-3:])) / max(1.0, _median(a[-6:-3])))
    else:
        accel = 0.0
    accel = max(-1.0, min(1.5, accel))
    return [
        math.log1p(recent),                       # 0 sustained level
        slope,                                    # 1 growth slope
        math.log1p(visits),                       # 2 total visits
        math.log(max(1, days)),                   # 3 age
        fav,                                      # 4 favorites share
        sess,                                     # 5 session length
        math.log(max(0.05, need_ratio)),          # 6 need ratio (log)
        math.log(max(1.0, spike)),                # 7 spike-ness
        math.log(max(1, m)),                      # 8 active days
        drift,                                    # 9 week drift (established)
        1.0 if m <= 3 else 0.0,                  # 10 very new launch
        last_ratio,                               # 11 last-day jump
        slope * math.log1p(recent),               # 12 slope x level
        drift_all,                                # 13 week drift (all games)
        med_slope,                                # 14 week median slope
        frac_grow,                                # 15 week share growing
        cons,                                     # 16 day-over-day consistency
        accel,                                    # 17 acceleration
        math.log1p(med3),                         # 18 median of last 3 days
        (1.0 if m <= 5 else 0.0) * math.log1p(recent),  # 19 launch x level
    ]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    e = math.exp(z)
    return e / (1.0 + e)


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _linear(mu, sd, w, x):
    total = w[0]
    for wi, mui, sdi, xi in zip(w[1:], mu, sd, x):
        total += wi * ((xi - mui) / sdi if sdi else 0.0)
    return total


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot object."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    wf = week_features(games)
    drift, _drift_all, med_slope, frac_grow, eligible = wf
    # No-breakout week gate: platform shrinking, almost nothing growing.
    # The threshold sits between the practice weeks that broke out
    # (median slope >= -0.002) and the ones that did not (<= -0.007).
    if med_slope < -0.005 and frac_grow < 0.06 and drift < 0.02:
        return []
    scored = []
    for game in eligible:
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        x = features(game, wf)
        p_logit = _sigmoid(_linear(LOGIT_MU, LOGIT_SD, LOGIT_W, x))
        mu_gain = _linear(GAIN_MU, GAIN_SD, GAIN_W, x)
        need = 100000 - (game.get("visits") or 0)
        z = (mu_gain - math.log(max(1.0, need))) / GAIN_SIGMA
        p_gain = _phi(z)
        p = LOGIT_WEIGHT * p_logit + (1.0 - LOGIT_WEIGHT) * p_gain
        scored.append((p, gid))
    # Deterministic order: probability desc, id asc as tie-break.
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = []
    for p, gid in scored[:10]:
        if p >= THRESHOLD:
            picks.append(gid)
    return picks


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    except Exception:
        snapshot = None
    try:
        picks = rank_snapshot(snapshot) if snapshot is not None else []
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, case_id + ".out"))


if __name__ == "__main__":
    main()
