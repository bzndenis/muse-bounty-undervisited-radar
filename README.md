# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"
($500, 15 places, 1st $151).

`main.py` (pure Python 3 stdlib, no network) reads one JSON snapshot of Roblox
game records from `/input/<id>.in` and writes a ranked shortlist of at most 10
eligible game ids (under 25,000 total visits) most likely to pass 100,000 visits
within the following 30 days to `/output/<id>.out`.

Scoring: sustained-growth momentum (recent vs earlier daily visits), favorite
rate and session length as staying-power signals, spike discounting, and a
quiet-week guard that outputs an empty list when no game shows real momentum.

Verified with the kit's official checker: dev 76/100, leave-one-out estimate
72/96, deterministic, 0.105 s for 13 cases, 10 edge cases pass.
