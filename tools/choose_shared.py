"""What each cut-off of the "counts on its own" check would do, on the first half only. python tools/choose_shared.py FILES"""
import sys

import pandas as pd

d = pd.concat(map(pd.read_csv, sys.argv[1:]))
d["base"] = [v if v == "too_close" or not p else ("do_not_say", "care", "say")[c] for v, p, c in zip(d.verdict, d.points, d.checks)]
for cut in (.2, .25, .3, .35, .4, .5, .6, 9):
    say, line = (d.base == "say") & (d.together < cut), [f"{cut:4}"]
    for t, rows in d.groupby("test"):
        s = say[d.test == t]
        line.append(f"{t}: say {s.mean():.0%}" + ("" if t[0] == "3" else f" right {rows.right[s].astype(bool).mean():.1%}"))
    print(" | ".join(line))
print(d[d.base == "say"].groupby(["test", "model"]).together.describe().round(2).to_string())
