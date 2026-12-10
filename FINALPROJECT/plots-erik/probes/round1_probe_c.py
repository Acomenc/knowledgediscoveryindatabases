# Quick probe from idea loop round 1: organic premium (unit = organic-conventional pair).
# Run from plots-erik: uv run python probes/round1_probe_c.py
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import common as c
df = c.load(); tr_end, va_end = c.split_dates(df)
Pc, Po = c.wide(df, "conventional"), c.wide(df, "organic")
prem = Po / Pc - 1
tr = prem.index < va_end   # train + validation only
print("median premium by year:", (prem[tr].median(axis=1).groupby(prem.index[tr].year).mean()*100).round(1).to_dict())
print("premium range across markets (train+val mean): min %.0f%% (%s), max %.0f%% (%s)" % (
    prem[tr].mean().min()*100, prem[tr].mean().idxmin(), prem[tr].mean().max()*100, prem[tr].mean().idxmax()))
dc, do = Pc.diff()[tr], Po.diff()[tr]
z = pd.concat([dc.stack(), do.stack()], axis=1).dropna()
print("weekly change corr conv vs organic (same market):", round(z.corr().iloc[0,1], 3))
b = np.polyfit(z[0], z[1], 1)[0]; print("organic moves %.2f USD per 1 USD conventional move" % b)
# when conventional rises a lot over 8 weeks, what happens to the premium?
c8 = (Pc - Pc.shift(8))[tr]; p8 = (prem - prem.shift(8))[tr]
z = pd.concat([c8.stack(), p8.stack()], axis=1).dropna()
print("corr(8-wk conventional change, 8-wk premium change):", round(z.corr().iloc[0,1], 3))
# national: periods where organic cheaper than conventional
print("share of market-weeks with organic cheaper than conventional:", round((prem[tr] < 0).mean().mean(), 3))
print("by year:", ((prem[tr] < 0).mean(axis=1).groupby(prem.index[tr].year).mean()*100).round(1).to_dict())
