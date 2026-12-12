# Idea loop round 2 probes. Run from plots-erik: uv run python probes/round2_probe.py
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import common as c
df = c.load(); tr_end, va_end = c.split_dates(df); H = 4
last_ok = va_end - pd.Timedelta(weeks=H)   # last origin whose target stays out of test
for t in c.TYPES:
    P = c.wide(df, t, market_set="metros")
    nat = P.median(axis=1)                      # national = median metro price
    rel = P.sub(nat, axis=0)                    # local part
    fut = P.shift(-H) - P
    nat_f, rel_f = nat.shift(-H) - nat, rel.shift(-H) - rel
    m = P.index <= last_ok
    # B: how much of the 4-week price change is national vs local?
    tot = (fut[m] ** 2).mean().mean()
    print(f"\n=== {t}")
    print(f"B  share of 4-week change variance: national {(nat_f[m]**2).mean()/tot:.2f}, local {(rel_f[m]**2).mean().mean()/tot:.2f}")
    # D: variance ratio (random walk = 1)
    for k in [2, 4, 8, 13]:
        vr = (P.diff(k)[m].var() / (k * P.diff()[m].var()))
        print(f"D  variance ratio k={k:2d}: metros median {vr.median():.2f}   national {nat.diff(k)[m].var()/(k*nat.diff()[m].var()):.2f}")
    # A: national series 4-week forecasts, evaluated on origins in train (from 2016) and validation
    fc = {"naive": nat, "mean3": nat.rolling(3).mean(),
          "seasonal (last year's 4-wk move)": nat + (nat.shift(52 - H) - nat.shift(52)),
          "half seasonal": nat + 0.5 * (nat.shift(52 - H) - nat.shift(52))}
    for name, f in fc.items():
        e = (nat.shift(-H) - f).abs()
        tr_m = (e.index >= "2016-01-01") & (e.index < tr_end - pd.Timedelta(weeks=H))
        va_m = (e.index >= tr_end) & m
        n_e = (nat.shift(-H) - nat).abs()
        print(f"A  national {name:34s} rel MAE  2016-train {e[tr_m].mean()/n_e[tr_m].mean():.2f}   val {e[va_m].mean()/n_e[va_m].mean():.2f}")
    # same-calendar-week correlation of national 4-week moves year over year
    s = nat_f.dropna(); y = pd.DataFrame({yr: s[s.index.year == yr].values[:48] for yr in [2015, 2016] })
    s17 = s[(s.index.year == 2017) & (s.index <= last_ok)]
    print(f"A  corr of national 4-wk moves, 2015 vs 2016 same week: {y.corr().iloc[0,1]:.2f}; 2016 vs 2017 (to Nov): {np.corrcoef(s[s.index.year==2016].values[:len(s17)], s17.values)[0,1]:.2f}")

# E: shrink toward a long-run level: forecast = P + b * (MA_w - P), b fit on train origins
print("\nE  pull toward long-run mean, 4 weeks ahead (rel MAE vs naive)")
for t in c.TYPES:
    P = c.wide(df, t, market_set="metros"); fut = P.shift(-H) - P
    for w in [13, 26, 52]:
        gap = P.rolling(w, min_periods=w).mean() - P
        tr_m = P.index < tr_end - pd.Timedelta(weeks=H); va_m = (P.index >= tr_end) & (P.index <= last_ok)
        z = pd.concat([gap[tr_m].stack(), fut[tr_m].stack()], axis=1).dropna()
        b = np.polyfit(z[0], z[1], 1)[0]
        f = b * gap
        def rel(mask):
            e = (fut - f)[mask].abs().stack(); n = fut[mask].abs().stack(); idx = e.index.intersection(n.index)
            return e[idx].mean() / n[idx].mean()
        # rolling: refit b on expanding window each half-year
        print(f"   {t:12s} w={w:2d}  b={b:.2f}  train {rel(tr_m):.3f}  val {rel(va_m):.3f}")
