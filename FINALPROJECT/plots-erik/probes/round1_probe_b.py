# Quick probe from idea loop round 1. Run from plots-erik: uv run python probes/<file>.py
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import common as c
df = c.load(); tr_end, va_end = c.split_dates(df); H = 4
half = lambda ix: pd.Series(ix.year.astype(str) + np.where(ix.month <= 6, "H1", "H2"), index=ix)
for t in c.TYPES:
    P = c.wide(df, t, market_set="metros")
    fut = P.shift(-H)
    err = {"naive": (fut - P).abs()}
    for k in [2, 3, 4, 8]:
        err[f"mean{k}"] = (fut - P.rolling(k).mean()).abs()
    for a in [0.5]:
        err["ewm0.5"] = (fut - P.ewm(alpha=a).mean()).abs()
    per = half(P.index)
    # exclude origins whose target reaches into test
    ok = P.index < va_end - pd.Timedelta(weeks=H)
    tab = pd.DataFrame({k: v[ok].mean(axis=1).groupby(per[ok]).mean() for k, v in err.items()})
    rel = tab.div(tab["naive"], axis=0).round(3)
    rel["val?"] = ["" ]*len(rel)
    print(f"\n=== {t}: 4-week-ahead MAE relative to naive, by half-year of forecast origin (val = 2017-08..2017-11)")
    print(rel.drop(columns="val?"))
    v = (P.index >= tr_end) & ok
    print("validation only:", {k: round(e[v].mean().mean()/err['naive'][v].mean().mean(),3) for k, e in err.items()})
    # spread mean reversion: relative price vs peers
    peer = c.reference(P, "loo_mean"); S = P - peer
    Sdm = S - S[P.index < tr_end].mean()
    futS = S.shift(-H) - S
    for name, m in [("train", P.index < tr_end - pd.Timedelta(weeks=H)), ("val", v)]:
        z = pd.concat([Sdm[m].stack(), futS[m].stack()], axis=1).dropna()
        b = np.polyfit(z[0], z[1], 1)[0]
        print(f"spread {name}: slope {b:.2f} (share of gap closed in 4 wk), corr {z.corr().iloc[0,1]:.2f}, n={len(z)}")
    # half-life via AR(1) of weekly demeaned spread on train
    z = pd.concat([Sdm[P.index < tr_end].shift(1).stack(), Sdm[P.index < tr_end].stack()], axis=1).dropna()
    phi = np.polyfit(z[0], z[1], 1)[0]; print(f"spread weekly AR(1) phi {phi:.3f} -> half-life {np.log(0.5)/np.log(phi):.1f} weeks")
    # does spread forecast beat naive on the *market price*? forecast = P + slope_train*Sdm
    zt = pd.concat([Sdm[P.index < tr_end - pd.Timedelta(weeks=H)].stack(), futS[P.index < tr_end - pd.Timedelta(weeks=H)].stack()], axis=1).dropna()
    bt = np.polyfit(zt[0], zt[1], 1)[0]
    fc = P + bt * Sdm
    print("price MAE rel naive with spread correction: val", round(((fut-fc).abs()[v].mean().mean())/err['naive'][v].mean().mean(),3),
          " train", round(((fut-fc).abs()[P.index < tr_end - pd.Timedelta(weeks=H)].mean().mean())/err['naive'][P.index < tr_end - pd.Timedelta(weeks=H)].mean().mean(),3))
