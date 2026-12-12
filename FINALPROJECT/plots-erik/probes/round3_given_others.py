"""Predict city r at week t+h, given r's own price up to t and the other cities' prices at t+h (already known)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from common import load, wide, split_dates
df = load(); tr_end, va_end = split_dates(df)
for t in ["conventional", "organic"]:
    P = wide(df, t)
    for h in [1, 4]:
        own = P.shift(h)                                   # own last known price (naive)
        tgt_tr = (P.index < tr_end); tgt_va = (P.index >= tr_end) & (P.index < va_end)
        e = {"naive (own price h weeks ago)": [], "others at t+h": [], "others at t+h + own": [],
             "own + others' change since t": []}
        per = {}
        for r in P.columns:
            o = [c for c in P.columns if c != r]
            Y = P[r] - own[r]                              # target: change since last known own price
            Xo = P[o].sub(own[r], axis=0)                  # others' prices relative to r's last price
            dO = (P[o] - P[o].shift(h))                    # others' change over the same h weeks
            feats = {"others at t+h": Xo, "others at t+h + own": Xo.assign(own=own[r]), "own + others' change since t": dO}
            e["naive (own price h weeks ago)"].append((Y[tgt_va]).abs().mean())
            for name, X in feats.items():
                ok = X.notna().all(1) & Y.notna()
                m = RidgeCV(alphas=np.logspace(-2, 4, 14)).fit(X[ok & tgt_tr], Y[ok & tgt_tr])
                err = (m.predict(X[ok & tgt_va]) - Y[ok & tgt_va]).abs().mean()
                e[name].append(err)
                if name == "own + others' change since t": per[r] = err / e["naive (own price h weeks ago)"][-1]
        print(f"\n== {t}, h={h} weeks: validation MAE (USD), mean over 42 cities")
        for n, v in e.items(): print(f"  {n:32s} {np.mean(v):.3f}  ({np.mean(v)/np.mean(e['naive (own price h weeks ago)']):.2f}x naive)")
        s = pd.Series(per).sort_values()
        print(f"  others' change rule beats naive in {(s<1).sum()}/42; best {s.head(3).round(2).to_dict()}; worst {s.tail(3).round(2).to_dict()}")
