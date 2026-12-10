"""Predict log volume change of PLU p in city r from t to t+h, given other cells' changes over the same weeks (known).
A: same city, other PLUs + bags   B: same PLU, other 41 cities   C: all other cells   PCA latent on all cells."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from common import load, wide, split_dates
df = load(); tr_end, va_end = split_dates(df)
COLS = ["small", "large", "xlarge", "TotalBags"]
for t in ["conventional", "organic"]:
    LP = np.log(wide(df, t))
    V = {c: np.log(wide(df, t, value=c).clip(lower=1)) for c in COLS}
    cities = V["small"].columns
    plus = ["small", "large"] + (["xlarge"] if t == "conventional" else [])   # organic xlarge mostly 0
    idx = V["small"].index
    for h in [1, 4]:
        D = {c: V[c] - V[c].shift(h) for c in COLS}            # h-week log change
        allcells = pd.concat({(c, m): D[c][m] for c in COLS for m in cities}, axis=1)
        tr = (idx < tr_end); va = (idx >= tr_end) & (idx < va_end)
        # PCA loadings from train weekly log changes of all cells
        W1 = pd.concat({(c, m): (V[c][m].diff()) for c in COLS for m in cities}, axis=1)
        Wt = W1[tr].fillna(0); sd = Wt.std().replace(0, 1); Z = (Wt / sd).to_numpy()
        Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2]
        tags = []
        res = {k: [] for k in ["naive", "A same city other PLUs", "B same PLU other cities", "C all other cells", "PCA k=3 all other cells", "PCA k=10 all other cells", "D own city price change", "E D + same PLU other cities"]}
        for p in plus:
            for r in cities:
                y = D[p][r]
                feats = {"A same city other PLUs": pd.concat({c: D[c][r] for c in COLS if c != p}, axis=1),
                         "B same PLU other cities": D[p].drop(columns=r),
                         "C all other cells": allcells.drop(columns=(p, r)),
                         "D own city price change": (LP[r] - LP[r].shift(h)).to_frame(),
                         "E D + same PLU other cities": pd.concat([(LP[r] - LP[r].shift(h)).rename("price"), D[p].drop(columns=r)], axis=1)}
                ok0 = y.notna(); tags.append(p)
                res["naive"].append(y[va & ok0].abs().mean())
                for n, X in feats.items():
                    ok = ok0 & X.notna().all(1)
                    m = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(X[tr & ok].to_numpy(), y[tr & ok].to_numpy())
                    res[n].append((m.predict(X[va & ok].to_numpy()) - y[va & ok]).abs().mean())
                cols = list(allcells.columns); j = cols.index((p, r)); o = np.arange(len(cols)) != j
                Xva = (allcells[va] / (sd.to_numpy() * np.sqrt(h))).to_numpy(); okr = ~np.isnan(Xva).any(1) & y[va].notna().to_numpy()
                for k in [3, 10]:
                    L = Vt[:k].T
                    f = np.linalg.lstsq(L[o], Xva[okr][:, o].T, rcond=None)[0]
                    pred = (L[j] @ f) * sd.iloc[j] * np.sqrt(h)
                    res[f"PCA k={k} all other cells"].append(np.abs(pred - y[va].to_numpy()[okr]).mean())
        nv = np.mean(res["naive"])
        print(f"\n== {t}, h={h}: mean abs error of log volume change (≈ % error/100), PLUs {plus}, 42 metros")
        tg = np.array(tags)
        for n, v in res.items():
            v = np.array(v); per = "  ".join(f"{q}: {v[tg==q].mean():.3f}" for q in plus)
            print(f"  {n:28s} {v.mean():.3f}  ({v.mean()/nv:.2f}x naive)   {per}")
