"""Probe: can a region's price be reconstructed from the other regions' same-week prices
via a low-rank latent model (region loadings z_r, weekly factors f_t)?"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from common import load, wide, split_dates
df = load(); tr_end, va_end = split_dates(df)
for t in ["conventional", "organic"]:
    P = np.log(wide(df, t))                       # weeks x 42 metros, log price
    tr, va = P[P.index < tr_end], P[(P.index >= tr_end) & (P.index < va_end)]
    mu = tr.mean(); Xtr = (tr - mu).to_numpy(); Xva = (va - mu).to_numpy()
    U, S, Vt = np.linalg.svd(Xtr, full_matrices=False)
    ev = S**2 / (S**2).sum()
    rows = {}
    for k in [1, 2, 3, 5, 10]:
        Z = Vt[:k].T                               # region loadings (42 x k), learned on train
        err = np.zeros_like(Xva)
        for r in range(Xva.shape[1]):
            o = np.arange(Xva.shape[1]) != r
            f = np.linalg.lstsq(Z[o], Xva[:, o].T, rcond=None)[0]   # weekly factors from the others
            err[:, r] = (Z[r] @ f) - Xva[:, r]
        rows[f"latent k={k}"] = err
    # mean shift: r = own mean + average deviation of the others (k=0-ish)
    err = np.zeros_like(Xva)
    for r in range(Xva.shape[1]):
        o = np.arange(Xva.shape[1]) != r
        err[:, r] = Xva[:, o].mean(1) - Xva[:, r]
    rows["others' mean shift"] = err
    # ridge regression of r on all others (synthetic-control style), fit on train
    err = np.zeros_like(Xva)
    for r in range(Xva.shape[1]):
        o = np.arange(Xva.shape[1]) != r
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Xtr[:, o], Xtr[:, r])
        err[:, r] = m.predict(Xva[:, o]) - Xva[:, r]
    rows["ridge on others"] = err
    # ridge on others' same-week prices + own last week (nowcast with own history)
    L = (P.shift(1) - mu); Ltr = L[P.index < tr_end].to_numpy(); Lva = L[(P.index >= tr_end) & (P.index < va_end)].to_numpy()
    err = np.zeros_like(Xva)
    for r in range(Xva.shape[1]):
        o = np.arange(Xva.shape[1]) != r
        A = np.column_stack([Xtr[:, o], Ltr[:, r]]); ok = ~np.isnan(A).any(1) & ~np.isnan(Xtr[:, r])
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(A[ok], Xtr[ok, r])
        err[:, r] = m.predict(np.column_stack([Xva[:, o], Lva[:, r]])) - Xva[:, r]
    rows["ridge on others + own last week"] = err
    # references using r's own data: train mean; last week's own price
    rows["own train mean"] = -Xva
    last = (P.shift(1) - mu)[(P.index >= tr_end) & (P.index < va_end)].to_numpy()
    rows["own last week (naive 1w)"] = last - Xva
    lv = va.to_numpy(); pv = np.exp(lv); out = {}
    for name, e in rows.items():
        usd = np.abs(np.exp(e + lv) - pv)   # USD error
        out[name] = usd.mean()
    print(f"\n== {t}: variance explained by first 1/2/3/5 components of train log prices: "
          + " / ".join(f"{ev[:k].sum():.0%}" for k in [1, 2, 3, 5]))
    for n, v in sorted(out.items(), key=lambda x: x[1]): print(f"  {n:28s} val MAE {v:.3f} USD")
    # per-region: best latent k=3 vs naive 1w
    e3 = np.abs(np.exp(rows["latent k=3"] + lv) - pv).mean(0)
    en = np.abs(np.exp(rows["own last week (naive 1w)"] + lv) - pv).mean(0)
    s = pd.Series(e3 / en, index=va.columns).sort_values()
    print("  k=3 / naive1w per region: best", s.head(4).round(2).to_dict(), "\n   worst", s.tail(4).round(2).to_dict(),
          f"\n   regions where k=3 beats naive1w: {(s<1).sum()}/42")
