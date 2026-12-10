# Quick probe from idea loop round 1. Run from plots-erik: uv run python probes/<file>.py
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
import common as c
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
df = c.load(); tr_end, va_end = c.split_dates(df)
H = 4
for t in c.TYPES:
    P = c.wide(df, t, market_set="metros")
    if t == "organic": pass
    d = P.diff()
    tr = d.index < tr_end
    # Probe 1: autocorrelation of weekly changes (train)
    ac1 = d[tr].apply(lambda s: s.autocorr(1)); ac2 = d[tr].apply(lambda s: s.autocorr(2))
    # Probe 1b: future 4-week change vs last 1-week change and vs deviation from own 8-wk mean
    fut = P.shift(-H) - P
    dev8 = P - P.rolling(8).mean()
    # Probe 2: gap to leave-one-out peer mean level (law of one price), demeaned per market on train
    peer = c.reference(P, "loo_mean"); gap = P - peer
    gap_dm = gap - gap[tr].mean()
    def stack(*frames):
        z = pd.concat([f.stack() for f in frames], axis=1).dropna(); return z
    rows = {}
    for name, X in [("last_change", d), ("dev_from_8wk_mean", dev8), ("peer_gap_demeaned", gap_dm)]:
        z = stack(X, fut); idx = z.index.get_level_values(0)
        zt, zv = z[idx < tr_end - pd.Timedelta(weeks=H)], z[(idx >= tr_end) & (idx < va_end - pd.Timedelta(weeks=H))]
        b = np.polyfit(zt.iloc[:,0], zt.iloc[:,1], 1)
        pred_v = np.polyval(b, zv.iloc[:,0])
        mae_naive = zv.iloc[:,1].abs().mean(); mae_m = (zv.iloc[:,1]-pred_v).abs().mean()
        rows[name] = dict(slope=round(b[0],3), corr_train=round(zt.corr().iloc[0,1],3), corr_val=round(zv.corr().iloc[0,1],3),
                          val_relMAE=round(mae_m/mae_naive,3))
    print(f"\n=== {t}: lag-1 autocorr of weekly changes (train): median {ac1.median():.3f}, share<0 {(ac1<0).mean():.2f}; lag-2 median {ac2.median():.3f}")
    print(pd.DataFrame(rows).T)
    # Probe 3: direction classification: rise > 5% in 4 weeks
    y = (P.shift(-H)/P - 1 > 0.05)
    feats = stack(d, dev8, gap_dm, y.astype(float).where(fut.notna()))
    idx = feats.index.get_level_values(0)
    ft, fv = feats[idx < tr_end - pd.Timedelta(weeks=H)], feats[(idx >= tr_end) & (idx < va_end - pd.Timedelta(weeks=H))]
    m = LogisticRegression().fit(ft.iloc[:,:3], ft.iloc[:,3])
    p = m.predict_proba(fv.iloc[:,:3])[:,1]
    print(f"rise>5% in 4wk: base rate train {ft.iloc[:,3].mean():.2f}, val {fv.iloc[:,3].mean():.2f}; val AUC {roc_auc_score(fv.iloc[:,3], p):.3f}; coefs {np.round(m.coef_[0],2)}")
    # Probe 9: upstate NY provenance
    if t == "conventional":
        V = c.wide(df, t, "TotalVolume")
        for mk in ["Albany", "BuffaloRochester", "Syracuse", "Charlotte"]:
            s = P[mk]; print(f"{mk:18s} mean vol {V[mk].mean():>9.0f}  repeated-price weeks {(s.diff()==0).mean():.2f}  weekly sd {s.diff().std():.3f}  acf1 {ac1[mk]:.2f}")
