"""4-week forecast, 42 metros, lookback 24: separate per type vs pooled vs pooled+organic flag vs cross-type input."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from common import load, wide, split_dates, calendar
df = load(); tr_end, va_end = split_dates(df); cal = calendar(df)
TI, VI = cal.get_loc(tr_end), cal.get_loc(va_end); L, H = 24, 4
W = {t: wide(df, t).to_numpy() for t in ["conventional", "organic"]}
def windows(t, cross=False):
    X, Y, S = [], [], []
    own, oth = W[t], W["organic" if t == "conventional" else "conventional"]
    for m in range(own.shape[1]):
        for j in range(L, len(cal) - H + 1):
            x = own[j-L:j, m]; y = own[j:j+H, m]
            xc = oth[j-L:j, m]
            if np.isnan(x).any() or np.isnan(y).any() or (cross and np.isnan(xc).any()): continue
            last = j + H - 1
            s = "train" if last < TI else ("val" if j >= TI and last < VI else None)
            if s is None: continue
            base = x[-1]; f = x - base
            if cross: f = np.concatenate([f, xc - xc[-1]])
            X.append(f); Y.append(y - base); S.append(s)
    return np.array(X), np.array(Y), np.array(S)
models = {"ridge": lambda: Ridge(alpha=10.0), "rf": lambda: RandomForestRegressor(200, max_depth=10, min_samples_leaf=5, n_jobs=-1, random_state=0)}
data = {t: windows(t) for t in W}; cross = {t: windows(t, True) for t in W}
def score(pred, Y): return np.abs(pred - Y).mean()
rows = []
for mn, mk in models.items():
    for t in W:
        X, Y, S = data[t]; tr, va = S == "train", S == "val"; naive = np.abs(Y[va]).mean()
        res = {"type": t, "model": mn, "naive MAE": naive}
        res["separate"] = score(mk().fit(X[tr], Y[tr]).predict(X[va]), Y[va]) / naive
        Xc, Yc, Sc = cross[t]; trc, vac = Sc == "train", Sc == "val"
        nc = np.abs(Yc[vac]).mean()
        res["separate + same city other type"] = score(mk().fit(Xc[trc], Yc[trc]).predict(Xc[vac]), Yc[vac]) / nc
        rows.append(res)
    # pooled
    Xs, Ys, Ss, Fs = [], [], [], []
    for i, t in enumerate(W):
        X, Y, S = data[t]; Xs.append(X); Ys.append(Y); Ss.append(S); Fs.append(np.full(len(X), i))
    X, Y, S, F = map(np.concatenate, (Xs, Ys, Ss, Fs)); tr = S == "train"
    for name, XX in {"pooled, no flag": X, "pooled + organic flag": np.column_stack([X, F]),
                     "pooled + flag + flag x inputs": np.column_stack([X, F, X * F[:, None]])}.items():
        p = mk().fit(XX[tr], Y[tr]).predict(XX)
        for i, t in enumerate(W):
            va = (S == "val") & (F == i); naive = np.abs(Y[va]).mean()
            r = next(r for r in rows if r["type"] == t and r["model"] == mn); r[name] = score(p[va], Y[va]) / naive
out = pd.DataFrame(rows).set_index(["model", "type"]).round(3)
print(out.T.to_string())
