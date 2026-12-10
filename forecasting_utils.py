"""Shared window construction, fitting and scoring for both notebooks."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from threadpoolctl import threadpool_limits

CV = [84, 101, 118, 135]   # number of observed weeks at each initial fit
TEST = 152
H = 4
df = pd.read_csv("avocado_preprocessed_full.csv", parse_dates=["Date"])

def panel(column):
    return df.pivot(index="Date", columns=["region", "type"], values=column).sort_index()

prices = panel("AveragePrice")
dates = prices.index
ids = prices.columns.to_frame(index=False)
P = prices.to_numpy().T
assert P.shape == (84, 169) and np.isfinite(P).all()
assert dates.equals(pd.date_range(dates[0], periods=len(dates), freq="7D"))
categories = pd.get_dummies(ids, dtype=float).to_numpy()
sales_columns = ["Total Volume", "small/medium", "large", "extra large",
                 "Small Bags", "Large Bags", "XLarge Bags"]
sales = np.log1p(np.stack([panel(k).to_numpy().T for k in sales_columns], axis=2))

def schedule():
    rows = []
    for i, b in enumerate(CV + [TEST]):
        rows.append(["Test" if b == TEST else f"CV {i+1}", dates[0].date(),
                     dates[b-1].date(), dates[b].date(), dates[b+16].date()])
    return pd.DataFrame(rows, columns=["Block","Fit from","Fit through","First target","Last target"])

def origins(b):
    # Zero-based index of the last known price. One origin for forecasts beyond the CSV.
    return np.array([b-1]) if b == len(dates) else np.arange(b-1, b+17-H)

def truth(b):
    return P[:, origins(b)[:,None] + np.arange(1,H+1)]

def groups(strategy):
    if strategy == "Global":
        return [np.arange(len(P))]
    if strategy == "Per type":
        return list(ids.groupby("type").indices.values())
    if strategy == "Local":
        return [np.array([i]) for i in range(len(P))]
    raise ValueError(strategy)

def inputs(t, lag, features):
    # Axes are series, forecast origin, feature. Every input is known by t.
    weeks = t[:,None] + np.arange(1-lag,1)
    x = P[:,weeks]
    parts = [x]
    if features in ("PRICE_ID","VOPRI_ID","ALLFEATURE"):
        parts.append(np.broadcast_to(categories[:,None,:], (*x.shape[:2], categories.shape[1])))
    if features in ("VOPRI","VOPRI_ID","ALLFEATURE"):
        # One full chronological window per sales variable, aligned with the prices.
        count = len(sales_columns) if features == "ALLFEATURE" else 1
        for column in range(count):
            parts.append(sales[:,weeks,column])
    if features == "ALLFEATURE":
        angle = 2*np.pi*t/52.1775
        calendar = np.column_stack([t, dates[t].year, np.sin(angle), np.cos(angle)])
        parts.append(np.broadcast_to(calendar, (*x.shape[:2],4)))
    return np.concatenate(parts,axis=2)

def regress(c, x, y, future):
    params = c["params"]
    seed = c.get("seed",0)
    if c["model"] == "Forest":
        model = RandomForestRegressor(n_estimators=40, random_state=seed, **params)
        return model.fit(x,y).predict(future)

    scaler = StandardScaler().fit(x)
    x, future = scaler.transform(x), scaler.transform(future)
    if c["model"] == "Ridge":
        # Penalize relative to mean squared error, independent of training group size.
        model = Ridge(alpha=params["penalty"] * len(x))
        return model.fit(x,y).predict(future)

    sy = StandardScaler().fit(y)
    y = sy.transform(y)
    net = MLPRegressor(hidden_layer_sizes=(params["width"],), alpha=params["alpha"],
                       learning_rate_init=params["rate"], batch_size=min(128,len(x)),
                       random_state=seed)
    for _ in range(40):
        net.partial_fit(x,y)  # one epoch, preserving the optimizer state
    return sy.inverse_transform(net.predict(future))

def supervised(c,b):
    lag = c["lag"]
    train = np.arange(lag-1,b-H)
    test = origins(b)
    assert train[-1]+H <= test[0]
    x = inputs(train,lag,c["features"])
    z = inputs(test,lag,c["features"])
    y = P[:,train[:,None]+np.arange(1,H+1)]
    if c["target"] == "change":
        y = y-P[:,train,None]
    pred = np.full((len(P),len(test),H),np.nan)
    for rows in groups(c["strategy"]):
        fitted = regress(c, x[rows].reshape(-1,x.shape[-1]), y[rows].reshape(-1,H),
                         z[rows].reshape(-1,z.shape[-1]))
        pred[rows] = fitted.reshape(len(rows),len(test),H)
    if c["target"] == "change":
        pred += P[:,test,None]
    return pred

def arima(order,b):
    forecasts = []
    for row in P:
        model = ARIMA(row[:b],order=tuple(order))
        state = model.fit()
        if not state.mle_retvals["converged"]:
            state = model.fit(method_kwargs={"method":"powell","maxiter":500})
            assert state.mle_retvals["converged"]
        series = []
        for t in origins(b):
            if t >= b:
                state = state.extend(row[t:t+1])
            series.append(state.forecast(H))
        forecasts.append(series)
    return np.asarray(forecasts)

def predict(c,b):
    if c["model"] == "Benchmark":
        p = np.repeat(P[:,origins(b),None],H,axis=2)
    elif c["model"] == "ARIMA":
        p = arima(c["params"]["order"],b)
    else:
        p = supervised(c,b)
    assert p.shape == (len(P),len(origins(b)),H) and np.isfinite(p).all()
    return p

def metrics(error):
    return {"MAE":np.abs(error).mean(),"RMSE":np.sqrt(np.mean(error**2))}

def validate(c):
    with threadpool_limits(limits=1,user_api="blas"):
        errors = [predict(c,b)-truth(b) for b in CV]
    folds = {f"CV{i+1}":np.abs(e).mean() for i,e in enumerate(errors)}
    return dict(c, **folds, **metrics(np.stack(errors)))

def search(candidates, workers=1):
    # Each candidate is evaluated on all four dates. No random row splits.
    if workers == 1:
        rows = [validate(c) for c in candidates]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(validate,candidates))
    return pd.DataFrame(rows).sort_values("MAE",kind="stable").reset_index(drop=True)

def configs(table):
    return table[["model","strategy","features","lag","target","params"]].to_dict("records")
