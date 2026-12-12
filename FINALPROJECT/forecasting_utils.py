"""Shared data, windows, models and scoring for the avocado forecasting notebooks.

Task      Forecast the next H = 4 weekly prices of the 84 region-type series from each forecast origin.
Protocol  Expanding-window validation with four blocks (fitted on the first 84/101/118/135 weeks) and
          one test block (fitted on the first 152 weeks). Each block has 14 forecast origins and 17
          target weeks. Model parameters stay fixed within a block; only the input window slides.
Models    Ridge and Random Forest predict all four weeks at once (direct multi-output) from the last
          `lag` weeks known at the origin. ARIMA iterates its own forecast. Baselines need no fitting.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

DATA_FILE = Path(__file__).resolve().parent / "avocado_preprocessed_full.csv"
CV = [84, 101, 118, 135]      # number of observed weeks when each validation block is fitted
TEST = 152                    # number of observed weeks when the test block is fitted
H = 4                         # forecast horizon in weeks
SUPER_BOWL = pd.to_datetime(["2015-02-01", "2016-02-07", "2017-02-05", "2018-02-04", "2019-02-03"])

# ----------------------------------------------------------------------------- data
df = pd.read_csv(DATA_FILE, parse_dates=["Date"])

def panel(column):
    return df.pivot(index="Date", columns=["region", "type"], values=column).sort_index()

prices = panel("AveragePrice")
dates = prices.index
ids = prices.columns.to_frame(index=False)
P = prices.to_numpy().T                                    # series x weeks
T = P.shape[1]
assert P.shape == (84, 169) and np.isfinite(P).all()
assert dates.equals(pd.date_range(dates[0], periods=T, freq="7D"))

VOLUME = np.log1p(panel("Total Volume").to_numpy().T)      # log sales volume, series x weeks
IDS = pd.get_dummies(ids, dtype=float).to_numpy()          # one-hot region and type

# Calendar facts are known in advance, also for target weeks beyond the CSV.
future_dates = pd.date_range(dates[0], periods=T + H, freq="7D")
is_super_bowl = future_dates.isin(SUPER_BOWL).astype(float)
SB_FLAGS = np.zeros((T, 2 * H))                            # per origin: is target week t+h Super Bowl
for h in range(1, H + 1):                                  # week, or the week right after it?
    SB_FLAGS[:, h - 1] = is_super_bowl[h:T + h]
    SB_FLAGS[:, H + h - 1] = is_super_bowl[h - 1:T + h - 1]

# ----------------------------------------------------------------------------- protocol
def schedule():
    rows = [["Test" if b == TEST else f"CV {i+1}", dates[0].date(), dates[b-1].date(),
             dates[b].date(), dates[b+16].date()] for i, b in enumerate(CV + [TEST])]
    return pd.DataFrame(rows, columns=["Block", "Fit from", "Fit through", "First target", "Last target"])

def origins(b):
    """Index of the last known week at each forecast origin (one origin for the real future forecast)."""
    return np.array([b - 1]) if b == T else np.arange(b - 1, b + 17 - H)

def truth(b):
    return P[:, origins(b)[:, None] + np.arange(1, H + 1)]           # series x origins x horizon

def label(c):
    bits = [c["model"]]
    if "strategy" in c:
        bits.append(c["strategy"])
    if "features" in c:
        bits.append("price + " + " + ".join(c["features"]) if c["features"] else "price only")
    if c["model"] == "MovingAverage":
        bits.append(f"{c['params']['k']} weeks")
    if c["model"] == "ARIMA":
        bits.append(str(tuple(c["params"]["order"])))
    if c["model"] == "Ensemble":
        bits.append(" + ".join(m["model"] for m in c["members"]))
    return " · ".join(bits)

# ----------------------------------------------------------------------------- learning models
def inputs(t, lag, features):
    """Series x origin x feature. Every input is known at origin t."""
    weeks = t[:, None] + np.arange(1 - lag, 1)
    parts = [P[:, weeks]]                                            # price window, always used
    n, m = parts[0].shape[:2]
    if "calendar" in features:
        angle = 2 * np.pi * t / 52.1775
        cal = np.column_stack([np.sin(angle), np.cos(angle), SB_FLAGS[t]])
        parts.append(np.broadcast_to(cal, (n, m, cal.shape[1])))
    if "volume" in features:
        parts.append(VOLUME[:, weeks])
    if "ids" in features:
        parts.append(np.broadcast_to(IDS[:, None, :], (n, m, IDS.shape[1])))
    return np.concatenate(parts, axis=2)

def fit_predict(c, x, y, future):
    if c["model"] == "Forest":
        forest = RandomForestRegressor(n_estimators=50, max_features=0.5,
                                       min_samples_leaf=c["params"]["leaf"], random_state=0)
        return forest.fit(x, y).predict(future)
    scaler = StandardScaler().fit(x)
    ridge = Ridge(alpha=c["params"]["penalty"] * len(x))             # penalty relative to group size
    return ridge.fit(scaler.transform(x), y).predict(scaler.transform(future))

def supervised(c, b):
    lag = c["lag"]
    train = np.arange(lag - 1, b - H)                                # all four targets observed before b
    test = origins(b)
    assert train[-1] + H <= test[0]
    x, z = inputs(train, lag, c["features"]), inputs(test, lag, c["features"])
    y = P[:, train[:, None] + np.arange(1, H + 1)] - P[:, train, None]   # target: change vs last price
    if c["strategy"] == "Global":
        rows = [np.arange(len(P))]                                   # one pooled model
    elif c["strategy"] == "Per type":
        rows = list(ids.groupby("type").indices.values())            # one model per avocado type
    elif c["strategy"] == "Local":
        rows = [np.array([i]) for i in range(len(P))]                # one model per series
    else:
        raise ValueError(c["strategy"])
    change = np.zeros((len(P), len(test), H))
    for r in rows:
        fitted = fit_predict(c, x[r].reshape(-1, x.shape[-1]), y[r].reshape(-1, H),
                             z[r].reshape(-1, z.shape[-1]))
        change[r] = fitted.reshape(len(r), len(test), H)
    return P[:, test, None] + change

# ----------------------------------------------------------------------------- baselines and ARIMA
def baseline(c, b):
    t = origins(b)
    if c["model"] == "Last":
        level = P[:, t]
    elif c["model"] == "MovingAverage":
        level = P[:, t[:, None] + np.arange(1 - c["params"]["k"], 1)].mean(axis=2)
    elif c["model"] == "SeasonalNaive":                              # same weeks one year earlier
        return P[:, t[:, None] + np.arange(1, H + 1) - 52]
    return np.repeat(level[:, :, None], H, axis=2)

def arima(order, b):
    """One ARIMA per series, fitted once on weeks before b; afterwards only its state is updated."""
    out = []
    for row in P:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = ARIMA(row[:b], order=tuple(order)).fit()
            forecasts = []
            for t in origins(b):
                if t >= b:
                    state = state.extend(row[t:t + 1])
                forecasts.append(state.forecast(H))
        out.append(forecasts)
    return np.asarray(out)

def predict(c, b):
    if c["model"] in ("Last", "MovingAverage", "SeasonalNaive"):
        p = baseline(c, b)
    elif c["model"] == "ARIMA":
        p = arima(c["params"]["order"], b)
    elif c["model"] == "Ensemble":                                   # equal-weight average, nothing tuned
        p = np.mean([predict(m, b) for m in c["members"]], axis=0)
    else:
        p = supervised(c, b)
    assert p.shape == (len(P), len(origins(b)), H) and np.isfinite(p).all()
    return p

# ----------------------------------------------------------------------------- validation
def validate(c):
    errors = [predict(c, b) - truth(b) for b in CV]
    folds = {f"CV{i+1}": float(np.abs(e).mean()) for i, e in enumerate(errors)}
    return dict(config=c, **folds, MAE=float(np.mean([np.abs(e).mean() for e in errors])))

def search(candidates, cache=None):
    """Validate each candidate on the four blocks. Results are stored in a JSON-lines cache file,
    so re-running a notebook only computes candidates that are new."""
    done = {}
    if cache and Path(cache).exists():
        for line in Path(cache).read_text().splitlines():
            row = json.loads(line)
            done[json.dumps(row["config"], sort_keys=True)] = row
    rows = []
    for c in candidates:
        k = json.dumps(c, sort_keys=True)
        if k not in done:
            done[k] = validate(c)
            if cache:
                Path(cache).parent.mkdir(exist_ok=True)
                with open(cache, "a") as file:
                    file.write(json.dumps(done[k]) + "\n")
        rows.append(done[k])
    table = pd.DataFrame(rows).sort_values("MAE", kind="stable").reset_index(drop=True)
    table.insert(0, "name", [label(c) for c in table.config])
    return table

# ----------------------------------------------------------------------------- uncertainty
def gain_ci(model_mae, bench_mae, block=4, draws=4000, seed=0):
    """Gain over the benchmark in percent with a 95% circular block-bootstrap interval.
    Inputs hold one MAE per forecast origin. Origins (not single forecasts) are resampled in blocks
    of four, because neighbouring origins share target weeks and all series move together."""
    a, c = np.asarray(model_mae), np.asarray(bench_mae)
    n = len(a)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    gains = 100 * (1 - a[idx].mean(axis=1) / c[idx].mean(axis=1))
    return 100 * (1 - a.mean() / c.mean()), *np.percentile(gains, [2.5, 97.5])
