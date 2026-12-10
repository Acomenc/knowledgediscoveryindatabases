"""Fit peer ranks and direct ridge forecasts on 2015–2016 avocado prices."""

import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in HERE.parents if (p / "avocado.csv").exists())
AGGREGATES = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "TotalUS", "West",
    "WestTexNewMexico",
}
FLORIDA = {"Jacksonville", "MiamiFtLauderdale", "Orlando", "Tampa"}
TYPES = ("conventional", "organic")
CUTOFF = date(2016, 12, 25)
HORIZONS = np.arange(1, 5)
WEEK = timedelta(weeks=1)
LAGS = np.arange(4)
ALPHA = 10
MODELS = ("persistence", "own", "levels-1", "levels-3", "diff-1", "diff-3",
          "control-1", "control-3")


def load_prices():
    with SOURCE.open(newline="") as source:
        rows = list(csv.DictReader(source))
    calendar = sorted({date.fromisoformat(row["Date"]) for row in rows})
    assert len(calendar) == 169
    assert all(right - left == WEEK for left, right in zip(calendar, calendar[1:]))
    boundary = int(len(calendar) * .9)
    markets = sorted({row["region"] for row in rows} - AGGREGATES)
    assert len(markets) == 42 and FLORIDA <= set(markets)
    dates = {day.isoformat(): i for i, day in enumerate(calendar[:boundary])}
    market_index = {market: i for i, market in enumerate(markets)}
    prices = np.full((len(TYPES), len(markets), boundary), np.nan)
    for row in rows:
        market, day = row["region"], row["Date"]
        if market in market_index and day in dates:
            index = TYPES.index(row["type"]), market_index[market], dates[day]
            assert np.isnan(prices[index]), f"Duplicate price for {market} at {day}"
            prices[index] = round(float(row["AveragePrice"]) * 100)
    assert np.isfinite(prices).all(), "A local series is incomplete before the test boundary"
    return calendar, markets, prices, boundary


def peer_sets(discovery, markets, city):
    ranked = {}
    for name, series in (("levels", discovery), ("diff", np.diff(discovery, axis=1))):
        distance = np.mean((series - series[city]) ** 2, axis=1)
        ranked[name] = sorted(
            (i for i in range(len(markets)) if i != city),
            key=lambda i: (distance[i], markets[i]),
        )
    excluded = {city, *ranked["levels"][:10], *ranked["diff"][:10]}
    ranked["control"] = sorted(
        (i for i in range(len(markets)) if i not in excluded),
        key=lambda i: sha256(f"{markets[city]}|{markets[i]}".encode()).digest(),
    )
    return {f"{name}-{k}": peers[:k] for name, peers in ranked.items() for k in (1, 3)}


def ridge(train_x, train_y, evaluation_x):
    """Unpenalized intercept and equally penalized standardized coefficients."""
    center = train_x.mean(axis=0)
    spread = train_x.std(axis=0)
    spread[spread == 0] = 1
    x = (train_x - center) / spread
    target_mean = train_y.mean(axis=0)
    penalty = ALPHA * np.eye(x.shape[1])
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ (train_y - target_mean))
    return target_mean + (evaluation_x - center) / spread @ weights


def forecast(prices, markets, cutoff, train, evaluation):
    targets = prices[:, evaluation[:, None] + HORIZONS]
    predictions = np.empty((len(MODELS), *targets.shape))
    predictions[0] = prices[:, evaluation, None]
    origins = np.r_[train, evaluation]
    lag_index = origins[:, None] - LAGS
    changes = np.diff(prices, axis=1, prepend=np.nan)
    neighbors = {}
    for city, price in enumerate(prices):
        peers = peer_sets(prices[:, :cutoff + 1], markets, city)
        neighbors[city] = peers
        own = np.column_stack((price[origins], changes[city, lag_index]))
        train_y = price[train[:, None] + HORIZONS] - price[train, None]
        for i, model in enumerate(MODELS[1:], start=1):
            x = own
            if model in peers:
                peer_changes = changes[peers[model]].mean(axis=0)
                x = np.column_stack((own, peer_changes[lag_index]))
            predictions[i, city] = price[evaluation, None] + ridge(
                x[:len(train)], train_y, x[len(train):]
            )
    return targets, predictions, neighbors


def score(avocado_type, markets, targets, predictions):
    errors = abs(predictions - targets)
    mid = (targets.shape[1] + 1) // 2
    groups = {
        "all": range(len(markets)),
        "florida": [i for i, market in enumerate(markets) if market in FLORIDA],
        "other": [i for i, market in enumerate(markets) if market not in FLORIDA],
    }
    for group, cities in groups.items():
        for period, origins in (
            ("all", slice(None)), ("early", slice(0, mid)), ("late", slice(mid, None))
        ):
            window = errors[:, cities, origins, :]
            for label, horizon in [("all", slice(None)), *enumerate(HORIZONS - 1, start=1)]:
                selected = window[:, :, :, horizon]
                maes = selected.reshape(len(MODELS), -1).mean(axis=1)
                for model, mae in zip(MODELS, maes):
                    yield (avocado_type, group, period, label, model, selected[0].size,
                           f"{mae:.6f}", f"{maes[0] - mae:.6f}", f"{maes[1] - mae:.6f}")


def similarity_rows(avocado_type, markets, prices, neighbors, cutoff):
    changes = np.diff(prices, axis=1)
    discovery = np.corrcoef(changes[:, :cutoff])
    evaluation = np.corrcoef(changes[:, cutoff:])
    for city, sets in neighbors.items():
        for model, peers in sets.items():
            yield (avocado_type, markets[city], model, ",".join(markets[i] for i in peers),
                   f"{discovery[city, peers].mean():.6f}",
                   f"{evaluation[city, peers].mean():.6f}")


def prediction_rows(avocado_type, markets, calendar, evaluation, targets, predictions):
    for city, market in enumerate(markets):
        for row, origin in enumerate(evaluation):
            for column, horizon in enumerate(HORIZONS):
                for i, model in enumerate(MODELS):
                    yield (calendar[origin], calendar[origin + horizon], market, avocado_type,
                           horizon, f"{targets[city, row, column] / 100:.2f}", model,
                           f"{predictions[i, city, row, column] / 100:.10f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Optional path for the full CSV panel")
    args = parser.parse_args()
    calendar, markets, prices, boundary = load_prices()
    cutoff = calendar.index(CUTOFF)
    last_horizon = HORIZONS[-1]
    train = np.arange(LAGS[-1] + 1, cutoff - last_horizon + 1)
    evaluation = np.arange(cutoff, boundary - last_horizon)
    assert train[-1] + last_horizon == cutoff and evaluation[-1] + last_horizon == boundary - 1
    print(f"Test starts {calendar[boundary]} at index {boundary}")
    print(f"{len(train)} training origins per fit, ending {calendar[train[-1]]}")
    print(f"{len(evaluation)} evaluation origins: {calendar[evaluation[0]]}–"
          f"{calendar[evaluation[-1]]}, targets {calendar[cutoff + 1]}–{calendar[boundary - 1]}")

    scores, similarities, panel = [], [], []
    for avocado_type, matrix in zip(TYPES, prices):
        targets, predictions, neighbors = forecast(matrix, markets, cutoff, train, evaluation)
        scores.extend(score(avocado_type, markets, targets, predictions))
        similarities.extend(similarity_rows(avocado_type, markets, matrix, neighbors, cutoff))
        if args.predictions:
            panel.extend(prediction_rows(avocado_type, markets, calendar, evaluation,
                                         targets, predictions))

    outputs = [
        (HERE / "errors.tsv", "\t",
         "type group period horizon model count mae_cents gain_vs_persistence_cents gain_vs_own_cents",
         scores),
        (HERE / "peers.tsv", "\t",
         "type market model peers discovery_change_correlation evaluation_change_correlation",
         similarities),
    ]
    if args.predictions:
        outputs.append((args.predictions, ",",
                        "origin target_date market type horizon actual model prediction", panel))
    for path, separator, columns, rows in outputs:
        with path.open("w", newline="") as output:
            writer = csv.writer(output, delimiter=separator, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(rows)


if __name__ == "__main__":
    main()
