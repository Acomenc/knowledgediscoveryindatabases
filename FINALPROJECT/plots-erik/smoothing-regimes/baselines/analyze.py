"""Compare five fixed avocado price forecasters on a common rolling calendar."""

import argparse
import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in HERE.parents if (p / "avocado.csv").exists())
WEEK = timedelta(weeks=1)
TRAIN_END = date(2016, 12, 25)
TYPES = ("conventional", "organic")
# Match the exclusions in inventory/neighbors/analyze.py.
EXCLUDED = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "TotalUS", "West",
    "WestTexNewMexico",
}
HORIZONS = np.arange(1, 5)
CHANGE_LAGS = np.array([1, 2, 4, 8])
RIDGE_PENALTY = 0.01
MODELS = ("persistence", "seasonal_52", "mean_4", "mean_8", "ridge")
PREDICTION_COLUMNS = (
    "origin", "target_date", "market", "type", "horizon", "actual", "model",
    "prediction",
)


def load_panel():
    with SOURCE.open(newline="", encoding="utf-8") as source:
        calendar = sorted({
            date.fromisoformat(row["Date"]) for row in csv.DictReader(source)
        })
    if len(calendar) != 169 or any(
        later - earlier != WEEK for earlier, later in zip(calendar, calendar[1:])
    ):
        raise ValueError("Expected 169 consecutive Sundays")
    boundary = int(len(calendar) * 0.9)
    if calendar[0].weekday() != 6:
        raise ValueError("Expected a Sunday calendar")
    dates = calendar[:boundary]
    prices = defaultdict(dict)
    with SOURCE.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            week = date.fromisoformat(row["Date"])
            if week < calendar[boundary] and row["region"] not in EXCLUDED:
                series = prices[row["type"], row["region"]]
                if week in series:
                    raise ValueError(f"Duplicate observation for {row['region']} on {week}")
                series[week] = float(row["AveragePrice"])
    markets = sorted({market for _, market in prices})
    expected_keys = {(avocado_type, market) for avocado_type in TYPES for market in markets}
    if len(markets) != 42 or prices.keys() != expected_keys:
        raise ValueError("Expected both types in each of the 42 local markets")
    panel = np.array([
        [[prices[avocado_type, market][week] for week in dates] for market in markets]
        for avocado_type in TYPES
    ])
    if not np.isfinite(panel).all():
        raise ValueError("Non-finite local price")
    return dates, calendar[boundary], markets, panel


def features(prices, origins):
    current_price = prices[:, origins, None]
    earlier_prices = prices[:, origins[:, None] - CHANGE_LAGS]
    return np.concatenate([current_price, current_price - earlier_prices], axis=-1)


def ridge_predictions(prices, origins, cutoff):
    # Each coefficient fit uses the same complete four-target training origins.
    train_origins = np.arange(CHANGE_LAGS.max(), cutoff - HORIZONS.max() + 1)
    train = features(prices, train_origins).reshape(-1, 1 + len(CHANGE_LAGS))
    changes = prices[:, train_origins[:, None] + HORIZONS] - prices[:, train_origins, None]
    targets = changes.reshape(-1, len(HORIZONS))
    center, scale = train.mean(axis=0), train.std(axis=0)
    standardized = (train - center) / scale
    intercept = targets.mean(axis=0)
    gram = standardized.T @ standardized
    penalty = len(train) * RIDGE_PENALTY * np.eye(train.shape[1])
    weights = np.linalg.solve(gram + penalty, standardized.T @ (targets - intercept))
    eval_features = (features(prices, origins) - center) / scale
    return prices[:, origins, None] + intercept + eval_features @ weights


def forecast(prices, origins, cutoff):
    target_indices = origins[:, None] + HORIZONS
    actual = prices[:, target_indices]
    persistence = np.broadcast_to(prices[:, origins, None], actual.shape)
    seasonal = prices[:, target_indices - 52]
    means = [
        np.broadcast_to(prices[:, origins[:, None] - np.arange(width)].mean(
            axis=-1, keepdims=True
        ), actual.shape)
        for width in (4, 8)
    ]
    ridge = ridge_predictions(prices, origins, cutoff)
    return actual, np.stack([persistence, seasonal, *means, ridge])


def error_rows(avocado_type, errors, dates, origins):
    midpoint = len(origins) // 2
    periods = (("all", slice(None)), ("early", slice(0, midpoint)),
               ("late", slice(midpoint, None)))
    for period, indices in periods:
        period_origins = origins[indices]
        subset = errors[:, :, indices, :]
        for model, error in zip(MODELS, subset):
            for horizon in (0, *HORIZONS):
                choices = slice(None) if horizon == 0 else slice(horizon - 1, horizon)
                selected = error[..., choices]
                paired_gain = subset[0, ..., choices] - selected
                origin_gain = paired_gain.mean(axis=(0, 2))
                yield (
                    avocado_type, period, dates[period_origins[0]], dates[period_origins[-1]],
                    len(period_origins), selected.size, model, horizon or "all",
                    f"{100 * selected.mean():.9f}", f"{100 * paired_gain.mean():.9f}",
                    np.count_nonzero(origin_gain > 1e-12),
                    np.count_nonzero(origin_gain < -1e-12),
                )


def prediction_rows(avocado_type, actual, predictions, markets, dates, origins):
    for market_index, market in enumerate(markets):
        for origin_index, origin in enumerate(origins):
            for offset, horizon in enumerate(HORIZONS):
                for model_index, model in enumerate(MODELS):
                    yield (
                        dates[origin], dates[origin + horizon], market, avocado_type, horizon,
                        f"{actual[market_index, origin_index, offset]:.2f}", model,
                        f"{predictions[model_index, market_index, origin_index, offset]:.12f}",
                    )


def print_example(avocado_type, markets, dates, origins, actual, predictions, errors):
    # Round only the selection score to eliminate binary noise in exact cent ties.
    gap = (errors[1] - errors[0]).mean(axis=-1)
    ranked = sorted(
        (round(gap[m, o] * 100, 8), market, dates[origin], m, o)
        for m, market in enumerate(markets)
        for o, origin in enumerate(origins)
    )
    gain, market, origin_date, m, o = ranked[(len(ranked) - 1) // 2]
    print(f"{avocado_type} lower median case: {market} {origin_date}, gain {gain:+.2f}¢")
    print("target_date,actual,persistence,seasonal_52")
    for offset, horizon in enumerate(HORIZONS):
        target = dates[origins[o] + horizon]
        print(f"{target},{actual[m,o,offset]:.2f},{predictions[0,m,o,offset]:.2f},"
              f"{predictions[1,m,o,offset]:.2f}")
    print("MAEs in cents:", (errors[:, m, o].mean(axis=-1) * 100).round(2).tolist())


def write_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="write the full dollar panel to this path")
    args = parser.parse_args()
    dates, boundary, markets, panel = load_panel()
    cutoff = dates.index(TRAIN_END)
    origins = np.arange(cutoff, len(dates) - HORIZONS.max())
    print(f"Test starts {boundary}. Evaluation has {len(origins)} origins from "
          f"{dates[origins[0]]} to {dates[origins[-1]]}.")
    print(f"Ridge fit uses {(cutoff - HORIZONS.max() - CHANGE_LAGS.max() + 1) * len(markets)}"
          " training windows per type for each horizon.")
    summary = []
    full_panel = []
    for avocado_type, prices in zip(TYPES, panel):
        actual, predictions = forecast(prices, origins, cutoff)
        errors = np.abs(predictions - actual)
        summary.extend(error_rows(avocado_type, errors, dates, origins))
        if args.predictions:
            full_panel.extend(prediction_rows(avocado_type, actual, predictions, markets, dates, origins))
        print_example(avocado_type, markets, dates, origins, actual, predictions, errors)
    write_rows(HERE / "errors.csv", (
        "type", "period", "first_origin", "last_origin", "n_origins", "n_targets",
        "model", "horizon", "mae_cents", "gain_vs_persistence_cents",
        "origins_beating_persistence", "origins_losing_to_persistence",
    ), summary)
    if args.predictions:
        write_rows(args.predictions, PREDICTION_COLUMNS, full_panel)


if __name__ == "__main__":
    main()
