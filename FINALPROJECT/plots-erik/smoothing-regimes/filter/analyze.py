"""Evaluate causal price filters on a shared four-horizon calendar."""

import argparse
import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in HERE.parents if (p / "avocado.csv").exists())
TYPES = ("conventional", "organic")
# Same exclusions as inventory/neighbors/analyze.py.
AGGREGATES = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "TotalUS", "West",
    "WestTexNewMexico",
}
TRAIN_END = date(2016, 12, 25)
HORIZONS = (1, 2, 3, 4)
MAX_HORIZON = max(HORIZONS)
MEDIAN_WIDTHS = (3, 5, 8)
ALPHAS = (0.25, 0.50, 0.75)
VOLATILITY_WEEKS = 8
PERSISTENCE = "persistence"
MEDIAN_MODELS = tuple(f"median_{width}" for width in MEDIAN_WIDTHS)
SES_MODELS = tuple(f"ses_{alpha:.2f}" for alpha in ALPHAS)
MODELS = (PERSISTENCE, *MEDIAN_MODELS, *SES_MODELS)


class Origin(NamedTuple):
    avocado_type: str
    market: str
    index: int
    volatility: float
    jump: int
    actuals: tuple[int, ...]
    forecasts: dict[str, float]


def load_prices():
    with SOURCE.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    calendar = sorted({date.fromisoformat(row["Date"]) for row in rows})
    assert len(calendar) == 169
    assert all((right - left).days == 7 for left, right in zip(calendar, calendar[1:]))
    boundary = int(len(calendar) * 0.9)
    prices = defaultdict(dict)
    for row in rows:
        week = date.fromisoformat(row["Date"])
        if week >= calendar[boundary] or row["region"] in AGGREGATES:
            continue
        series = prices[row["type"], row["region"]]
        assert week not in series
        series[week] = round(float(row["AveragePrice"]) * 100)
    markets = {market for _, market in prices}
    assert len(markets) == 42
    assert set(prices) == {(kind, market) for kind in TYPES for market in markets}
    for key, series in prices.items():
        assert series.keys() == set(calendar[:boundary]), f"Incomplete local series: {key}"
    return calendar, boundary, {
        key: [series[day] for day in calendar[:boundary]] for key, series in prices.items()
    }


def rolling_origins(prices, first, last):
    for (kind, market), values in sorted(prices.items()):
        changes = [right - left for left, right in zip(values, values[1:])]
        levels = dict.fromkeys(SES_MODELS, values[0])
        for index in range(1, last + 1):
            current = values[index]
            for name, alpha in zip(SES_MODELS, ALPHAS):
                levels[name] = alpha * current + (1 - alpha) * levels[name]
            if index < first:
                continue
            forecasts = {PERSISTENCE: current}
            for name, width in zip(MEDIAN_MODELS, MEDIAN_WIDTHS):
                forecasts[name] = median(values[index - width + 1:index + 1])
            forecasts.update(levels)
            actuals = tuple(values[index + horizon] for horizon in HORIZONS)
            trailing_changes = changes[index - VOLATILITY_WEEKS:index]
            volatility = mean(map(abs, trailing_changes))
            yield Origin(kind, market, index, volatility, changes[index - 1], actuals, forecasts)


def errors(origins, model, horizons):
    return [abs(item.actuals[h - 1] - item.forecasts[model]) for item in origins for h in horizons]


def scores(kind, origins, slice_name, group, horizons):
    baseline = mean(errors(origins, PERSISTENCE, horizons))
    for model in MODELS:
        absolute_errors = errors(origins, model, horizons)
        mae = mean(absolute_errors)
        yield {
            "type": kind, "slice": slice_name, "group": group,
            "horizon": horizons[0] if len(horizons) == 1 else "all",
            "market_origins": len(origins), "n": len(absolute_errors), "model": model,
            "mae_cents": f"{mae:.6f}", "gain_cents": f"{baseline - mae:.6f}",
        }


def classify_jump(item, threshold):
    if abs(item.jump) < threshold:
        return "other"
    previous = item.forecasts[PERSISTENCE] - item.jump
    fractions = [(actual - previous) / item.jump for actual in item.actuals[:3]]
    if fractions[0] <= 0.25:
        return "reversal"
    if min(fractions) >= 0.50:
        return "sustained"
    return "other"


def write_rows(path, rows, delimiter=","):
    with path.open("w", newline="", encoding="utf-8") as output:
        first = next(rows)
        writer = csv.DictWriter(output, fieldnames=first.keys(), delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def predictions(calendar, origins):
    for item in origins:
        for horizon, actual in zip(HORIZONS, item.actuals):
            for model, prediction in item.forecasts.items():
                yield {
                    "origin": calendar[item.index], "target_date": calendar[item.index + horizon],
                    "market": item.market, "type": item.avocado_type, "horizon": horizon,
                    "actual": f"{actual / 100:.2f}", "model": model, "prediction": f"{prediction / 100:.12f}",
                }


def draw_examples(calendar, prices, examples, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    labels = ("Last price", "Trailing median", "Exp. smoothing")
    colors = ("#287589", "#bc4c21", "#6d56a0")
    for ax, (group, item) in zip(axes, examples.items()):
        index = item.index
        actuals = prices[item.avocado_type, item.market][index - 7:index + 5]
        ax.plot(range(-7, 5), actuals, "o-", color="#242729", lw=1.6,
                markersize=3.5, label="Observed")
        for model, label, color, linestyle in zip(
            (PERSISTENCE, *selected), labels, colors, ("--", ":", "-.")
        ):
            ax.hlines(item.forecasts[model], 1, 4,
                      colors=color, linestyles=linestyle, lw=2, label=label)
        ax.axvline(0, color="#83888a", lw=1)
        ax.axvspan(0, 4, color="#dce6e6", alpha=0.4)
        title = "Reversal" if group == "reversal" else "Sustained move"
        ax.set_title(f"{title} · {item.market} · {calendar[index]}", loc="left")
        ax.set_xticks((-6, -4, -2, 0, 1, 2, 3, 4))
        ax.set_xlabel("Weeks from forecast origin")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Average price (¢)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(HERE / "turning-points.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Optional output path for the full dollar panel")
    parser.add_argument("--plot", action="store_true", help="Regenerate turning-points.png with Matplotlib")
    options = parser.parse_args()
    calendar, boundary, prices = load_prices()
    cutoff = calendar.index(TRAIN_END)
    training = list(rolling_origins(prices, VOLATILITY_WEEKS, cutoff - MAX_HORIZON))
    last_eval = boundary - 1 - MAX_HORIZON
    evaluation = list(rolling_origins(prices, cutoff, last_eval))
    origin_count = last_eval - cutoff + 1
    split = cutoff + (origin_count + 1) // 2
    print(f"Training origins {calendar[VOLATILITY_WEEKS]}–{calendar[cutoff - MAX_HORIZON]}")
    print(f"Evaluation origins {calendar[cutoff]}–{calendar[last_eval]}, late starts {calendar[split]}")
    print(f"Evaluation targets {calendar[cutoff + 1]}–{calendar[boundary - 1]}, test starts {calendar[boundary]}")
    assert len(evaluation) == len(prices) * origin_count

    results = []
    for kind in TYPES:
        train = [item for item in training if item.avocado_type == kind]
        current = [item for item in evaluation if item.avocado_type == kind]
        selected = tuple(min(family, key=lambda model: mean(errors(train, model, HORIZONS)))
                         for family in (MEDIAN_MODELS, SES_MODELS))
        volatility_cutoff = median(item.volatility for item in train)
        train_jumps = sorted(abs(item.jump) for item in train)
        jump_cutoff = train_jumps[(9 * len(train_jumps) - 1) // 10]
        assert jump_cutoff > 0
        print(f"{kind}: {len(train)} training and {len(current)} evaluation market-origins, "
              f"selected {selected}, volatility cutoff {volatility_cutoff}¢, jump cutoff {jump_cutoff}¢")
        results.extend(scores(kind, train, "training", "all", HORIZONS))
        groups = {
            "overall": {"all": current},
            "period": {
                "early": [item for item in current if item.index < split],
                "late": [item for item in current if item.index >= split],
            },
            "volatility": {
                "low": [item for item in current if item.volatility <= volatility_cutoff],
                "high": [item for item in current if item.volatility > volatility_cutoff],
            },
        }
        for slice_name, subsets in groups.items():
            for group, items in subsets.items():
                for horizons in (HORIZONS, *((horizon,) for horizon in HORIZONS)):
                    results.extend(scores(kind, items, slice_name, group, horizons))

        examples = {}
        for group in ("reversal", "sustained"):
            events = sorted((item for item in current if classify_jump(item, jump_cutoff) == group),
                            key=lambda item: (abs(item.jump), item.index, item.market))
            results.extend(scores(kind, events, "jump_outcome", group, (1,)))
            example = events[(len(events) - 1) // 2]
            examples[group] = example
            print(f"  {group}: {len(events)} examples, median example {example.market} "
                  f"{calendar[example.index]}, jump {example.jump:+}¢, "
                  f"H1 actual {example.actuals[0]}¢, "
                  f"forecasts {[round(example.forecasts[model], 2) for model in (PERSISTENCE, *selected)]}")
        if kind == "conventional" and options.plot:
            draw_examples(calendar, prices, examples, selected)

    write_rows(HERE / "errors.tsv", iter(results), delimiter="\t")
    if options.predictions:
        write_rows(options.predictions, predictions(calendar, evaluation))


if __name__ == "__main__":
    main()
