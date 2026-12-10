"""Rank avocado price neighbors using the 2015–2016 discovery period."""

import csv
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import correlation, mean, median, pstdev


HERE = Path(__file__).resolve().parent
SOURCE = next(p / "avocado.csv" for p in HERE.parents if (p / "avocado.csv").exists())
WEEK = timedelta(weeks=1)
TYPES = ("conventional", "organic")
WIDTHS = (1, 4, 8)
AGGREGATES = {
    "California", "GreatLakes", "Midsouth", "Northeast", "NorthernNewEngland",
    "Plains", "SouthCarolina", "SouthCentral", "Southeast", "TotalUS", "West",
    "WestTexNewMexico",
}
PERIODS = {
    "2015–2016": (date(2015, 1, 4), 104),
    "2015": (date(2015, 1, 4), 52),
    "2016": (date(2016, 1, 3), 52),
}
REPRESENTATION_COMPARISONS = (
    ("raw", "adjusted"),
    ("raw", "raw_z"),
    ("raw_z", "adjusted_z"),
    ("adjusted", "adjusted_z"),
    ("raw", "raw_diff"),
    ("raw_diff", "adjusted_diff"),
    ("adjusted_z", "adjusted_diff"),
)
VARIANTS = ("raw", "adjusted", "raw_z", "adjusted_z", "raw_diff", "adjusted_diff")


def load_prices():
    observed_dates = defaultdict(set)
    discovery_prices = defaultdict(dict)
    with SOURCE.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            week = date.fromisoformat(row["Date"])
            key = row["type"], row["region"]
            if week in observed_dates[key]:
                raise ValueError(f"Duplicate observation for {key} on {week}")
            observed_dates[key].add(week)
            if week.year in (2015, 2016):
                cents = Decimal(row["AveragePrice"]) * 100
                if cents != cents.to_integral_value():
                    raise ValueError(f"Price is not in whole cents on {week}: {cents}")
                discovery_prices[key][week] = int(cents)

    all_dates = set().union(*observed_dates.values())
    first, last = min(all_dates), max(all_dates)
    full_grid = {first + i * WEEK for i in range((last - first) // WEEK + 1)}
    if all_dates != full_grid:
        raise ValueError("The source calendar has missing or off-grid weeks")
    print(f"Date audit: {len(observed_dates)} series, {len(full_grid)} weeks, {first} to {last}")
    for (avocado_type, market), dates in sorted(observed_dates.items()):
        if dates != full_grid:
            missing = ", ".join(day.isoformat() for day in sorted(full_grid - dates))
            print(f"Missing for {avocado_type} {market}: {missing}")
    return discovery_prices


def standardize(series):
    center = mean(series.values())
    scale = pstdev(series.values())
    return {week: (value - center) / scale for week, value in series.items()}


def difference(series):
    return {
        week: value - series[week - WEEK]
        for week, value in series.items()
        if week - WEEK in series
    }


def build_variants(prices, national, calendar):
    raw = {week: prices[week] for week in calendar if week in prices}
    adjusted = {week: value - national[week] for week, value in raw.items()}
    return {
        "raw": raw,
        "adjusted": adjusted,
        "raw_z": standardize(raw),
        "adjusted_z": standardize(adjusted),
        "raw_diff": difference(raw),
        "adjusted_diff": difference(adjusted),
    }


def block_means(series, calendar, width):
    blocks = {}
    for start in range(0, len(calendar) - width + 1, width):
        dates = calendar[start:start + width]
        if all(week in series for week in dates):
            blocks[dates[0]] = mean(series[week] for week in dates)
    return blocks


def report_peak_change(prices):
    first, length = PERIODS["2015–2016"]
    calendar = [first + index * WEEK for index in range(length)]
    changes = difference(dict(sorted(prices.items())))
    peak_week = max(changes, key=lambda week: abs(changes[week]))
    peak_index = calendar.index(peak_week)
    print(f"Largest organic LosAngeles weekly change: {peak_week}, {changes[peak_week] / 100:+.4f}")
    for width in (4, 8):
        start = calendar[peak_index // width * width]
        value = block_means(changes, calendar, width)[start]
        print(f"  {width}-week block starting {start}: {value / 100:+.4f} dollars/week")


def rank_neighbors(series_by_market):
    peers = {market: [] for market in series_by_market}
    for left, right in combinations(series_by_market, 2):
        left_values, right_values = series_by_market[left], series_by_market[right]
        shared = sorted(left_values.keys() & right_values.keys())
        distance = sqrt(mean((left_values[week] - right_values[week]) ** 2 for week in shared))
        peers[left].append((distance, right, len(shared)))
        peers[right].append((distance, left, len(shared)))
    return {market: sorted(neighbors) for market, neighbors in peers.items()}


def variant_details(key):
    period, avocado_type, representation, width = key
    return dict(period=period, type=avocado_type, representation=representation, block_weeks=width)


def nearest_rows(rankings):
    for key, rankings_by_market in rankings.items():
        scale = 1 if key[2].endswith("_z") else 100
        for market, neighbors in rankings_by_market.items():
            distance, nearest, observations = neighbors[0]
            yield {
                **variant_details(key),
                "market": market,
                "nearest": nearest,
                "rms_distance": f"{distance / scale:.9f}",
                "shared_blocks": observations,
            }


def compare_rankings(first, second):
    same_nearest = 0
    top_three_shared = []
    rank_correlations = []
    for market, first_neighbors in first.items():
        left = [neighbor for _, neighbor, _ in first_neighbors]
        right = [neighbor for _, neighbor, _ in second[market]]
        same_nearest += left[0] == right[0]
        top_three_shared.append(len(set(left[:3]) & set(right[:3])))
        right_ranks = {neighbor: rank for rank, neighbor in enumerate(right)}
        rank_correlations.append(
            correlation(range(len(left)), [right_ranks[neighbor] for neighbor in left])
        )
    return {
        "markets": len(first),
        "same_nearest": same_nearest,
        "mean_top3_shared": f"{mean(top_three_shared):.3f}",
        "median_spearman": f"{median(rank_correlations):.3f}",
    }


def stability_rows(rankings):
    def row(comparison, first_key, second_key):
        return {
            "comparison": comparison,
            **{f"first_{name}": value for name, value in variant_details(first_key).items()},
            **{f"second_{name}": value for name, value in variant_details(second_key).items()},
            **compare_rankings(rankings[first_key], rankings[second_key]),
        }

    for period in PERIODS:
        for avocado_type in TYPES:
            for width in WIDTHS:
                for first, second in REPRESENTATION_COMPARISONS:
                    yield row("representation", (period, avocado_type, first, width),
                              (period, avocado_type, second, width))
            for representation in VARIANTS:
                for first, second in combinations(WIDTHS, 2):
                    yield row("block width", (period, avocado_type, representation, first),
                              (period, avocado_type, representation, second))
        for representation in VARIANTS:
            for width in WIDTHS:
                yield row("type", (period, TYPES[0], representation, width),
                          (period, TYPES[1], representation, width))

    for avocado_type in TYPES:
        for representation in VARIANTS:
            for width in WIDTHS:
                yield row("year", ("2015", avocado_type, representation, width),
                          ("2016", avocado_type, representation, width))


def write_table(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, list(first), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    prices = load_prices()
    markets = sorted({market for _, market in prices} - AGGREGATES)
    rankings = {}
    for period, (first, length) in PERIODS.items():
        calendar = [first + index * WEEK for index in range(length)]
        for avocado_type in TYPES:
            by_market = {
                market: build_variants(
                    prices[avocado_type, market], prices[avocado_type, "TotalUS"], calendar
                )
                for market in markets
            }
            for width in WIDTHS:
                for representation in VARIANTS:
                    blocks = {
                        market: block_means(variants[representation], calendar, width)
                        for market, variants in by_market.items()
                    }
                    rankings[period, avocado_type, representation, width] = rank_neighbors(blocks)
                for raw, adjusted in (("raw", "adjusted"), ("raw_diff", "adjusted_diff")):
                    if rankings[period, avocado_type, raw, width] != rankings[
                        period, avocado_type, adjusted, width
                    ]:
                        raise AssertionError(
                            f"Common reference failed to cancel for {raw}, {period}, {avocado_type}, {width}"
                        )

    write_table(HERE / "nearest_neighbors.tsv", nearest_rows(rankings))
    write_table(HERE / "rank_stability.tsv", stability_rows(rankings))
    print(f"Wrote {len(rankings)} variants across {len(markets)} markets")
    report_peak_change(prices["organic", "LosAngeles"])


if __name__ == "__main__":
    main()
